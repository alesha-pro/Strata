// SPDX-License-Identifier: MIT
// Measure the local MoE graph on every visible EP rank. No peer transfers,
// cache promotions, trunk or attention. Each expert has its own VRAM rows.
#include "own/hy41_moe.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <vector>

using namespace strata::hy4_flash;
using namespace strata::hy4_flash::sm86;
#define CK(expr) do { cudaError_t err=(expr); if (err!=cudaSuccess) { \
    std::fprintf(stderr,"line %d %s: %s\n",__LINE__,#expr,cudaGetErrorString(err)); std::exit(2); } } while (0)

template<class T> T* alloc(size_t n,const T* data=nullptr) {
    T* p;
    CK(cudaMalloc(&p,n*sizeof(T)));
    if (data) CK(cudaMemcpy(p,data,n*sizeof(T),cudaMemcpyHostToDevice));
    return p;
}

__global__ void replicate(const int* src,int* dst,int stride) {
    for (int j=blockIdx.x*256+threadIdx.x;j<stride;j+=gridDim.x*256)
        dst[blockIdx.y*stride+j]=src[(j+blockIdx.y*(stride/D))%stride];
}

struct Rank {
    cudaGraphExec_t graph;
    cudaStream_t stream;
    cudaEvent_t start,end;
    size_t nodes;
    std::vector<float> samples;
};

int main(int argc,char** argv) {
    if (argc!=6) {
        std::fprintf(stderr,"usage: graph GU_TYPE DOWN_TYPE sample.bin TOKENS SHARED_PICKS\n");
        return 2;
    }
    int g=std::atoi(argv[1]),h=std::atoi(argv[2]),m=std::atoi(argv[4]),shared=std::atoi(argv[5]),nr;
    CK(cudaGetDeviceCount(&nr));
    if (!bytes(g)||!bytes(h)||m<1||m>8||shared<0||shared>K||nr<1||nr>4||E%nr) return 2;
    std::ifstream file(argv[3],std::ios::binary);
    std::vector<int> plane[3];
    for (int a=0;a<3;a++) {
        plane[a].resize(bytes(a==2?h:g)/sizeof(int));
        if (!file.read(reinterpret_cast<char*>(plane[a].data()),plane[a].size()*sizeof(int))) return 2;
    }
    std::mt19937 rng(4186);
    std::vector<float> x(m*D),w(m*K),ref(m*D),got(m*D);
    for (float& v:x) v=(int(rng()%2001)-1000)*.001f;
    for (float& v:w) v=(rng()%1000+1)*.0004f;
    std::vector<int> ids(m*K),slots(E);
    // Interleave the private picks evenly, varying shared picks from 0 to 16.
    for (int p=0;p<m*K;p++) ids[p]=p%K<shared ? p%K : p%K+(K-shared)*(p/K);
    std::vector<Rank> ranks(nr);
    for (int i=0;i<nr;i++) {
        CK(cudaSetDevice(i));
        auto& r=ranks[i];
        CK(cudaStreamCreateWithFlags(&r.stream,cudaStreamNonBlocking));
        CK(cudaEventCreate(&r.start));
        CK(cudaEventCreate(&r.end));
        int* bank[3];
        for (int a=0;a<3;a++) {
            const int stride=int(plane[a].size());
            int* tmp=alloc(stride,plane[a].data());
            bank[a]=alloc<int>(size_t(stride)*(E/nr));
            replicate<<<dim3(128,E/nr),256>>>(tmp,bank[a],stride);
            CK(cudaFree(tmp));
        }
        ExpertGroup planes{bank[0],bytes(g),bank[1],bytes(g),bank[2],bytes(h)};
        for (int j=0;j<E;j++) slots[j]=j%nr==i ? j/nr : -1;
        auto* map=alloc(E,slots.data());
        auto* di=alloc(ids.size(),ids.data());
        auto* dw=alloc(w.size(),w.data());
        auto* dx=alloc(x.size(),x.data());
        auto* y=alloc<float>(x.size());
        auto* parts=alloc<float>(m*K*D);
        auto* ws=alloc<char>(scratch(m));
        CK(cudaMemsetAsync(parts,0,m*K*D*sizeof(float),r.stream));
        for (int j=0;j<m;j++)
            run(planes,g,h,dx+j*D,di+j*K,map,parts+j*K*D,1,10.f,ws,r.stream);
        combine(parts,dw,y,m,r.stream);
        CK(cudaStreamSynchronize(r.stream));
        CK(cudaMemcpy(ref.data(),y,x.size()*sizeof(float),cudaMemcpyDeviceToHost));
        cudaGraph_t graph;
        CK(cudaStreamBeginCapture(r.stream,cudaStreamCaptureModeThreadLocal));
        weighted(planes,g,h,dx,di,map,dw,y,m,10.f,ws,r.stream);
        CK(cudaStreamEndCapture(r.stream,&graph));
        CK(cudaGraphGetNodes(graph,nullptr,&r.nodes));
        CK(cudaGraphInstantiate(&r.graph,graph,nullptr,nullptr,0));
        CK(cudaGraphDestroy(graph));
        CK(cudaMemsetAsync(y,0xff,x.size()*sizeof(float),r.stream));
        CK(cudaGraphLaunch(r.graph,r.stream));
        CK(cudaStreamSynchronize(r.stream));
        CK(cudaMemcpy(got.data(),y,x.size()*sizeof(float),cudaMemcpyDeviceToHost));
        if (std::memcmp(got.data(),ref.data(),x.size()*sizeof(float))) {
            std::fprintf(stderr,"single-token parity failed rank %d\n",i);
            return 3;
        }
    }
    constexpr int reps=48;
    for (int k=0;k<6;k++) {
        for (int i=0;i<nr;i++) {
            CK(cudaSetDevice(i));
            auto& r=ranks[i];
            CK(cudaEventRecord(r.start,r.stream));
            for (int j=0;j<reps;j++) CK(cudaGraphLaunch(r.graph,r.stream));
            CK(cudaEventRecord(r.end,r.stream));
        }
        for (int i=0;i<nr;i++) {
            CK(cudaSetDevice(i));
            auto& r=ranks[i];
            CK(cudaEventSynchronize(r.end));
            float ms;
            CK(cudaEventElapsedTime(&ms,r.start,r.end));
            if (k) r.samples.push_back(ms*1000/reps);
        }
    }
    float slow=0;
    std::printf("ep=%d gu=%d dn=%d T=%d unique=%d nodes=%zu exact=1",nr,g,h,m,shared+(K-shared)*m,ranks[0].nodes);
    for (int i=0;i<nr;i++) {
        auto& r=ranks[i];
        std::sort(r.samples.begin(),r.samples.end());
        std::printf(" r%d_us=%.3f",i,r.samples[2]);
        slow=std::max(slow,r.samples[2]);
    }
    std::printf(" slow_us=%.3f\n",slow);
}
