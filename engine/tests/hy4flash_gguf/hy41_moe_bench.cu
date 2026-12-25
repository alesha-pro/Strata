// SPDX-License-Identifier: MIT
// One real gate/up/down GGUF triplet, replicated across 512 independent
// device slots. A slot-dependent row rotation exercises the route map and
// allows an independent dense FP32 oracle with just three weight matrices.
#include "own/hy41_moe.hpp"
#include "strata/quant/dequant.hpp"
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <random>
#include <vector>

using namespace strata::hy4_flash;
using namespace strata::hy4_flash::sm86;
#define CK(expr) do { auto rc=(expr); if (rc!=0) {fprintf(stderr,"%s:%d %s failed (%d)\n",__FILE__,__LINE__,#expr,int(rc));exit(2);} } while (0)

template<class T>
T* alloc(size_t n) {
    T* p;
    CK(cudaMalloc(&p,n*sizeof(T)));
    return p;
}
template<class T>
T* upload(const std::vector<T>& v) {
    T* p=alloc<T>(v.size());
    CK(cudaMemcpy(p,v.data(),v.size()*sizeof(T),cudaMemcpyHostToDevice));
    return p;
}

__global__ void expand(const int* base,int* bank,int stride,int step) {
    int slot=blockIdx.y;
    for (int i=blockIdx.x*256+threadIdx.x;i<stride;i+=gridDim.x*256)
        bank[slot*stride+i]=base[(i+slot*step*(stride/D))%stride];
}
__global__ void reference_h(const int* ids, const float* gate, const float* up, float* h) {
    int i=blockIdx.x*256+threadIdx.x,p=i/D,e=ids[p];
    int base=p/K*D;
    float g=fminf(10.f,gate[base+(i%D+e)%D]);
    float u=up[base+(i%D+2*e)%D];
    h[i]=g/(1.f+expf(-g))*fminf(10.f,fmaxf(-10.f,u));
}
__global__ void reference_y(const int* ids,const float* w,const float* parts,float* y) {
    int i=blockIdx.x*256+threadIdx.x;
    float sum=0;
    for (int j=0;j<K;j++) {
        int p=i/D*K+j;
        sum+=parts[p*D+(i%D+3*ids[p])%D]*w[p];
    }
    y[i]=sum;
}

int main(int argc,char** argv) {
    if (argc<5) {
        fprintf(stderr,"usage: bench GU_TYPE DOWN_TYPE M sample.bin [loop|fp32]\n");
        return 2;
    }
    int gu=atoi(argv[1]),dn=atoi(argv[2]),m=atoi(argv[3]);
    if (!bytes(gu)||!bytes(dn)||m<1||m>16384) return 2;
    cudaDeviceProp prop;
    CK(cudaGetDeviceProperties(&prop,0));
    if (prop.major!=8||prop.minor!=6) return 2;
    const bool fp32=argc>5 && std::string(argv[5])=="fp32";
    const int n=m*K;
    std::mt19937 rng(4186);
    std::normal_distribution<float> normal(0,1);
    std::vector<int> ids(n),cnt(E);
    std::vector<float> weights(n),x(m*D);
    for (float& v:x) v=normal(rng);
    for (int i=0;i<m;i++) {
        // Reuse the same two experts across all tokens, randomise the rest.
        float total=0;
        for (int j=0;j<K;j++) {
            int p=i*K+j,e=j;
            if (j>=2) do {e=rng()%E;} while (std::find(ids.begin()+i*K,ids.begin()+p,e)!=ids.begin()+p);
            cnt[e]++;
            ids[p]=e;
            weights[p]=0.1f+(rng()%1000)*0.001f;
            total+=weights[p];
        }
        for (int j=0;j<K;j++) weights[i*K+j]*=3.998f/total;
    }
    int active=E-std::count(cnt.begin(),cnt.end(),0);
    int *di=upload(ids);
    float *dw=upload(weights),*dx=upload(x),*y=alloc<float>(m*D),*ref=alloc<float>(m*D);
    float *parts=alloc<float>(n*D),*g=alloc<float>(m*D),*u=alloc<float>(m*D),*hidden=alloc<float>(n*D);
    void* ws=alloc<char>(scratch(m,fp32));
    int* bank[3];
    float* mat[3];
    std::ifstream file(argv[4],std::ios::binary);
    const bool synthetic = (gu == 22 || (fp32 && (gu == 16 || gu == 18))) && dn == gu && std::string(argv[4]) == "synthetic";
    for (int a=0;a<3;a++) {
        int type=a<2?gu:dn;
        int stride=bytes(type)/4;
        std::vector<int> raw(stride);
        if (synthetic) {
            // Maya-S has no IQ2_S tensors despite the pack name.
            for (auto& v:raw) v=int(rng());
            for (size_t i=0;i<bytes(type);i+=block_bytes(type)) {
                reinterpret_cast<unsigned char*>(raw.data())[i]=0;
                reinterpret_cast<unsigned char*>(raw.data())[i+1]=fp32 ? 0x05 : 0x12;
            }
        } else if (!file.read(reinterpret_cast<char*>(raw.data()),stride*4)) return 2;
        int* tmp=upload(raw);
        bank[a]=alloc<int>(size_t(stride)*E);
        expand<<<dim3(128,E),256>>>(tmp,bank[a],stride,a+1);
        CK(cudaFree(tmp));
        std::vector<float> deq(D*D);
        if (!strata::quant::dequant_row(strata::quant::Type(type),raw.data(),deq.data(),D*D)) return 2;
        mat[a]=upload(deq);
    }
    if (!synthetic && file.peek()!=EOF) return 2;
    ExpertGroup planes{bank[0],bytes(gu),bank[1],bytes(gu),bank[2],bytes(dn)};
    cublasHandle_t handle;
    CK(cublasCreate(&handle));
    CK(cublasSetMathMode(handle,CUBLAS_PEDANTIC_MATH));
    const float alpha=1,beta=0;
    auto gemm=[&](int a,const float* in,int cols,float* out) {
        CK(cublasSgemm(handle,CUBLAS_OP_T,CUBLAS_OP_N,D,cols,D,&alpha,mat[a],D,in,D,&beta,out,D));
    };
    gemm(0,dx,m,g);
    gemm(1,dx,m,u);
    reference_h<<<n*D/256,256>>>(di,g,u,hidden);
    gemm(2,hidden,n,parts);
    reference_y<<<m*D/256,256>>>(di,dw,parts,ref);
    CK(cudaDeviceSynchronize());
    CK(cudaMemset(parts,0xff,n*D*4));
    auto launch=[&](bool loop) {
        int step=loop?1:m;
        for (int i=0;i<m;i+=step)
            run(planes,gu,dn,dx+i*D,di+i*K,nullptr,parts+i*K*D,step,10.f,ws,nullptr,fp32);
        combine(parts,dw,y,m,nullptr);
    };
    launch(false);
    CK(cudaDeviceSynchronize());
    std::vector<float> result(m*D),oracle(m*D);
    CK(cudaMemcpy(result.data(),y,m*D*4,cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(oracle.data(),ref,m*D*4,cudaMemcpyDeviceToHost));
    double peak=0,xx=0,yy=0,xy=0,maxkl=0,kl=0;
    for (int t=0;t<m;t++) {
        auto a=oracle.data()+t*D,b=result.data()+t*D;
        double ma=*std::max_element(a,a+D),mb=*std::max_element(b,b+D),sa=0,sb=0,diff=0;
        for (int j=0;j<D;j++) {
            double v=a[j],z=b[j];
            if (!std::isfinite(v)||!std::isfinite(z)) {
                fprintf(stderr,"nonfinite at t=%d j=%d ref=%g got=%g\n",t,j,v,z);
                return 3;
            }
            peak=std::max(peak,fabs(v-z));
            xx+=v*v;yy+=z*z;xy+=v*z;
            sa+=exp(v-ma);sb+=exp(z-mb);
            diff+=exp(v-ma)*((v-ma)-(z-mb));
        }
        double row=diff/sa+log(sb/sa);
        kl+=row;
        maxkl=std::max(maxkl,row);
    }
    cudaEvent_t begin,end;
    CK(cudaEventCreate(&begin));
    CK(cudaEventCreate(&end));
    auto time=[&](bool loop,int reps) {
        CK(cudaEventRecord(begin));
        for (int i=0;i<reps;i++) launch(loop);
        CK(cudaEventRecord(end));
        CK(cudaEventSynchronize(end));
        float ms;
        CK(cudaEventElapsedTime(&ms,begin,end));
        return ms*1000/reps;
    };
    std::vector<float> us;
    for (int r=0;r<5;r++) us.push_back(time(false,m<=16?10:1));
    std::sort(us.begin(),us.end());
    std::vector<float> repeat(m*D);
    CK(cudaMemcpy(repeat.data(),y,m*D*4,cudaMemcpyDeviceToHost));
    if (repeat!=result) {fprintf(stderr,"non-deterministic repeat\n");return 4;}
    if (m>=FirstMma && !fp32) {
        // Expert-major first collects token-major inputs and then packs
        // expert-local hidden rows. Compare a second independently sorted
        // order, including full and partial tiles, byte for byte.
        std::vector<int> sorted;
        std::vector<Tile> tiles;
        for (int e=0;e<E;e++) {
            int start=int(sorted.size());
            for (int j=0;j<n;j++) if (ids[j]==e) sorted.push_back(j);
            for (int j=0;j<cnt[e];j+=64) tiles.push_back({e,start+j,std::min(64,cnt[e]-j)});
        }
        auto* pairs=upload(sorted);
        auto* plan=upload(tiles);
        auto* q=alloc<char>(2ull*m*D);
        auto* h=alloc<char>(2ull*n*D);
        // Simulate the separate attention chunks of an expert-major pass.
        pack_prompt(dx,q,m/2,nullptr);
        pack_prompt(dx+(m/2)*D,q+2*(m/2)*D,m-m/2,nullptr);
        CK(cudaMemset(parts,0xff,size_t(n)*D*4));
        run_sorted(planes,gu,dn,q,pairs,plan,int(tiles.size()),h,parts,10.f,nullptr);
        combine(parts,dw,y,m,nullptr);
        CK(cudaMemcpy(repeat.data(),y,m*D*4,cudaMemcpyDeviceToHost));
        if (repeat!=result) {fprintf(stderr,"compact route mismatch\n");return 11;}
        CK(cudaFree(plan));
        CK(cudaFree(pairs));
        CK(cudaFree(h));
        if (const char* mode=std::getenv("STRATA_HY41_MOE_TC"); mode && !std::strcmp(mode,"int8")) {
            dense_int8(gu,bank[0],dx,D,D,m,ref,q,nullptr);
            CK(cudaMemcpy(repeat.data(),ref,m*D*4,cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(oracle.data(),g,m*D*4,cudaMemcpyDeviceToHost));
            double diff=0, power=0;
            for (int i=0;i<m*D;i++) {
                diff+=double(repeat[i]-oracle[i])*(repeat[i]-oracle[i]);
                power+=double(oracle[i])*oracle[i];
            }
            printf("compact_exact=1 dense_rel_l2=%.7g ",sqrt(diff/power));
            if (!(diff<0.0004*power)) return 12;
        }
        CK(cudaFree(q));
    }
    // Disjoint cache hit and miss passes: first use a physical slot map,
    // then a per-pair index. Every missing row must remain untouched.
    std::vector<int> slots(E),index(n);
    for (int e=0;e<E;e++) slots[e]=(e&1)?e:-1;
    for (int p=0;p<n;p++) index[p]=(ids[p]&1)?-1:ids[p];
    int* ds=upload(slots);
    int* dp=upload(index);
    CK(cudaMemset(parts,0xff,n*D*4));
    run(planes,gu,dn,dx,di,ds,parts,m,10.f,ws,nullptr,fp32);
    float fold_us=0;
    if (!fp32 && m <= 8) {
        CK(cudaEventRecord(begin));
        for (int i=0; i<20; ++i)
            weighted(planes,gu,dn,dx,di,ds,dw,y,m,10.f,ws,nullptr);
        CK(cudaEventRecord(end));
        CK(cudaEventSynchronize(end));
        CK(cudaEventElapsedTime(&fold_us,begin,end));
        fold_us*=1000.f/20;
        // Missing slots must contribute zero even if scratch starts dirty.
        CK(cudaMemset(parts,0,n*D*4));
        run(planes,gu,dn,dx,di,ds,parts,m,10.f,ws,nullptr);
        combine(parts,dw,y,m,nullptr);
        std::vector<float> masked(m*D);
        CK(cudaMemcpy(masked.data(),y,m*D*4,cudaMemcpyDeviceToHost));
        CK(cudaMemset(ws,0xff,scratch(m)));
        cudaStream_t st;
        cudaGraph_t graph;
        cudaGraphExec_t executable;
        CK(cudaStreamCreateWithFlags(&st,cudaStreamNonBlocking));
        CK(cudaStreamBeginCapture(st,cudaStreamCaptureModeThreadLocal));
        weighted(planes,gu,dn,dx,di,ds,dw,y,m,10.f,ws,st);
        CK(cudaStreamEndCapture(st,&graph));
        size_t nodes=0;
        CK(cudaGraphGetNodes(graph,nullptr,&nodes));
        const char* reuse=std::getenv("STRATA_HY41_MOE_REUSE");
        const bool one=m>1 && reuse && !std::strcmp(reuse,"1") &&
            ((gu==dn && (gu==16 || gu==18 || gu==22 || gu==12)) || (gu==11 && dn==12));
        if (nodes!=(one ? 1u : 2u)) {fprintf(stderr,"unexpected graph size %zu\n",nodes);return 7;}
        CK(cudaGraphInstantiate(&executable,graph,nullptr,nullptr,0));
        auto replay=[&](const std::vector<float>& expected) {
            CK(cudaGraphLaunch(executable,st));
            CK(cudaStreamSynchronize(st));
            CK(cudaMemcpy(repeat.data(),y,m*D*4,cudaMemcpyDeviceToHost));
            return std::memcmp(repeat.data(),expected.data(),m*D*4)==0;
        };
        if (!replay(masked)) {fprintf(stderr,"rank fold mismatch\n");return 8;}
        std::vector<int> identity(E);
        for (int e=0;e<E;++e) identity[e]=e;
        CK(cudaMemcpy(ds,identity.data(),E*4,cudaMemcpyHostToDevice));
        if (!replay(result)) {fprintf(stderr,"resident fold mismatch\n");return 9;}
        CK(cudaMemset(ds,0xff,E*4));
        if (!replay(std::vector<float>(m*D))) {fprintf(stderr,"stale slot map\n");return 10;}
        CK(cudaGraphExecDestroy(executable));
        CK(cudaGraphDestroy(graph));
        CK(cudaStreamDestroy(st));
    }
    auto misses=planes;
    misses.index=dp;
    run(misses,gu,dn,dx,di,nullptr,parts,m,10.f,ws,nullptr,fp32);
    combine(parts,dw,y,m,nullptr);
    CK(cudaMemcpy(repeat.data(),y,m*D*4,cudaMemcpyDeviceToHost));
    if (repeat!=result) {fprintf(stderr,"split route mismatch\n");return 5;}
    // The tensor-core prompt route rounds its input to half. Its gate
    // is FP32 KL, not bit equality with Q8 verify.
    const char* cut=std::getenv("STRATA_HY41_MOE_MMA_MIN");
    if (m<=16 && (fp32 || !cut || m<std::clamp(std::atoi(cut),16,FirstMma))) {
        launch(true);
        CK(cudaMemcpy(repeat.data(),y,m*D*4,cudaMemcpyDeviceToHost));
        if (repeat!=result) {fprintf(stderr,"verify vs decode mismatch\n");return 6;}
    }
    float baseline=argc>5 && !fp32?time(true,m<=16?10:1):0;
    printf("gu=%d dn=%d m=%d active=%d us=%.3f loop_us=%.3f masked_fold_us=%.3f GBs=%.3f TFLOPs=%.4f max_abs=%.8g cos=%.10f mean_kl=%.9g max_kl=%.9g\n",
        gu,dn,m,active,us[2],baseline,fold_us,active*(2.*bytes(gu)+bytes(dn))/us[2]/1e3,
        6.*n*D*D/us[2]/1e6,peak,xy/sqrt(xx*yy),kl/m,maxkl);
    CK(cublasDestroy(handle));
    CK(cudaDeviceReset());
    return maxkl<(fp32 ? 1e-8 : 0.005) && xx>0 && yy>0 ? 0 : 1;
}
