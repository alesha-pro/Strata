// SPDX-License-Identifier: MIT
// A single graph node for a verify window. All CTAs reside on the GPU for
// the lifetime of the launch. No device work queue survives a graph replay.
namespace reuse {
struct Plan {
    int count;
    Tile jobs[8*K];
    int pairs[8*K*8];
    Q8 x[8*B], hidden[8*K*B];
    float partial[8*K*D];
};

// Partition by physical slot, not by router ID. A hot expert can be absent
// for some tokens of the same verify window after a cache transition.
__device__ inline void plan(Plan* p, ExpertGroup w, const int* ids, const int* map, int n, int batch) {
    const int l = threadIdx.x%32;
    const int i = batch*8+threadIdx.x/32;
    if (i>=n) return;
    const int e = slot(w,ids,map,i);
    if (e<0) return;
    int count = 0;
    for (int base=0;base<n;base+=32) {
        const int j=base+l;
        unsigned hit=__ballot_sync(~0u,j<n && ids[j]==ids[i] && slot(w,ids,map,j)==e);
        if (!hit) continue;
        if (base+__ffs(hit)-1<i) return;
        if (hit&(1u<<l))
            p->pairs[8*i+count+__popc(hit&((1u<<l)-1))]=j;
        count+=__popc(hit);
    }
    if (!l) p->jobs[atomicAdd(&p->count,1)]={e,8*i,count};
}

template<int T,bool GU>
__device__ __forceinline__ void execute(Plan* p, ExpertGroup w, float* parts, float clamp, float* tmp) {
    const int nt=p->count*B;
    for (int k=blockIdx.x;k<nt;k+=gridDim.x) {
        const Tile job=p->jobs[k/B];
        const Ptr a=GU ? Ptr(w.gate)+w.gate_stride*job.slot : Ptr(w.down)+w.down_stride*job.slot;
        const Ptr b=Ptr(w.up)+w.up_stride*job.slot;
        const Q8* x=GU ? p->x : p->hidden;
        const int f=k%B;
        if (job.count==1)
            small_rows<T,GU,1>(job,p->pairs,a,b,x,p->hidden,parts,clamp,tmp,false,0,f);
        else if (job.count==2)
            small_rows<T,GU,2>(job,p->pairs,a,b,x,p->hidden,parts,clamp,tmp,false,0,f);
        else
            small_rows<T,GU,8>(job,p->pairs,a,b,x,p->hidden,parts,clamp,tmp,false,0,f);
        if constexpr (GU) __syncthreads();
    }
}

template<int G,int H>
__global__ __launch_bounds__(256,2) void persistent(ExpertGroup w, const int* ids, const int* map,
        const float* x, const float* weights, float* y, float* parts, int m, float clamp, Plan* p) {
    const auto grid=cooperative_groups::this_grid();
    __shared__ float tmp[8*32];
    const int i=blockIdx.x*256+threadIdx.x;
    if (!i) p->count=0;
    for (int j=i;j<m*D;j+=gridDim.x*256) pack(x[j],p->x+j/32);
    grid.sync();
    for (int base=blockIdx.x;base<m*K/8;base+=gridDim.x)
        plan(p,w,ids,map,m*K,base);
    grid.sync();
    float* out=weights ? p->partial : parts;
    execute<G,true>(p,w,out,clamp,tmp);
    grid.sync();
    execute<H,false>(p,w,out,clamp,tmp);
    if (!weights) return;
    grid.sync();
    for (int j=i;j<m*D;j+=gridDim.x*256) {
        float sum=0;
        #pragma unroll
        for (int r=0;r<K;r++) {
            int pick=j/D*K+r;
            float v=slot(w,ids,map,pick)>=0 ? out[pick*D+j%D] : 0.f;
            sum=r ? __fmaf_rn(v,weights[pick],sum) : __fmul_rn(v,weights[pick]);
        }
        y[j]=sum;
    }
}

bool supported(int g,int h) {
    return (g==h && (g==16 || g==18 || g==22 || g==12)) || (g==11 && h==12);
}

void launch(ExpertGroup w, int gu, const float* x, const int* ids, const int* map, float* parts,
            const float* weights, float* y, int m, float clamp, void* workspace, cudaStream_t st) {
    using Kernel=decltype(&persistent<16,16>);
    Kernel fn = gu==16 ? persistent<16,16> : gu==18 ? persistent<18,18> :
                gu==22 ? persistent<22,22> : gu==11 ? persistent<11,12> : persistent<12,12>;
    int dev,blocks;
    auto check=[](cudaError_t err) {
        if (err!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
    };
    check(cudaGetDevice(&dev));
    check(cudaDeviceGetAttribute(&blocks,cudaDevAttrMultiProcessorCount,dev));
    // __launch_bounds__ guarantees room for two blocks/SM on GA102.
    void* args[]={&w,&ids,&map,&x,&weights,&y,&parts,&m,&clamp,&workspace};
    check(cudaLaunchCooperativeKernel(reinterpret_cast<void*>(fn),2*blocks,256,args,0,st));
}
} // namespace reuse
