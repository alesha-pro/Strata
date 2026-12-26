// Shared hy4-flash device argmax: preserve lowest-ID ties and reject any nonfinite
// input. The vocabulary is split across 64 blocks; no host round trip.
struct PickPart {float value;int id,bad;};
template <bool Batched>
__global__ void pick_parts_k(const float* logits,int n,PickPart* parts,int excluded) {
    if constexpr (Batched) { logits += blockIdx.y * n; parts += blockIdx.y * 64; }
    __shared__ float sv[8];__shared__ int si[8],sb[8];
    float best=-INFINITY;int id=n,bad=0;
    for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=gridDim.x*blockDim.x) {
        const float v=logits[i];bad|=!isfinite(v);if(i==excluded)continue;
        if(v>best||(v==best&&i<id)){best=v;id=i;}
    }
    for(int d=16;d;d/=2){float v=__shfl_down_sync(0xffffffff,best,d);int j=__shfl_down_sync(0xffffffff,id,d);
        bad|=__shfl_down_sync(0xffffffff,bad,d);if(v>best||(v==best&&j<id)){best=v;id=j;}}
    const int lane=threadIdx.x%32,warp=threadIdx.x/32;
    if(!lane){sv[warp]=best;si[warp]=id;sb[warp]=bad;}__syncthreads();
    if(!warp){best=lane<8?sv[lane]:-INFINITY;id=lane<8?si[lane]:n;bad=lane<8?sb[lane]:0;
        for(int d=16;d;d/=2){float v=__shfl_down_sync(0xffffffff,best,d);int j=__shfl_down_sync(0xffffffff,id,d);
            bad|=__shfl_down_sync(0xffffffff,bad,d);if(v>best||(v==best&&j<id)){best=v;id=j;}}
        if(!lane)parts[blockIdx.x]={best,id,bad};}
}
template <bool Batched>
__global__ void pick_merge_k(const PickPart* parts,int* token,int* output) {
    if constexpr (Batched) { parts += blockIdx.x * 64; output += blockIdx.x; }
    const int lane=threadIdx.x;float best=-INFINITY;int id=INT_MAX,bad=0;
    for(int i=lane;i<64;i+=32){auto p=parts[i];bad|=p.bad;if(p.value>best||(p.value==best&&p.id<id)){best=p.value;id=p.id;}}
    for(int d=16;d;d/=2){float v=__shfl_down_sync(0xffffffff,best,d);int j=__shfl_down_sync(0xffffffff,id,d);
        bad|=__shfl_down_sync(0xffffffff,bad,d);if(v>best||(v==best&&j<id)){best=v;id=j;}}
    if(!lane){*output=bad?-1:id;if(token)*token=*output;}
}
inline void device_pick(const float* logits,int n,PickPart* scratch,int* token,int* out,cudaStream_t stream,int excluded=-1) {
    pick_parts_k<false><<<64,256,0,stream>>>(logits,n,scratch,excluded);
    pick_merge_k<false><<<1,32,0,stream>>>(scratch,token,out);
}
inline void device_pick_rows(const float* logits, int n, int rows, PickPart* scratch,
                             int* out, cudaStream_t stream, int excluded) {
    pick_parts_k<true><<<dim3(64, rows), 256, 0, stream>>>(logits, n, scratch, excluded);
    pick_merge_k<true><<<rows, 32, 0, stream>>>(scratch, nullptr, out);
}

// Hy4.1 FP32 gates. Preserve the reference's six float2 steps and both
// XOR reduction trees. Reuse each gate pair across all activation rows.
template<int Tokens>
__global__ void __launch_bounds__(256) router_tile_k(
        const float2* __restrict__ gate, const float2* __restrict__ input, float* __restrict__ logits) {
    constexpr int pairs=3072/2;
    const int tid=threadIdx.x, row=blockIdx.x;
    float acc[Tokens]={};
#pragma unroll
    for (int k=0;k<pairs;k+=256) {
        const auto w=gate[row*pairs+k+tid];
#pragma unroll
        for (int t=0;t<Tokens;++t) {
            const auto x=input[t*pairs+k+tid];
            acc[t]+=w.x*x.x;
            acc[t]+=w.y*x.y;
        }
    }
    __shared__ float partial[Tokens][8];
#pragma unroll
    for (int t=0;t<Tokens;++t) {
        float v=acc[t];
#pragma unroll
        for (int d=16;d;d>>=1) v+=__shfl_xor_sync(0xffffffffu,v,d);
        if (!(tid&31)) partial[t][tid/32]=v;
    }
    __syncthreads();
    // Four reductions per warp. Only eight lanes of the reference tree
    // contain data. One zero add preserves the sign effect of its two.
    const int group=tid/8;
    if (tid<((Tokens+3)/4)*32) {
        float v=group<Tokens ? partial[group][tid%8]+0.f : 0.f;
#pragma unroll
        for (int d=4;d;d>>=1) v+=__shfl_xor_sync(0xffffffffu,v,d,8);
        if (!(tid&7) && group<Tokens) logits[group*512+row]=v;
    }
}

// Sort 32 distinct IDs. The float and tie comparisons must both run in
// every lane: short-circuiting the two orderings diverges at each shuffle.
struct RouterCandidate { float rank; int id; };
__device__ __forceinline__ RouterCandidate router_exchange(
        RouterCandidate c, int lane, int delta, bool descending) {
    const float rank=__shfl_xor_sync(0xffffffffu,c.rank,delta);
    const int id=__shfl_xor_sync(0xffffffffu,c.id,delta);
    const bool better=(rank>c.rank) | ((rank==c.rank) & (id<c.id));
    // IDs are distinct, so reversing a pair only needs the complement.
    // An unordered comparison must leave both lanes unchanged.
    const bool ordered=(rank==rank) & (c.rank==c.rank);
    const bool high=descending == ((lane&delta)==0);
    const bool take=(high==better) & ordered;
    return {take ? rank : c.rank,take ? id : c.id};
}

// One lane per expert. Each merging warp writes its own left input, never
// a compacted row that another warp might still be reading.
template<int Experts>
__global__ void router_pick_k(const float* logits,const float* bias,const int* slot_of,
                              int* ids,float* weights,int* slots,float scale) {
    static_assert(Experts==512);
    __shared__ float prob[Experts];
    __shared__ RouterCandidate top[16][16];
    const int tid=threadIdx.x,lane=tid&31,warp=tid>>5;
    const int t=blockIdx.x;
    const float p=1.f/(1.f+expf(-logits[t*Experts+tid]));
    prob[tid]=p;
    RouterCandidate c{p+(bias ? bias[tid] : 0.f),tid};
#pragma unroll
    for (int k=2;k<=32;k*=2) {
#pragma unroll
        for (int d=k/2;d;d/=2) c=router_exchange(c,lane,d,(lane&k)==0);
    }
    if (lane<16) top[warp][lane]=c;
#pragma unroll
    for (int stride=1;stride<16;stride*=2) {
        __syncthreads();
        const int left=2*stride*warp;
        if (left<16) {
            c=lane<16 ? top[left][lane] : top[left+stride][31-lane];
#pragma unroll
            for (int d=16;d;d/=2) c=router_exchange(c,lane,d,true);
            if (lane<16 && stride<8) top[left][lane]=c;
        }
    }
    if (!warp) {
        const float selected=prob[c.id];
        float sum=0;
#pragma unroll
        for (int i=0;i<16;++i) sum+=__shfl_sync(0xffffffffu,selected,i);
        if (lane<16) {
            const int out=t*16+lane;
            ids[out]=c.id;
            weights[out]=selected/fmaxf(sum,6.103515625e-5f)*(scale!=0.f ? scale : 1.f);
            if (slot_of && slots) slots[out]=slot_of[c.id];
        }
    }
}
