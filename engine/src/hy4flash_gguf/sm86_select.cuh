// SPDX-License-Identifier: MIT
// One 512-thread block per row. All comparisons use the same transformed
// float bits as select_radix_k (including signed zero and ties).
#pragma once
namespace strata::hy4_flash::flash86 {
__device__ __forceinline__ unsigned ordered(float f) {
    unsigned u=__float_as_uint(f);
    return u>>31 ? ~u : u|0x80000000u;
}

__device__ __forceinline__ int prefix(int n) {
#pragma unroll
    for (int d=1;d<32;d*=2) {
        int prev=__shfl_up_sync(0xffffffff,n,d);
        if ((threadIdx.x&31)>=d) n+=prev;
    }
    return n;
}

// Exclusive offsets for the two ordered streams. Keep the counts separate
// so a row with 65536 equal keys cannot overflow a packed 16-bit field.
template<int Threads>
__device__ __forceinline__ int2 block_prefix(int above, int equal, int2* sums) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    int a = prefix(above), e = prefix(equal);
    if (lane == 31) sums[w] = {a,e};
    __syncthreads();
    if (!w) {
        int2 v = lane < Threads / 32 ? sums[lane] : make_int2(0,0);
        int2 prior = {prefix(v.x) - v.x, prefix(v.y) - v.y};
        if (lane < Threads / 32) sums[lane] = prior;
    }
    __syncthreads();
    return {sums[w].x + a - above, sums[w].y + e - equal};
}

struct Selection {
    union {
        unsigned candidates[2048];
        uint2 ballots[2048];
    };
    int hist[256], count, rank;
    unsigned cut, sample[16];
    int sums[16];
};

__device__ __forceinline__ bool sampled(Selection& b, const float* scores, int nv, int keep,
                                        int kpool, int* out) {
#if __CUDA_ARCH__ >= 800
    // Short verify batches have too few independent rows to hide a failed
    // sample on correlated keys. Retain the parallel prefix on the exact
    // radix path. The fused prefill grid puts its row count in gridDim.y.
    if (gridDim.x <= 8 && gridDim.y == 1) return false;
    // At 32K tokens the sample and compact passes cost more than a full scan.
    if (nv<12288 || nv>65536 || keep<384 || keep>512) return false;
    const int tid=threadIdx.x, w=tid/32, lane=tid%32;
    // Sixteen disjoint samples. The fourth smallest maximum is a
    // deliberately low estimate. No estimate is trusted without a count.
    unsigned m=0;
    for (int j=tid*32;j<nv;j+=512*32) m=max(m,ordered(scores[j]));
    m=__reduce_max_sync(0xffffffff,m);
    if (!lane) b.sample[w]=m;
    if (!tid) b.count=0;
    __syncthreads();
    if (tid<16) {
        unsigned x=b.sample[tid];
        int rank=0;
#pragma unroll
        for (int i=0;i<16;++i) rank+=b.sample[i]<x || (b.sample[i]==x && i<tid);
        if (rank==3) b.cut=x;
    }
    __syncthreads();
    unsigned bound=b.cut;
    for (int j=w*32; j<nv; j+=512) {
        unsigned x=j+lane<nv ? ordered(scores[j+lane]) : 0;
        unsigned mask=__ballot_sync(0xffffffff,j+lane<nv && x>=bound);
        if (mask) {
            int off=lane==0 ? atomicAdd(&b.count,__popc(mask)) : 0;
            off=__shfl_sync(0xffffffff,off,0)+__popc(mask & ((1u<<lane)-1));
            if ((mask>>lane)&1u && off<2048) b.candidates[off]=x;
        }
    }
    __syncthreads();
    const int n=b.count;
    if (n<keep || n>2048) return false;
    if (!tid) b.rank=keep;
    unsigned cut=0, mask=0;
    // Exact order statistic on survivors. Warp zero scans 32 groups
    // (eight bins each), then finds the digit within the winning group.
#pragma unroll
    for (int shift=24;shift>=0;shift-=8) {
        if (tid<256) b.hist[tid]=0;
        __syncthreads();
        for (int i=tid;i<n;i+=512) {
            unsigned x=b.candidates[i];
            if ((x&mask)==cut) atomicAdd(&b.hist[(x>>shift)&255],1);
        }
        __syncthreads();
        if (!w) {
            int total=0;
#pragma unroll
            for (int i=0;i<8;++i) total+=b.hist[255-lane*8-i];
            int rem=b.rank-(prefix(total)-total);
            __syncwarp();
            if (rem>0 && rem<=total) {
                int k=255-lane*8;
                while (rem>b.hist[k]) rem-=b.hist[k--];
                b.rank=rem;
                b.cut=cut|(unsigned(k)<<shift);
            }
        }
        __syncthreads();
        cut=b.cut; mask|=255u<<shift;
    }
    // Compact in original order. Two 32-bit ballots hold the status of
    // each 32 scores. Prefix sums pack greater/equal counts into two halves.
    int groups=(nv+31)/32;
    for (int i=w;i<groups;i+=16) {
        int j=i*32+lane;
        unsigned x=j<nv ? ordered(scores[j]) : 0;
        unsigned gt=__ballot_sync(0xffffffff,j<nv && x>cut);
        unsigned eq=__ballot_sync(0xffffffff,j<nv && x==cut);
        if (!lane) b.ballots[i]={gt,eq};
    }
    __syncthreads();
    int span=(groups+511)/512;
    int start=tid*span, end=min(groups,start+span), cnt=0;
    for (int i=start;i<end;++i) {
        uint2 a=b.ballots[i];
        cnt+=__popc(a.x)+(__popc(a.y)<<16);
    }
    int scan=prefix(cnt);
    if (lane==31) b.sums[w]=scan;
    __syncthreads();
    if (!w) {
        int n0=lane<16 ? b.sums[lane] : 0;
        int v=prefix(n0);
        if (lane<16) b.sums[lane]=v-n0;
    }
    __syncthreads();
    int prior=b.sums[w]+scan-cnt;
    int ties=max(0,b.rank-(prior>>16));
    int at=(prior&65535)+min(prior>>16,b.rank);
    for (int i=start;i<end;++i) {
        uint2 a=b.ballots[i];
        while (ties && a.y) { a.x|=a.y&-a.y; a.y&=a.y-1; --ties; }
        while (a.x) {
            int j=i*32+__ffs(a.x)-1;
            for (int k=0;k<kpool;++k) out[at*kpool+k]=j*kpool+k;
            ++at; a.x&=a.x-1;
        }
    }
    return true;
#else
    return false;
#endif
}
} // namespace strata::hy4_flash::flash86
