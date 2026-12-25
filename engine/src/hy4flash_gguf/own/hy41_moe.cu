// SPDX-License-Identifier: MIT
// Native GGUF LatentMoE on GA102. No global weight expansion.
#include "hy41_moe.hpp"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <cooperative_groups.h>
#include <stdexcept>
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <type_traits>
#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "strata/quant/strata-quant-common.h"

namespace strata::hy4_flash::sm86 {
namespace {
using U = unsigned char;
using Ptr = const U*;
constexpr int B = D / 32;
// At low occupancy a 64-column MMA would compute mostly discarded lanes.
// Split long runs of a hot expert into consecutive 16-column tiles.
struct Q8 { int q[8]; half d, sum; };
static_assert(sizeof(Q8) == 36);

__device__ inline unsigned short u16(Ptr p) { return *reinterpret_cast<const unsigned short*>(p); }
__device__ inline unsigned u32(Ptr p) { return u16(p) | (unsigned(u16(p+2)) << 16); }
__device__ inline float fp(Ptr p) { return __half2float(__ushort_as_half(u16(p))); }

// A half-subblock is always affine in 16 signed codes. Packing four
// together serves both dp4a and the shared-memory tensor core tile.
struct Codes { int q[4]; float d, bias; };
template<int T>
__device__ __forceinline__ Codes read16(Ptr row, int k) {
    Ptr p = row + (k / 256) * block_bytes(T);
    int h = (k >> 4) & 1, i = (k >> 5) & 7, j = i * 2 + h;
    Codes w{};
    if constexpr (T == 16 || T == 18 || T == 22) {
        unsigned bits = 0;
        if constexpr (T == 22) {
            w.d = fp(p) * (1 + 2 * ((p[74+i] >> (4*h)) & 15)) * 0.125f;
        } else {
            bits = u32(p + (T == 16 ? 6 + 8*i : 66 + 4*i));
            w.d = fp(p) * (1 + 2 * (bits >> 28)) * (T == 16 ? 0.125f : 0.25f);
        }
        #pragma unroll
        for (int a=0; a<2; ++a) {
            int l = 2*h + a;
            unsigned sign;
            uint64_t mag;
            if constexpr (T == 22) {
                sign = p[34+4*i+l];
                int code = p[2+4*i+l] | (((p[66+i] >> (2*l)) & 3) << 8);
                mag = iq2s_grid[code];
            } else {
                sign = ksigns_iq2xs[(bits >> (7*l)) & 127];
                Ptr q = p + 2 + 8*i;
                if constexpr (T == 16) mag = iq2xxs_grid[q[l]];
                else mag = iq3xxs_grid[q[2*l]] | (uint64_t(iq3xxs_grid[q[2*l+1]]) << 32);
            }
            #pragma unroll
            for (int n=0; n<2; ++n) {
                unsigned v = unsigned(mag >> (32*n));
                unsigned mask = __vcmpeq4(((sign >> (4*n)) * 0x01010101u) & 0x08040201u, 0);
                w.q[2*a+n] = (v & mask) | (__vsub4(0,v) & ~mask);
            }
        }
    } else {
        if constexpr (T == 11) {
            int s = ((p[96+j%8] >> (4*(j/8))) & 15) | (((p[104+j%4] >> (2*(j/4))) & 3) << 4);
            w.d = fp(p+108) * (s-32);
        } else if constexpr (T == 12 || T == 13) {
            Ptr s = p+4;
            int sc = i<4 ? s[i]&63 : (s[i+4]&15) | ((s[i-4]>>6)<<4);
            int mn = i<4 ? s[i+4]&63 : (s[i+4]>>4) | ((s[i]>>6)<<4);
            w.d = fp(p)*sc;
            w.bias = -fp(p+2)*mn;
        } else if constexpr (T == 14) {
            w.d = fp(p+208) * static_cast<signed char>(p[192+j]);
        } else if constexpr (T == 23) {
            int sc = ((p[4+i/2] >> (4*(i%2))) & 15) | (((u16(p+2) >> (2*i)) & 3) << 4);
            w.d = fp(p)*(sc-32);
        } else if constexpr (T == 40) {
            p += 36*(j/4);
            int v = p[j%4] & 127, e = v>>3;
            w.d = v==127 ? 0.f : (e ? __int_as_float((e+119)<<23) * (1.f+(v&7)*0.125f)
                                    : (v&7)*0x1p-10f);
        }
        #pragma unroll
        for (int a=0; a<4; ++a) {
            unsigned word=0;
            #pragma unroll
            for (int b=0; b<4; ++b) {
                int r=4*a+b, l=h*16+r, v;
                if constexpr (T == 11)
                    v = ((p[32+32*(i/4)+l] >> (2*(i%4))) & 3) - (((p[l]>>i)&1) ? 0 : 4);
                if constexpr (T == 12 || T == 13) {
                    v = (p[(T==12?16:48)+32*(i/2)+l] >> (4*(i%2))) & 15;
                    if constexpr (T == 13) v |= ((p[16+l]>>i)&1)<<4;
                }
                if constexpr (T == 14)
                    v = (((p[64*(i/4)+32*(i%2)+l] >> (4*((i/2)%2))) & 15)
                         | (((p[128+32*(i/4)+l] >> (2*(i%4))) & 3)<<4)) - 32;
                if constexpr (T == 23) v = kvalues_iq4nl[(p[8+16*i+r] >> (4*h)) & 15];
                if constexpr (T == 40) v = kvalues_fp4[(p[4+8*(j%4)+r%8] >> (4*(r/8))) & 15];
                word |= unsigned(v & 255) << (8*b);
            }
            w.q[a]=word;
        }
    }
    return w;
}

__device__ inline float activate(float g, float u, float c) {
    g = fminf(c,g);
    return (g/(1.f+expf(-g))) * fminf(c,fmaxf(-c,u));
}

__device__ inline void pack(float v, Q8* out) {
    int lane = threadIdx.x%32;
    float peak=fabsf(v);
    #pragma unroll
    for (int d=16; d; d/=2) peak=fmaxf(peak,__shfl_xor_sync(~0u,peak,d));
    float scale=peak/127.f;
    int q=peak ? __float2int_rn(v*(127.f/peak)) : 0;
    reinterpret_cast<signed char*>(out->q)[lane]=q;
    #pragma unroll
    for (int d=16; d; d/=2) q+=__shfl_xor_sync(~0u,q,d);
    if (!lane) { out->d=__float2half(scale); out->sum=__float2half(q*scale); }
}

__global__ void quant(const float* x, Q8* y) {
    int t=blockIdx.x*256+threadIdx.x;
    pack(x[t],y+t/32);
}

// One device-side counting sort. Tiles retain the pair index, so even
// unordered scatter gives the same top-k reduction order.
__global__ void route(const int* ids, const int* map, const int* index, int n, int width, int* pairs, Tile* tiles, int* size) {
    __shared__ int count[E], start[E], cursor[E];
    int t=threadIdx.x;
    count[t]=0;
    __syncthreads();
    for (int i=t;i<n;i+=E) if (!index || index[i]>=0) atomicAdd(&count[ids[i]],1);
    __syncthreads();
    if (!t) {
        int p=0;
        for (int i=0;i<E;i++) {
            cursor[i]=start[i]=p;
            p+=count[i];
        }
        *size=0;
    }
    __syncthreads();
    for (int i=t;i<n;i+=E) if (!index || index[i]>=0) pairs[atomicAdd(&cursor[ids[i]],1)]=i;
    __syncthreads();
    int slot=map ? map[t] : t;
    if (index && count[t]) slot=index[pairs[start[t]]];
    if (count[t] && slot>=0) {
        int pos=atomicAdd(size,(count[t]+width-1)/width);
        for (int i=0;i<count[t];i+=width)
            tiles[pos++]={slot,start[t]+i,min(width,count[t]-i)};
    }
}

__device__ inline float dot16(Codes w, const Q8& x, int h) {
    int sum=0;
    #pragma unroll
    for (int i=0;i<4;i++) sum=__dp4a(w.q[i],x.q[h*4+i],sum);
    return __fmul_rn(w.d,float(sum));
}

// Eight lanes own one row. For a repeated expert the weights stay in
// registers while the columns of its verify window pass through.
template<int T,bool GU,int N,bool Single=false>
__device__ __forceinline__ void small_rows(Tile tile, const int* pairs, Ptr a, Ptr b,
        const Q8* x, Q8* hidden, float* parts, float clamp, float* tmp, bool local = false,
        int start = 0, int feature = -1) {
    if (feature < 0) feature=blockIdx.x;
    int t=threadIdx.x, lane=t%8, r=(Single ? start : feature*32)+t/8;
    constexpr int stride=6*block_bytes(T);
    float g[N]={},u[N]={};
    #pragma unroll 1
    for (int k=lane;k<B;k+=8) {
        Codes g0=read16<T>(a+r*stride,32*k),g1=read16<T>(a+r*stride,32*k+16);
        Codes u0{},u1{};
        if constexpr (GU) {
            u0=read16<T>(b+r*stride,32*k);
            u1=read16<T>(b+r*stride,32*k+16);
        }
        #pragma unroll
        for (int j=0;j<N;j++) if (j<tile.count) {
            int p=pairs ? pairs[tile.start+j] : tile.start;
            const Q8& q=x[(local ? 0 : (GU?p/K:p)*B)+k];
            float d=__half2float(q.d),s=__half2float(q.sum);
            // Fix the order of contraction for single- and multi-column paths.
            // Otherwise NVCC can choose different FMAs after unrolling the verify loop.
            float gd=__fadd_rn(dot16(g0,q,0),dot16(g1,q,1));
            g[j]=__fmaf_rn(d,gd,__fmaf_rn(g0.bias,s,g[j]));
            if constexpr (GU) {
                float ud=__fadd_rn(dot16(u0,q,0),dot16(u1,q,1));
                u[j]=__fmaf_rn(d,ud,__fmaf_rn(u0.bias,s,u[j]));
            }
        }
    }
    #pragma unroll
    for (int j=0;j<N;j++) if (j<tile.count) {
        int p=pairs ? pairs[tile.start+j] : tile.start;
        #pragma unroll
        for (int i=4;i;i/=2) {
            g[j]+=__shfl_xor_sync(~0u,g[j],i);
            if constexpr (GU) u[j]+=__shfl_xor_sync(~0u,u[j],i);
        }
        if (!lane) {
            if constexpr (GU) tmp[j*32+t/8]=activate(g[j],u[j],clamp);
            else parts[p*D+r]=g[j];
        }
    }
    if constexpr (GU) {
        __syncthreads();
        if constexpr (Single) {
            if (t < 128) pack(tmp[t],hidden+(start+t)/32);
            __syncthreads();
        } else for (int j=t/32;j<tile.count;j+=8) {
            int p=pairs ? pairs[tile.start+j] : tile.start;
            pack(tmp[j*32+t%32],hidden+p*B+feature);
        }
    }
}

template<int T,bool GU>
__global__ void small(ExpertGroup w, const int* ids, const int* map, const Tile* tiles, const int* size,
        const int* pairs, const Q8* x, Q8* hidden, float* parts, float clamp) {
    __shared__ float tmp[16*32];
    int y=blockIdx.y;
    Tile tile;
    if (tiles) {
        if (y>=*size) return;
        tile=tiles[y];
    } else {
        int e=ids ? ids[y] : y;
        tile={w.index ? w.index[y] : (map ? map[e] : e),y,1};
        if (tile.slot<0) return;
    }
    Ptr a=GU ? Ptr(w.gate)+w.gate_stride*tile.slot : Ptr(w.down)+w.down_stride*tile.slot;
    Ptr b=Ptr(w.up)+w.up_stride*tile.slot;
    if (tile.count==1) small_rows<T,GU,1>(tile,pairs,a,b,x,hidden,parts,clamp,tmp);
    else small_rows<T,GU,16>(tile,pairs,a,b,x,hidden,parts,clamp,tmp);
}

// A verifier wave contains at most 128 independent picks. Bypass the
// counting sort and stage a Q8 row in each active CTA. Negative slots never
// touch either plane, so CPU misses and staged experts can share parts.
__device__ inline int slot(ExpertGroup w, const int* ids, const int* map, int p) {
    if (w.index) return w.index[p];
    int e = ids ? ids[p] : p;
    return map ? map[e] : e;
}

template<int T>
__global__ void window_gate(ExpertGroup w, const int* ids, const int* map,
                             const float* input, Q8* hidden, float clamp) {
    __shared__ Q8 q[B];
    __shared__ float tmp[32];
    const int p = blockIdx.y;
    const int e = slot(w, ids, map, p);
    if (e < 0) return;
    #pragma unroll
    for (int c = threadIdx.x; c < D; c += 256)
        pack(input[p/K*D+c], q+c/32);
    __syncthreads();
    small_rows<T,true,1>({e,p,1}, nullptr, Ptr(w.gate)+w.gate_stride*e,
                          Ptr(w.up)+w.up_stride*e, q, hidden, nullptr, clamp, tmp, true);
}

// Quantize once on the producer with the exact pack used by window_gate.
// One warp also routes all K picks to their physical slots. No counter or
// device-to-host round trip is needed to size a replay's grid.
template<int R>
__global__ void post_rows(PeerTargets dst, const int* placement, const float* x,
                          const int* ids, const float* weights, int m) {
    constexpr int block = 256, vectors = block/32*sizeof(Q8)/sizeof(uint4);
    __shared__ __align__(16) Q8 image[block/32];
    int t = threadIdx.x;
    pack(x[blockIdx.x*block+t],image+t/32);
    __syncthreads();
    if (t < vectors) {
        uint4 v = reinterpret_cast<const uint4*>(image)[t];
        #pragma unroll
        for (int g=0; g<R; ++g)
            static_cast<uint4*>(dst.rank[g].input)[blockIdx.x*vectors+t] = v;
    }
    if (blockIdx.x < m && t < 32) {
        int p = blockIdx.x*K+t;
        int loc = t<K ? placement[ids[p]] : -1;
        #pragma unroll
        for (int g=0; g<R; ++g) {
            bool mine = loc >= g*E && loc < (g+1)*E;
            unsigned mask = __ballot_sync(~0u,mine);
            if (t<K) {
                dst.rank[g].slots[p] = mine ? loc-g*E : -1;
                dst.rank[g].weights[p] = weights[p];
            }
            if (!t) dst.rank[g].slots[m*K+blockIdx.x] = mask;
        }
    }
    // Peer readers are ordered by the graph fork after this launch.
    __threadfence_system();
}

// One grid row per average local pick. Revisit the same row on overflow.
// Every rank keeps the original pick indices for ordered window_fold.
template<int T>
__global__ void peer_gate(ExpertGroup w, const Q8* input, Q8* hidden, float clamp, int m, int width) {
    __shared__ float tmp[32];
    int token = blockIdx.y/width;
    unsigned active = w.index[m*K+token];
    int count = __popc(active);
    for (int at=blockIdx.y%width; at<count; at+=width) {
        int p = token*K+int(__fns(active,0,at+1));
        int e = w.index[p];
        small_rows<T,true,1>({e,p,1},nullptr,Ptr(w.gate)+w.gate_stride*e,
                             Ptr(w.up)+w.up_stride*e,input,hidden,nullptr,clamp,tmp);
        // Warp zero reads the activation after all warps fill tmp.
        // Finish reading before the next pick starts overwriting it.
        if (at+width<count) __syncthreads();
    }
}

// One CTA per hit for the partial-offload path. Both the input and
// intermediate stay in shared memory. This trades parallelism for fewer
// launches, so retain the two-stage option for short, sparse windows.
template<int T>
__global__ __launch_bounds__(1024) void window_hit(ExpertGroup w, const int* ids,
        const int* map, const float* input, float* parts, float clamp) {
    __shared__ Q8 q[B], h[B];
    __shared__ float tmp[128];
    const int p = blockIdx.x;
    const int e = slot(w,ids,map,p);
    if (e < 0) return;
    for (int c = threadIdx.x; c < D; c += 1024) pack(input[p/K*D+c],q+c/32);
    __syncthreads();
    const Tile one{e,p,1};
    const Ptr gate = Ptr(w.gate) + w.gate_stride*e;
    const Ptr up = Ptr(w.up) + w.up_stride*e;
    const Ptr down = Ptr(w.down) + w.down_stride*e;
    #pragma unroll 1
    for (int i = 0; i < D; i += 128)
        small_rows<T,true,1,true>(one,nullptr,gate,up,q,h,nullptr,clamp,tmp,true,i);
    #pragma unroll 1
    for (int i = 0; i < D; i += 128)
        small_rows<T,false,1,true>(one,nullptr,down,nullptr,h,nullptr,parts,clamp,nullptr,true,i);
}

// Each warp owns four rows of one pick. Skip the inactive warps and
// consume all sixteen partials in the same order as moe_combine_multi.
template<int T, int Warps = K>
__global__ void window_fold(ExpertGroup w, const int* ids, const int* map,
                            const Q8* hidden, const float* weights, float* y) {
    __shared__ float partial[K][4];
    const int t = threadIdx.x, lane = t%32, l = t%8;
    const int token = blockIdx.y;
    const int i = t/8%4, row = 4*blockIdx.x+i;
    int local = -1, count = K;
    unsigned active = (1u << K) - 1;
    if constexpr (Warps < K) {
        // Peer owners see only part of the top-16. Each warp ballots
        // the same map. Overflow picks reuse a warp and retain their
        // original position for the final FP32 accumulation.
        if (lane < K) local = slot(w,ids,map,token*K+lane);
        active = __ballot_sync(~0u,local >= 0);
        count = __popc(active);
    }
    for (int at = t/32; at < count; at += Warps) {
        const int j = Warps == K ? at : int(__fns(active,0,at+1));
        const int p = token*K+j;
        const int e = Warps == K ? slot(w,ids,map,p) : __shfl_sync(~0u,local,j);
        if (e < 0) {
            if (!l) partial[j][i] = 0;
            if constexpr (Warps == K) break;
            continue;
        }
        float g = 0;
        const Ptr a = Ptr(w.down)+w.down_stride*e+row*(6*block_bytes(T));
        #pragma unroll 1
        for (int k = l; k < B; k += 8) {
            Codes g0 = read16<T>(a,32*k), g1 = read16<T>(a,32*k+16);
            const Q8& q = hidden[p*B+k];
            float gd = __fadd_rn(dot16(g0,q,0),dot16(g1,q,1));
            g = __fmaf_rn(__half2float(q.d),gd,__fmaf_rn(g0.bias,__half2float(q.sum),g));
        }
        #pragma unroll
        for (int d = 4; d; d /= 2) g += __shfl_xor_sync(~0u,g,d);
        if (!l) partial[j][i] = g;
        if constexpr (Warps == K) break;
    }
    __syncthreads();
    if (t < 4) {
        const float* a = weights+token*K;
        float sum = __fmul_rn((active & 1u) ? partial[0][t] : 0.f,a[0]);
        #pragma unroll
        for (int k = 1; k < K; ++k)
            sum = __fmaf_rn((active & (1u << k)) ? partial[k][t] : 0.f,a[k],sum);
        y[token*D+4*blockIdx.x+t] = sum;
    }
}

template<typename F>
void format(int type, F launch) {
    switch (type) {
#define HY41_CASE(t) case t: launch(std::integral_constant<int,t>{}); break
        HY41_CASE(11); HY41_CASE(12); HY41_CASE(13); HY41_CASE(14);
        HY41_CASE(16); HY41_CASE(18); HY41_CASE(22); HY41_CASE(23); HY41_CASE(40);
#undef HY41_CASE
        default: throw std::invalid_argument("unsupported Hy4.1 expert format");
    }
}

void window(ExpertGroup planes, int gu, int dn, const float* x, const int* ids,
            const int* map, float* parts, const float* weights, float* y, int m,
            float clamp, Q8* hidden, cudaStream_t st, int ep_ranks = 1) {
    const dim3 grid(D/32, m*K);
    format(gu, [&](auto type) {
        window_gate<decltype(type)::value><<<grid,256,0,st>>>(planes,ids,map,x,hidden,clamp);
    });
    format(dn, [&](auto type) {
        constexpr int T = decltype(type)::value;
        if (weights && ep_ranks == 4)
            window_fold<T,4><<<dim3(D/4,m),128,0,st>>>(planes,ids,map,hidden,weights,y);
        else if (weights && ep_ranks == 2)
            window_fold<T,8><<<dim3(D/4,m),256,0,st>>>(planes,ids,map,hidden,weights,y);
        else if (weights)
            window_fold<T><<<dim3(D/4,m),K*32,0,st>>>(planes,ids,map,hidden,weights,y);
        else
            small<T,false><<<grid,256,0,st>>>(planes,ids,map,nullptr,nullptr,nullptr,
                                               hidden,nullptr,parts,clamp);
    });
}

#include "../sm86_moe_imma.cuh"
#include "../sm86_moe_reuse.cuh"

bool reuse_window() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_HY41_MOE_REUSE");
        return v && std::strcmp(v,"1")==0;
    }();
    return on;
}

enum class Mma { Normal, Int8, Half };
Mma mma_mode() {
    static const Mma mode = [] {
        const char* v = std::getenv("STRATA_HY41_MOE_TC");
        if (v && std::strcmp(v,"int8")==0) return Mma::Int8;
        if (v && std::strcmp(v,"half")==0) return Mma::Half;
        return Mma::Normal;
    }();
    return mode;
}

// 64 feature rows (32 gate and 32 up, or 64 down) x 64 token columns.
// Each warp owns two 16x16 fragments. Double buffer the activation plane.
// No half weight ever leaves the CTA. WMMA lowers to ldmatrix and
// mma.sync.m16n8k16 on sm_86. Keep FP32 accumulators through all 24 steps.
constexpr int LD=72;
struct Stage { alignas(32) half x[2][64*LD], w[64*LD]; };
union Shared { Stage s; float result[64*64]; };

template<bool GU, bool Compact>
__device__ inline void prefetch(half* dst, const half* x, const int* pairs, int n, int k) {
    int t=threadIdx.x;
    #pragma unroll
    for (int b=0;b<2;b++) {
        int col=t/8+b*32, off=(t%8)*8;
        int p=col<n ? (Compact && !GU ? col : pairs[col]) : 0;
        const half* src=x+(GU?p/K:p)*D+k+off;
        half* target=dst+col*LD+off;
#if __CUDA_ARCH__ >= 800
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::
                     "r"(unsigned(__cvta_generic_to_shared(target))),"l"(src) : "memory");
#else
        *reinterpret_cast<int4*>(target)=*reinterpret_cast<const int4*>(src);
#endif
    }
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;" ::: "memory");
#endif
}

template<int T,bool GU,bool Compact,bool Half=false>
__global__ void grouped(ExpertGroup w, const Tile* tiles, const int* size, const int* pairs,
                        const half* x, half* hidden, float* parts, float clamp) {
    using namespace nvcuda::wmma;
    if constexpr (!Compact) if (blockIdx.y>=*size) return;
    Tile tile=tiles[blockIdx.y];
    pairs+=tile.start;
    if constexpr (Compact && !GU) x += tile.start*D;
    int t=threadIdx.x, row=t/4, lane=t%4, warp=t/32;
    int base=blockIdx.x*(GU?32:64);
    Ptr a=GU ? (row<32 ? Ptr(w.gate)+w.gate_stride*tile.slot : Ptr(w.up)+w.up_stride*tile.slot)
             : Ptr(w.down)+w.down_stride*tile.slot;
    a+=(base+(GU?row%32:row))*6*block_bytes(T);
    __shared__ Shared sm;
    fragment<accumulator,16,16,16,float> acc[2];
    fill_fragment(acc[0],0.f);
    fill_fragment(acc[1],0.f);
    // Reset the half accumulator every 64 channels and widen the
    // fragments before accumulating the next independent dot product.
    fragment<accumulator,16,16,16,half> local[2];
    prefetch<GU,Compact>(sm.s.x[0],x,pairs,tile.count,0);
    #pragma unroll 1
    for (int k=0;k<D;k+=64) {
        int stage=(k/64)%2;
        Codes c=read16<T>(a,k+16*lane);
        #pragma unroll
        for (int i=0;i<4;i++) {
            half2* dst=reinterpret_cast<half2*>(sm.s.w+row*LD+lane*16+4*i);
            #pragma unroll
            for (int j=0;j<2;j++) {
                int lo=static_cast<signed char>(c.q[i]>>(16*j));
                int hi=static_cast<signed char>(c.q[i]>>(16*j+8));
                dst[j]=__floats2half2_rn(c.d*lo+c.bias,c.d*hi+c.bias);
            }
        }
#if __CUDA_ARCH__ >= 800
        asm volatile("cp.async.wait_group 0;" ::: "memory");
#endif
        __syncthreads();
        if (k+64<D) prefetch<GU,Compact>(sm.s.x[1-stage],x,pairs,tile.count,k+64);
        #pragma unroll
        for (int i=0;i<64;i+=16) {
            fragment<matrix_b,16,16,16,half,col_major> fb;
            load_matrix_sync(fb,sm.s.x[stage]+(warp%4)*16*LD+i,LD);
            #pragma unroll
            for (int r=0;r<2;r++) {
                fragment<matrix_a,16,16,16,half,row_major> fa;
                load_matrix_sync(fa,sm.s.w+((warp/4)*16+r*32)*LD+i,LD);
                if constexpr (Half) {
                    if (!i) fill_fragment(local[r],__float2half(0.f));
                    mma_sync(local[r],fa,fb,local[r]);
                    if (i==48) {
                        static_assert(local[0].num_elements == acc[0].num_elements);
                        #pragma unroll
                        for (int j=0;j<acc[r].num_elements;j++)
                            acc[r].x[j] += __half2float(local[r].x[j]);
                    }
                } else mma_sync(acc[r],fa,fb,acc[r]);
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int r=0;r<2;r++)
        store_matrix_sync(sm.result+(warp%4)*16*64+(warp/4)*16+r*32,acc[r],64,mem_col_major);
    __syncthreads();
    for (int i=t;i<tile.count*(GU?32:64);i+=256) {
        int col=i/(GU?32:64), f=i%(GU?32:64);
        int out=(Compact && GU ? tile.start+col : pairs[col])*D+base+f;
        float v=sm.result[col*64+f];
        if constexpr (GU) hidden[out]=__float2half(activate(v,sm.result[col*64+32+f],clamp));
        else parts[out]=v;
    }
}

__global__ void to_half(const float* x, half* h) {
    int i=blockIdx.x*256+threadIdx.x;
    h[i]=__float2half(x[i]);
}
__global__ void reduce(const float* parts,const float* weights,float* y) {
    int i=blockIdx.x*256+threadIdx.x, t=i/D;
    float sum=0;
    #pragma unroll
    for (int j=0;j<K;j++) sum=fmaf(weights[t*K+j],parts[(t*K+j)*D+i%D],sum);
    y[i]=sum;
}

#include "teacher_moe.inc"

int mma_cutover() {
    static const int cut = [] {
        const char* v = std::getenv("STRATA_HY41_MOE_MMA_MIN");
        return v ? std::clamp(std::atoi(v),16,FirstMma) : FirstMma;
    }();
    return cut;
}

struct Layout {
    int* pairs;
    int* size;
    Tile* tiles;
    int capacity;
    void *x,*h;
    size_t bytes;

    Layout(int m,void* base,bool fp32=false) {
        int n=m*K;
        capacity=m<=16 ? std::min(n,E) : E+n/((fp32 || m<mma_cutover()) ? 16 : 64);
        // Integers keep the same sizing code valid with a null base.
        uintptr_t p=reinterpret_cast<uintptr_t>(base);
        pairs=reinterpret_cast<int*>(p);
        size=reinterpret_cast<int*>(p+n*4);
        tiles=reinterpret_cast<Tile*>(p+n*4+4);
        size_t off=(n*4+4+capacity*sizeof(Tile)+15)&~size_t(15);
        size_t step=fp32 ? D*sizeof(float) : m<mma_cutover() ? B*sizeof(Q8) : D*sizeof(half);
        x=reinterpret_cast<void*>(p+off);
        h=reinterpret_cast<void*>(p+off+m*step);
        bytes=off+(m+n)*step;
    }
};

template<bool GU, bool Compact=false>
void project(int type, ExpertGroup planes, int m, const int* ids, const int* map, Layout l,
             float* parts, float clamp, cudaStream_t st) {
    void* x=GU ? l.x : l.h;
    auto launch=[&](auto format) {
        constexpr int T=decltype(format)::value;
        if (!Compact && m<mma_cutover())
            small<T,GU><<<dim3(D/32,l.capacity),256,0,st>>>(planes,ids,map,m==1?nullptr:l.tiles,l.size,
                m==1?nullptr:l.pairs,static_cast<Q8*>(x),static_cast<Q8*>(l.h),parts,clamp);
        else if (mma_mode() == Mma::Int8)
            imma::project8<T,GU><<<dim3(D/(GU?32:64),l.capacity),256,0,st>>>(planes,l.tiles,
                Compact ? nullptr : l.size,l.pairs,static_cast<const imma::Byte*>(x),
                static_cast<imma::Byte*>(l.h),parts,clamp,Compact);
        else if (mma_mode() == Mma::Half)
            grouped<T,GU,Compact,true><<<dim3(D/(GU?32:64),l.capacity),256,0,st>>>(planes,l.tiles,l.size,l.pairs,
                static_cast<half*>(x),static_cast<half*>(l.h),parts,clamp);
        else
            grouped<T,GU,Compact><<<dim3(D/(GU?32:64),l.capacity),256,0,st>>>(planes,l.tiles,l.size,l.pairs,
                static_cast<half*>(x),static_cast<half*>(l.h),parts,clamp);
    };
    format(type,launch);
}
} // namespace

static int window_mode() {
    static const int on = [] {
        const char* v = std::getenv("STRATA_HY41_FUSED_MOE");
        return v ? std::atoi(v) : 0;
    }();
    return on;
}

int mma_min_tokens() { return mma_cutover(); }
bool fused_window() { return window_mode() != 0; }

void publish_window(PeerTargets targets, int ranks, const int* placement, const float* x,
                    const int* ids, const float* weights, int m, void* stream) {
    if (m<1 || m>8 || !placement || (ranks!=2 && ranks!=4))
        throw std::invalid_argument("invalid EP publish geometry");
    auto st = static_cast<cudaStream_t>(stream);
    if (ranks==4) post_rows<4><<<m*D/256,256,0,st>>>(targets,placement,x,ids,weights,m);
    else post_rows<2><<<m*D/256,256,0,st>>>(targets,placement,x,ids,weights,m);
}

void peer_window(ExpertGroup planes, int gu, int dn, PeerWindow local, float* y,
                 int m, float clamp, void* workspace, void* stream, int ranks) {
    if (m<1 || m>8 || (ranks!=2 && ranks!=4))
        throw std::invalid_argument("invalid EP peer geometry");
    planes.index = local.slots;
    auto* hidden = static_cast<Q8*>(workspace);
    auto st = static_cast<cudaStream_t>(stream);
    const int width = K/ranks;
    format(gu,[&](auto type) {
        peer_gate<decltype(type)::value><<<dim3(D/32,m*width),256,0,st>>>(
            planes,static_cast<const Q8*>(local.input),hidden,clamp,m,width);
    });
    format(dn,[&](auto type) {
        constexpr int T = decltype(type)::value;
        if (ranks==4)
            window_fold<T,4><<<dim3(D/4,m),128,0,st>>>(planes,nullptr,nullptr,hidden,local.weights,y);
        else
            window_fold<T,8><<<dim3(D/4,m),256,0,st>>>(planes,nullptr,nullptr,hidden,local.weights,y);
    });
}

void weighted(ExpertGroup planes, int gu, int dn, const float* x, const int* ids,
              const int* map, const float* weights, float* y, int m,
              float clamp, void* workspace, void* stream, int ep_ranks) {
    if (m < 1 || m > 8 || !x || !ids || !weights || !y || !workspace ||
        !planes.gate || !planes.up || !planes.down || !bytes(gu) || !bytes(dn) ||
        planes.gate_stride < bytes(gu) || planes.up_stride < bytes(gu) || planes.down_stride < bytes(dn))
        throw std::invalid_argument("invalid Hy4.1 weighted window");
    if (m>1 && reuse_window() && reuse::supported(gu,dn)) {
        reuse::launch(planes,gu,x,ids,map,nullptr,weights,y,m,clamp,workspace,static_cast<cudaStream_t>(stream));
        return;
    }
    window(planes,gu,dn,x,ids,map,nullptr,weights,y,m,clamp,
           static_cast<Q8*>(workspace),static_cast<cudaStream_t>(stream),ep_ranks);
}

size_t scratch(int m,bool fp32) {
    const size_t bytes=Layout(m,nullptr,fp32).bytes;
    // A larger prompt allocation can be reused for any smaller verify width.
    return m>1 && !fp32 && reuse_window() ? std::max(bytes,sizeof(reuse::Plan)) : bytes;
}

void dense_int8(int type, const void* weight, const float* x, int inputs, int outputs,
                int rows, float* y, void* packed, void* stream) {
    if (!weight || !x || !y || !packed || inputs<=0 || inputs%256 || outputs<=0 || outputs%64 ||
        rows<=0 || rows>65536 || inputs>65536 || (type!=8 && !bytes(type)))
        throw std::invalid_argument("invalid sm86 dense projection");
    auto st=static_cast<cudaStream_t>(stream);
    auto* q=static_cast<imma::Byte*>(packed);
    imma::encode_input<<<rows*(inputs/256),256,0,st>>>(x,q,inputs);
    ExpertGroup w{};
    w.down=weight;
    const auto launch=[&](auto tag) {
        imma::project8<decltype(tag)::value,false><<<dim3(outputs/64,(rows+63)/64),256,0,st>>>(
            w,nullptr,nullptr,nullptr,q,nullptr,y,0.f,false,inputs,rows,outputs);
    };
    if (type==8) launch(std::integral_constant<int,8>{});
    else format(type,launch);
}

void pack_prompt(const float* x,void* half_input,int m,void* stream) {
    if (mma_mode() == Mma::Int8) {
        imma::encode_input<<<m*D/256,256,0,static_cast<cudaStream_t>(stream)>>>(x,
            static_cast<imma::Byte*>(half_input),D);
        return;
    }
    to_half<<<m*D/256,256,0,static_cast<cudaStream_t>(stream)>>>(x,static_cast<half*>(half_input));
}

void run_packed(ExpertGroup planes, int gu, int dn, void* input, const int* ids, const int* slot_of,
                float* parts, int m, float clamp, void* workspace, void* stream) {
    if (!input || !ids || !parts || !workspace || m < mma_cutover() || m > 65536 ||
        !planes.gate || !planes.up || !planes.down || !bytes(gu) || !bytes(dn) ||
        planes.gate_stride < bytes(gu) || planes.up_stride < bytes(gu) || planes.down_stride < bytes(dn))
        throw std::invalid_argument("invalid packed peer prompt");
    Layout l(m,workspace);
    l.x = input;
    auto st = static_cast<cudaStream_t>(stream);
    route<<<1,E,0,st>>>(ids,slot_of,planes.index,m*K,64,l.pairs,l.tiles,l.size);
    project<true>(gu,planes,m,ids,slot_of,l,parts,clamp,st);
    project<false>(dn,planes,m,ids,slot_of,l,parts,clamp,st);
}

void run_sorted(ExpertGroup planes, int gu, int dn, void* half_input, int* pairs,
                Tile* tiles, int count, void* hidden, float* parts, float clamp, void* stream) {
    if (count < 1 || count > 65535 || !pairs || !tiles || !half_input || !hidden || !parts ||
        !planes.gate || !planes.up || !planes.down || planes.gate_stride < bytes(gu) ||
        planes.up_stride < bytes(gu) || planes.down_stride < bytes(dn))
        throw std::invalid_argument("invalid Hy4.1 sorted prompt batch");
    Layout l(FirstMma,nullptr);
    l.x=half_input; l.h=hidden; l.pairs=pairs; l.tiles=tiles; l.capacity=count;
    const auto st=static_cast<cudaStream_t>(stream);
    project<true,true>(gu,planes,FirstMma,nullptr,nullptr,l,parts,clamp,st);
    project<false,true>(dn,planes,FirstMma,nullptr,nullptr,l,parts,clamp,st);
}

void run(ExpertGroup planes,int gu,int dn,const float* x,const int* ids,const int* slot_of,
         float* parts,int m,float clamp,void* workspace,void* stream,bool fp32) {
    if (m<1 || m>65536 || (!ids && m!=1) || !bytes(gu) || !bytes(dn) || !workspace ||
        !planes.gate || !planes.up || !planes.down || planes.gate_stride<bytes(gu) ||
        planes.up_stride<bytes(gu) || planes.down_stride<bytes(dn))
        throw std::invalid_argument("invalid Hy4.1 expert parameters");
    auto st=static_cast<cudaStream_t>(stream);
    if (m <= 8 && !fp32 && fused_window()) {
        if (m>1 && reuse_window() && reuse::supported(gu,dn)) {
            reuse::launch(planes,gu,x,ids,slot_of,parts,nullptr,nullptr,m,clamp,workspace,st);
        } else if (window_mode() == 2 && gu == dn && (gu == 16 || gu == 18)) {
            if (gu == 16) window_hit<16><<<m*K,1024,0,st>>>(planes,ids,slot_of,x,parts,clamp);
            else window_hit<18><<<m*K,1024,0,st>>>(planes,ids,slot_of,x,parts,clamp);
        } else {
            window(planes,gu,dn,x,ids,slot_of,parts,nullptr,nullptr,m,clamp,static_cast<Q8*>(workspace),st);
        }
        return;
    }
    Layout l(m,workspace,fp32);
    if (fp32) {
        if (!ids || gu != dn || (gu != 16 && gu != 18))
            throw std::invalid_argument("FP32 teacher needs batched Maya-S IQ2_XXS or IQ3_XXS experts");
        route<<<1,E,0,st>>>(ids,slot_of,planes.index,m*K,16,l.pairs,l.tiles,l.size);
        const auto project_both = [&](auto format) {
            constexpr int T = decltype(format)::value;
            auto* hidden = static_cast<float*>(l.h);
            teacher_tile<T,true><<<dim3(D/32,l.capacity),128,0,st>>>(
                planes,l.tiles,l.size,l.pairs,x,hidden,parts,clamp);
            teacher_tile<T,false><<<dim3(D/64,l.capacity),128,0,st>>>(
                planes,l.tiles,l.size,l.pairs,hidden,nullptr,parts,clamp);
        };
        if (gu == 16) project_both(std::integral_constant<int,16>{});
        else project_both(std::integral_constant<int,18>{});
        return;
    }
    if (m>1) route<<<1,E,0,st>>>(ids,slot_of,planes.index,m*K,m<mma_cutover()?16:64,l.pairs,l.tiles,l.size);
    if (m<mma_cutover()) quant<<<m*D/256,256,0,st>>>(x,static_cast<Q8*>(l.x));
    else pack_prompt(x,l.x,m,stream);
    project<true>(gu,planes,m,ids,slot_of,l,parts,clamp,st);
    project<false>(dn,planes,m,ids,slot_of,l,parts,clamp,st);
}
void combine(const float* parts,const float* weights,float* y,int m,void* stream) {
    reduce<<<m*D/256,256,0,static_cast<cudaStream_t>(stream)>>>(parts,weights,y);
}
}  // namespace strata::hy4_flash::sm86
