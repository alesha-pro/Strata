#pragma once
#include "nc_kernels.cuh"
#include <type_traits>
// Two-hop exchange adapted from strata86 butterfly. Four ranks must
// enqueue the same sequence on independent, concurrently runnable streams.
namespace strata::nemochonk::sm86 {
namespace butterfly {
using BF = __nv_bfloat16;
using Epoch = unsigned long long;
struct alignas(128) Flag {
    Epoch value;
};
struct Bells {
    Flag ready[2][2];
};
struct Reader {
    const float *logits;
    const BF *norm;
    BF *out;
    float eps;
    int8_t* pack=nullptr;
};
struct Wide {
    float *streams;                 // [T,3,3072], in place
    const BF *extra;                // optional replicated addend [T,3072]
    const float *write, *retention; // device logits, three per writer
    float max_forget;
    Reader main, shortcut; // shortcut.logits == nullptr disables second reader
};
template <class Wire> struct Exchange {
    Wire *box[4];           // local and peer buffers, each [2][2][stride]
    Bells *bells[4];        // zeroed per rank, single sender per cell
    Epoch *counter;         // zeroed rank-local 64-bit counter, never reset midflight
    const float *x;         // rank-local [T,D]
    float *sum;             // [T,768] only if D=3840
    int rank, T, D, stride; // D=3072 or 3840, stride in wire elements
    Wide w;
    unsigned* fault=nullptr;
};
__device__ __forceinline__ void publish(Epoch *p, Epoch x) {
    asm volatile("st.release.sys.global.u64 [%0],%1;" ::"l"(p), "l"(x) : "memory");
}
__device__ __forceinline__ Epoch observe(const Epoch *p) {
    Epoch x;
    asm volatile("ld.acquire.sys.global.u64 %0,[%1];" : "=l"(x) : "l"(p) : "memory");
    return x;
}
template <class W> __device__ __forceinline__ W wire(float x) {
    if constexpr (std::is_same_v<W, BF>)
        return __float2bfloat16_rn(x);
    else
        return x;
}
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int r = 16; r; r /= 2)
        v += __shfl_xor_sync(~0u, v, r);
    return v;
}
__device__ __forceinline__ float sig(float x) { return 1.f / (1.f + expf(-x)); }
template <class W, bool Left>
__device__ __forceinline__ float reduced(const Exchange<W> &e, const W *first, const W *second, int i) {
    float self = float(wire<W>(e.x[i])), other = float(first[i]);
    float p = (e.rank & 1) ? other : self, q = (e.rank & 1) ? self : other, z = float(second[i]);
    if constexpr (Left) {
        float y = float(second[i + e.T * e.D]);
        return (e.rank & 2) ? __fadd_rn(__fadd_rn(__fadd_rn(z, y), p), q)
                            : __fadd_rn(__fadd_rn(__fadd_rn(p, q), z), y);
    } else {
        float local = float(wire<W>(__fadd_rn(p, q)));
        return e.rank & 2 ? __fadd_rn(z, local) : __fadd_rn(local, z);
    }
}
struct Scratch {
    float part[2][8];
    alignas(8) BF mix[2][3072];
};
template <class W, bool Left, bool Local=false>
__device__ __forceinline__ void finish(const Exchange<W> &e, const W *first, const W *second, Scratch &sm,
                                       const BF* routed=nullptr) {
    int t = threadIdx.x;
    float wr[3], ret[3], rd[2][3];
    bool two = e.w.shortcut.logits != nullptr;
#pragma unroll
    for (int i = 0; i < 3; i++) {
        wr[i] = 2.f * sig(e.w.write[i]);
        ret[i] = 1.f - e.w.max_forget + e.w.max_forget * sig(e.w.retention[i]);
        rd[0][i] = sig(e.w.main.logits[i]);
        rd[1][i] = two ? sig(e.w.shortcut.logits[i]) : 0.f;
    }
    for (int row = Local ? blockIdx.x : 0; row < e.T; row+=Local?gridDim.x:1) {
        float ss[2] = {};
// Match the float4 read kernel: three groups in increasing order,
// with w,z,y,x in each nested sum of squares.
#pragma unroll 1
        for (int i = t; i < 768; i += 256) {
            float *p = e.w.streams + row * 3 * 3072 + i * 4;
            float4 a[3];
#pragma unroll
            for (int h = 0; h < 3; h++)
                a[h] = *reinterpret_cast<float4 *>(p + h * 3072);
#pragma unroll
            for (int u = 3; u >= 0; u--) {
                int d = i * 4 + u;
                float update;
                if constexpr(Local)update=float(routed[row*3072+d]);
                else update=float(BF(reduced<W, Left>(e, first, second, row * 3072 + d)));
                if (e.w.extra) update += float(e.w.extra[row * 3072 + d]);
                float b[3];
#pragma unroll
                for (int h = 0; h < 3; h++) {
                    float &f = reinterpret_cast<float *>(&a[h])[u];
                    b[h] = f = fmaf(f, ret[h], wr[h] * update);
                }
#pragma unroll
                for (int j = 0; j < 2; j++) {
                    if (j && !two) break;
                    BF v = BF(fmaf(b[0], rd[j][0], fmaf(b[1], rd[j][1], b[2] * rd[j][2])));
                    sm.mix[j][d] = v;
                    ss[j] = fmaf(float(v), float(v), ss[j]);
                }
            }
#pragma unroll
            for (int h = 0; h < 3; h++)
                *reinterpret_cast<float4 *>(p + h * 3072) = a[h];
        }
        if (!Local && e.D == 3840)
            for (int j = t; j < 768; j += 256)
                e.sum[row * 768 + j] = reduced<W, Left>(e, first, second, e.T * 3072 + row * 768 + j);
#pragma unroll
        for (int j = 0; j < 2; j++) {
            if (j && !two) break;
            float z = warp_sum(ss[j]);
            if (!(t % 32)) sm.part[j][t / 32] = z;
        }
        __syncthreads();
        if (t < 32) {
#pragma unroll
            for (int j = 0; j < 2; j++) {
                if (j && !two) break;
                float z = warp_sum(t < 8 ? sm.part[j][t] : 0.f);
                if (!t) sm.part[j][0] = rsqrtf(z / 3072.f + (j ? e.w.shortcut.eps : e.w.main.eps));
            }
        }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < 2; j++) {
            if (j && !two) break;
            Reader reader = j ? e.w.shortcut : e.w.main;
            for (int i = t; i < 768; i += 256) {
                uint2 a=reinterpret_cast<const uint2*>(sm.mix[j])[i];
                uint2 b=reinterpret_cast<const uint2*>(reader.norm)[i];
                uint2 y;
#pragma unroll
                for(int u=0;u<4;u++)
                    reinterpret_cast<BF*>(&y)[u]=BF(float(reinterpret_cast<BF*>(&a)[u])*
                        sm.part[j][0]*float(reinterpret_cast<BF*>(&b)[u]));
                int p=row*768+i;
                reinterpret_cast<uint2*>(reader.out)[p]=y;
                if(reader.pack){
                    float2 x0=__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&y.x));
                    float2 x1=__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&y.y));
                    pack32::four(reader.pack,p,e.T*3072,x0,x1);
                }
            }
        }
        __syncthreads();
    }
}
// Replicated shared and routed outputs are already local BF16. One CTA
// per token owns the update, the next one or two reads, and their Q8 packs.
static __global__ void local_wide(Wide wide, const BF* routed) {
    __shared__ Scratch sm;
    Exchange<float> x{};
    x.w=wide;
    x.T=gridDim.x;
    finish<float,false,true>(x,nullptr,nullptr,sm,routed);
}
template <class W, bool Left> static __global__ void exchange(Exchange<W> e) {
    __shared__ Scratch sm;
    __shared__ Epoch gen;
    __shared__ unsigned failed;
    if(!threadIdx.x)failed=e.fault?*e.fault:0;
    int t = threadIdx.x, r = e.rank, L = e.T * e.D;
    if (!t) gen = ++*e.counter;
    __syncthreads();
    if(failed)return;
    Epoch a = gen;
    int slot = int(a & 1);
    W *first = e.box[r] + slot * e.stride;
    W *second = first + 2 * e.stride;
#pragma unroll
    for (int h = 0; h < 2; h++) {
        int peer = r ^ (1 << h);
        W *dst = e.box[peer] + (2 * h + slot) * e.stride;
        if constexpr(std::is_same_v<W,float> && !Left) {
            for (int i = t; i < L/4; i += 256) {
                float4 v=reinterpret_cast<const float4*>(e.x)[i];
                if(h){
                    float4 a=reinterpret_cast<const float4*>(first)[i];
#pragma unroll
                    for(int j=0;j<4;j++){
                        auto& x=reinterpret_cast<float*>(&v)[j];
                        float y=reinterpret_cast<float*>(&a)[j];
                        x=(r&1)?__fadd_rn(y,x):__fadd_rn(x,y);
                    }
                }
                reinterpret_cast<float4*>(dst)[i]=v;
            }
        }else for (int i = t; i < L; i += 256) {
            W self = wire<W>(e.x[i]);
            if (h == 0)
                dst[i] = self;
            else {
                W x0 = (r & 1) ? first[i] : self, x1 = (r & 1) ? self : first[i];
                if constexpr (Left) {
                    dst[i] = x0;
                    dst[i + L] = x1;
                } else
                    dst[i] = wire<W>(__fadd_rn(float(x0), float(x1)));
            }
        }
        __threadfence_system(); // each writer, not just lane 0
        __syncthreads();
        if (!t) {
            publish(&e.bells[peer]->ready[h][slot].value, a);
            auto start=clock64();
            while (observe(&e.bells[r]->ready[h][slot].value) != a) {
                if(clock64()-start>4000000000ULL){
                    failed=1;
                    if(e.fault)atomicExch(e.fault,1u);
                    break;
                }
                __nanosleep(64);
            }
        }
        __syncthreads(); // carry thread 0's acquire to all consumers
        if(failed)return;
    }
    finish<W, Left>(e, first, second, sm);
}
} // namespace butterfly
// Before graph capture, check the launch contract identically on all ranks.
// Left=true: strict rank order, stride >= 2*T*D. Tree: stride >= T*D.
template <class W, bool Left = false>
inline void nc_butterfly_wide_sm86(butterfly::Exchange<W> e, cudaStream_t stream) {
    static_assert(std::is_same_v<W, float> || std::is_same_v<W, __nv_bfloat16>);
    butterfly::exchange<W, Left><<<1, 256, 0, stream>>>(e);
}
} // namespace strata::nemochonk::sm86
