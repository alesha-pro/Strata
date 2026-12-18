#pragma once
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <type_traits>

// Layout matches Wave 2 q8all. One contiguous signed byte array followed
// by FP32 group scales for activations. Weights and half scales are separate.
namespace strata::nemochonk::sm86 {
namespace dense {
using B = __nv_bfloat16;
struct Block {
    uint4 a, b;
};
static_assert(sizeof(Block) == 32);
struct A8 {
    const Block *q;
    const float *d;
};
inline A8 view(const int8_t *act, int elements) {
    return {reinterpret_cast<const Block *>(act), reinterpret_cast<const float *>(act + elements)};
}
template <bool CS> __device__ __forceinline__ uint4 load(const uint4 *p) {
    if constexpr (!CS) return *p;
    uint4 a;
    asm("ld.global.cs.v4.u32 {%0,%1,%2,%3},[%4];" : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w) : "l"(p));
    return a;
}
struct W8 {
    const int8_t *q;
    const __half *d;
    template <bool CS> __device__ __forceinline__ Block get(int i) const {
        const auto p = reinterpret_cast<const uint4 *>(q) + 2 * i;
        return {load<CS>(p), load<CS>(p + 1)};
    }
};
__device__ __forceinline__ int dot4(uint4 a, uint4 b, int s) {
    s = __dp4a(int(a.x), int(b.x), s);
    s = __dp4a(int(a.y), int(b.y), s);
    s = __dp4a(int(a.z), int(b.z), s);
    return __dp4a(int(a.w), int(b.w), s);
}
template <class O> __device__ __forceinline__ void save(O *out, float v, float relu) {
    if constexpr (std::is_same_v<O, B>) {
        if (relu > 0) {
            float a = float(B(v));
            float c = a > 0 ? float(B(relu * tanhf(a * (1.f / relu)))) : 0;
            v = c > 0 ? c * c : 0;
        }
    }
    *out = O(v);
}
__device__ __forceinline__ int byte(float x, float d) {
    return d > 0 ? max(-127, min(127, __float2int_rn(x / d))) : 0;
}
// Four adjacent BF16 elements per lane. Every active group is complete.
__device__ __forceinline__ void pack4(const B *x, unsigned *q, float *sc, int i) {
    uint2 a = reinterpret_cast<const uint2 *>(x)[i];
    float v[4] = {__uint_as_float(a.x << 16), __uint_as_float(a.x & 0xffff0000), __uint_as_float(a.y << 16),
                  __uint_as_float(a.y & 0xffff0000)};
    float f = 0;
#pragma unroll
    for (int h = 0; h < 4; h++)
        f = fmaxf(f, fabsf(v[h]));
    unsigned mask = 0xffu << (threadIdx.x & 24);
#pragma unroll
    for (int h = 4; h; h >>= 1)
        f = fmaxf(f, __shfl_xor_sync(mask, f, h, 8));
    float d = f * (1.f / 127.f);
    if ((i & 7) == 0) sc[i / 8] = d;
    unsigned b = 0;
#pragma unroll
    for (int j = 0; j < 4; j++)
        b |= (unsigned(byte(v[j], d)) & 255u) << (8 * j);
    q[i] = b;
}
template <bool Vec> static __global__ void pack(const B *x, int8_t *out, float *sc, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if constexpr (Vec) {
        if (i < n / 4) pack4(x, reinterpret_cast<unsigned *>(out), sc, i);
    } else if (i < n) {
        float v = float(x[i]), f = fabsf(v);
#pragma unroll
        for (int h = 16; h; h >>= 1)
            f = fmaxf(f, __shfl_xor_sync(~0u, f, h));
        float d = f * (1.f / 127.f);
        if (!(i & 31)) sc[i / 32] = d;
        out[i] = byte(v, d);
    }
}
// For G <= 32, store the virtual warp lanes in registers. Collapse
// the high xor stages first, before shuffling within the real subwarp.
// For larger G maintain one running FMA chain per original warp lane.
template <int T, int L, int G, bool CS, class Weight, class O>
__device__ __forceinline__ void compute(A8 x, Weight w, O *out, int N, int groups, float relu) {
    static_assert(L == 4 || L == 8 || L == 16 || L == 32);
    static_assert((G > 0 && G <= 32) || L == 32);
    constexpr int C = G > 0 && G <= 32 ? (G + L - 1) / L : 1;
    int row = blockIdx.x * (blockDim.x / L) + threadIdx.x / L, l = threadIdx.x % L;
    if (row >= N) return;
    int g = G ? G : groups;
    float acc[C][T] = {};
#pragma unroll
    for (int c = 0; c < C; c++) {
        for (int b = l + c * L; b < g; b += 32) {
            int p = row * g + b;
            Block v = w.template get<CS>(p);
            float d = __half2float(w.d[p]);
#pragma unroll
            for (int m = 0; m < T; m++) {
                int at = m * g + b;
                Block h = x.q[at];
                int s = dot4(v.b, h.b, dot4(v.a, h.a, 0));
                acc[c][m] = fmaf(float(s), d * x.d[at], acc[c][m]);
            }
        }
    }
    unsigned mask = (~0u >> (32 - L)) << (threadIdx.x & (32 - L));
#pragma unroll
    for (int m = 0; m < T; m++) {
#pragma unroll
        for (int jump = 16 / L; jump; jump >>= 1) {
#pragma unroll
            for (int i = 0; i < jump && i + jump < C; i++)
                acc[i][m] += acc[i + jump][m];
        }
        float v = acc[0][m];
#pragma unroll
        for (int r = L / 2; r; r /= 2)
            v += __shfl_xor_sync(mask, v, r, L);
        if (!l) save(out + m * N + row, v, relu);
    }
}
template <int T, int L, int G, bool CS, class Weight, class O>
static __global__ void gemv(A8 x, Weight w, O *out, int N, int groups, float relu) {
    compute<T, L, G, CS>(x, w, out, N, groups, relu);
}
template <int T, int L, int G, bool CS, class O>
static __global__ void fused(const B *x, W8 w, O *out, int N, float relu) {
    __shared__ Block q[T * G];
    __shared__ float d[T * G];
    for (int i = threadIdx.x; i < T * G * 8; i += blockDim.x)
        pack4(x, reinterpret_cast<unsigned *>(q), d, i);
    __syncthreads();
    compute<T, L, G, CS>(A8{q, d}, w, out, N, G, relu);
}
template <int T, int L, int G, bool CS, int Threads = 128, class Weight, class O>
inline void run(A8 x, Weight w, O *out, int N, int K, float relu, cudaStream_t s) {
    constexpr int rows = Threads / L;
    gemv<T, L, G, CS><<<(N + rows - 1) / rows, Threads, 0, s>>>(x, w, out, N, K / 32, relu);
}
template <int T, int L, int G, bool CS, int Threads = 128, class O>
inline void direct(const B *x, W8 w, O *out, int N, float relu, cudaStream_t s) {
    constexpr int rows = Threads / L;
    fused<T, L, G, CS><<<(N + rows - 1) / rows, Threads, 0, s>>>(x, w, out, N, relu);
}
__device__ __forceinline__ uint4 expand_pair(uint2 v, float d) {
    uint4 y;
#pragma unroll
    for (int j = 0; j < 2; j++) {
        // Reinterpret an offset byte as the low mantissa of a float at 2^23.
        unsigned q = (j ? v.y : v.x) ^ 0x80808080u;
        float a[4];
#pragma unroll
        for (int k = 0; k < 4; k++) {
            float z = __uint_as_float(__byte_perm(q, 0x4b000000, 0x7440 + k)) - 8388736.f;
            a[k] = z * d;
        }
        auto p = reinterpret_cast<__nv_bfloat162 *>(&y) + 2 * j;
        p[0] = __floats2bfloat162_rn(a[0], a[1]);
        p[1] = __floats2bfloat162_rn(a[2], a[3]);
    }
    return y;
}
__device__ __forceinline__ Block expand16(uint4 v, float d) {
    return {expand_pair(make_uint2(v.x, v.y), d), expand_pair(make_uint2(v.z, v.w), d)};
}
static __global__ void expand_half(W8 w, uint4 *out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n / 8) out[i] = expand_pair(reinterpret_cast<const uint2 *>(w.q)[i], __half2float(w.d[i / 4]));
}
template <bool CS> static __global__ void expand8(W8 w, Block *out, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count)
        out[i] = expand16(load<CS>(reinterpret_cast<const uint4 *>(w.q) + i), __half2float(w.d[i / 2]));
}
} // namespace dense
inline void nc_q8_expand_fast_sm86(const int8_t *w, const __half *d, __nv_bfloat16 *out, int count,
                                   cudaStream_t s) {
    if (count <= 4194304) {
        dense::expand_half<<<(count + 2047) / 2048, 256, 0, s>>>({w, d}, reinterpret_cast<uint4 *>(out), count);
        return;
    }
    dense::expand8<false>
        <<<(count + 4095) / 4096, 256, 0, s>>>({w, d}, reinterpret_cast<dense::Block *>(out), count / 16);
}
inline void nc_q8_1_pack_sm86(const __nv_bfloat16 *x, int8_t *act, int T, int K, cudaStream_t s,
                              bool vec = false) {
    int n = T * K;
    auto d = reinterpret_cast<float *>(act + n);
    if (vec)
        dense::pack<true><<<(n + 511) / 512, 128, 0, s>>>(x, act, d, n);
    else
        dense::pack<false><<<(n + 255) / 256, 256, 0, s>>>(x, act, d, n);
}
namespace dense {
struct Pack4 {
    static __device__ __forceinline__ void apply(const B *x, Block *pack, float *ds, int t) {
        for (int i = threadIdx.x; i < 96 * t; i += blockDim.x)
            pack4(x, reinterpret_cast<unsigned *>(pack), ds, i);
    }
};
// Fixed 3072 x 384. Stage all three block loads per four-lane group
// before the CTA quantizes its copy of x. The first two adds implement
// the high xor stages in exactly the same order as the Wave 2 warp.
template <int T, int L, bool CS, bool Fuse, class P = Pack4, class W, class O>
static __global__ void shortk(const B *x, A8 a, W w, O *out, float relu = 0) {
    static_assert(L == 4 || L == 8 || L == 16);
    __shared__ Block pack[T * 12];
    __shared__ float ds[T * 12];
    int lane = threadIdx.x % L, row = (blockDim.x * blockIdx.x + threadIdx.x) / L;
    constexpr int C = (12 + L - 1) / L;
    Block v[C];
    float d[C];
#pragma unroll
    for (int j = 0; j < C; j++) {
        int k = lane + j * L;
        if (k < 12) {
            v[j] = w.template get<CS>(row * 12 + k);
            d[j] = __half2float(w.d[row * 12 + k]);
        }
    }
    if constexpr (Fuse) {
        P::apply(x, pack, ds, T);
        __syncthreads();
        a = {pack, ds};
    }
#pragma unroll
    for (int m = 0; m < T; m++) {
        float val[C] = {};
#pragma unroll
        for (int j = 0; j < C; j++) {
            int k = lane + j * L;
            if (k < 12) {
                Block b = a.q[m * 12 + k];
                int dot = dot4(v[j].b, b.b, dot4(v[j].a, b.a, 0));
                val[j] = __fmul_rn(float(dot), d[j] * a.d[m * 12 + k]);
            }
        }
        float y = val[0];
        if constexpr (C == 3) y += val[2];
        if constexpr (C >= 2) y += val[1];
        for (int h = L / 2; h; h /= 2)
            y += __shfl_xor_sync(~0u, y, h, L);
        if (!lane) save(out + m * 3072 + row, y, relu);
    }
}
template <int T, class O>
inline void q8_select(const B *x, W8 w, int8_t *act, O *out, int N, int K, float relu, cudaStream_t s,
                      bool ready) {
    if (N == 3072 && K == 384) {
        if constexpr (T >= 3) {
            if (ready) return run<T, 16, 12, false>(view(act, T * K), w, out, N, K, relu, s);
        }
        if (ready)
            shortk<T, 4, true, false><<<96, 128, 0, s>>>(x, view(act, T * K), w, out, relu);
        else
            shortk<T, 4, true, true><<<96, 128, 0, s>>>(x, {}, w, out, relu);
        return;
    }
    if (!ready) {
        if (K == 384) return direct<T, 16, 12, false, 256>(x, w, out, N, relu, s);
        if constexpr (T <= 2) {
            if (K == 768) return direct<T, 16, 24, true, 256>(x, w, out, N, relu, s);
            if (K == 1024) return direct<T, 16, 32, true, 256>(x, w, out, N, relu, s);
        }
        nc_q8_1_pack_sm86(x, act, T, K, s, K == 1024 || (K == 3072 && N <= 1024));
    }
    A8 a = view(act, T * K);
    if (K == 384) return run<T, 8, 12, false>(a, w, out, N, K, relu, s);
    if (K == 768) return run<T, 8, 24, false>(a, w, out, N, K, relu, s);
    if (K == 1024) return run<T, 16, 32, true, 64>(a, w, out, N, K, relu, s);
    if (K == 3072 && N <= 4632) {
        if (N == 3072 || (T == 1 && N >= 4096)) return run<T, 32, 96, true>(a, w, out, N, K, relu, s);
        return run<T, 32, 96, true, 64>(a, w, out, N, K, relu, s);
    }
    if constexpr (T >= 3)
        if (K == 4096) return run<T, 32, 128, true>(a, w, out, N, K, relu, s);
    run<T, 32, 0, true>(a, w, out, N, K, relu, s);
}
// The producer-pack extension appeared after Wave 2. Respect its
// prepacked flag, and decline a fused W1 whose caller needs a second output.
template <class W, class = void> struct ProducerPack : std::false_type {};
template <class W>
struct ProducerPack<W, std::void_t<decltype(W::prepacked), decltype(W::pack_relu)>> : std::true_type {};
inline bool supported(int N, int K, int T) {
    return T >= 1 && T <= 4 && N > 0 && K > 0 && !(K % 32) && int64_t(N) * K <= INT32_MAX - 512 && K <= 12288;
}
} // namespace dense

// Accept a Wave 2 NcLinearWeight without changing the Wave 1 ABI in this
// worktree. Set ready only if act already holds Q8_1 for this exact T,K,x.
template <class Weight, class O>
inline bool nc_q8_smallk_sm86(const __nv_bfloat16 *x, const Weight &w, O *out, int T, cudaStream_t s,
                              bool ready = false) {
    static_assert(std::is_same_v<O, float> || std::is_same_v<O, __nv_bfloat16>);
    if constexpr (dense::ProducerPack<Weight>::value) {
        if constexpr (std::is_same_v<O, __nv_bfloat16>) {
            if (w.pack_relu) return false;
        }
        ready = ready || w.prepacked;
    }
    if (!dense::supported(w.N, w.K, T) || !w.q8 || !w.scale || !w.act || !out || (!ready && !x)) return false;
    dense::W8 weight{w.q8, w.scale};
#define NC_Q8_CALL(M)                                                                                            \
    case M:                                                                                                      \
        dense::q8_select<M>(x, weight, w.act, out, w.N, w.K, w.relu_scale, s, ready);                            \
        break
    switch (T) {
        NC_Q8_CALL(1);
        NC_Q8_CALL(2);
        NC_Q8_CALL(3);
        NC_Q8_CALL(4);
    }
#undef NC_Q8_CALL
    return true;
}
} // namespace strata::nemochonk::sm86
