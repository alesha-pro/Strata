#pragma once
#include "nc_q8_smallk_sm86.cuh"

namespace strata::nemochonk::sm86 {
namespace dense {
// Offset-binary codes in independently vectorizable planes. A word holds
// four byte lanes. Each nibble pair corresponds to offsets k and k+4.
template <int Bits> struct Packed {
    static_assert(Bits == 4 || Bits == 6);
    uint4 *lo; // N*K/32
    uint2 *hi; // N*K/32 in Q6 only
    __half *d; // N*K/32
    static constexpr size_t bytes(size_t n) { return n / 32 * (4 * Bits + 2); }
    static Packed from(void *payload, __half *scales, size_t n) {
        auto q = static_cast<uint4 *>(payload);
        return {q, Bits == 6 ? reinterpret_cast<uint2 *>(q + n / 32) : nullptr, scales};
    }
    template <bool CS> __device__ __forceinline__ Block get(int i) const {
        uint4 a = load<CS>(lo + i);
        uint2 h{};
        if constexpr (Bits == 6) h = hi[i];
        Block out;
#pragma unroll
        for (int j = 0; j < 8; j++) {
            unsigned x = (reinterpret_cast<unsigned *>(&a)[j / 2] >> (4 * (j % 2))) & 0x0f0f0f0f;
            if constexpr (Bits == 6) {
                unsigned z = (j < 4 ? h.x : h.y) >> (2 * (j % 4));
                x |= (z & 0x03030303u) << 4;
            }
            // Add a byte-wise bias with no carries, then flip the sign bit.
            reinterpret_cast<unsigned *>(&out)[j] = (x + (Bits == 6 ? 0x60606060u : 0x78787878u)) ^ 0x80808080u;
        }
        return out;
    }
};
__device__ __forceinline__ void fwht(float &a, float &b, int l) {
#pragma unroll
    for (int r = 1; r < 32; r *= 2) {
        float p = __shfl_xor_sync(~0u, a, r), q = __shfl_xor_sync(~0u, b, r);
        a = p + ((l & r) ? -a : a);
        b = q + ((l & r) ? -b : b);
    }
    float u = (a + b) * .125f;
    b = (a - b) * .125f;
    a = u;
}
__device__ __forceinline__ float amax(float v) {
    float f = fabsf(v);
#pragma unroll
    for (int r = 16; r; r /= 2)
        f = fmaxf(f, __shfl_xor_sync(~0u, f, r));
    return f;
}
template <int Bits> __device__ __forceinline__ void encode(float v, Packed<Bits> w, int g, int l) {
    constexpr int lim = (1 << (Bits - 1)) - 1;
    float d = __fdiv_rn(amax(v), float(lim));
    if (!l) w.d[g] = __float2half_rn(d);
    unsigned t = (d > 0 ? max(-lim, min(lim, __float2int_rn(__fdiv_rn(v, d)))) : 0) + lim + 1;
    unsigned t4 = __shfl_xor_sync(~0u, t, 4);
    if (!(l & 4)) reinterpret_cast<uint8_t *>(w.lo + g)[(l >> 3) * 4 + (l & 3)] = (t & 15u) | (t4 << 4);
    if constexpr (Bits == 6) {
        unsigned u = (t >> 4) | ((t4 >> 4) << 2);
        unsigned v8 = __shfl_xor_sync(~0u, u, 8);
        if (!(l & 12)) reinterpret_cast<uint8_t *>(w.hi + g)[(l >> 4) * 4 + (l & 3)] = u | (v8 << 4);
    }
}
template <int Bits> static __global__ void encode_weights(const B *src, Packed<Bits> w, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x, l = i % 32, g = i / 32;
    if constexpr (Bits == 6) {
        if (i < n) encode<6>(float(src[i]), w, g, l);
    } else if (i < n / 2) {
        float a = src[g * 64 + l], b = src[g * 64 + l + 32];
        fwht(a, b, l);
        encode<4>(a, w, g * 2, l);
        encode<4>(b, w, g * 2 + 1, l);
    }
}
template <bool Quantize> static __global__ void rotate(const B *src, int8_t *act, float *scale, B *y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n / 2) return;
    int l = i % 32, off = i / 32 * 64 + l;
    float a = src[off], b = src[off + 32];
    fwht(a, b, l);
    if constexpr (Quantize) {
        float sa = amax(a) * (1.f / 127.f), sb = amax(b) * (1.f / 127.f);
        if (!l) {
            scale[off / 32] = sa;
            scale[off / 32 + 1] = sb;
        }
        act[off] = byte(a, sa);
        act[off + 32] = byte(b, sb);
    } else {
        y[off] = B(a);
        y[off + 32] = B(b);
    }
}
template <int Bits> static __global__ void expand_piece(Packed<Bits> w, uint4 *out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n / 8) return;
    unsigned p = reinterpret_cast<const unsigned *>(w.lo)[i];
    unsigned a = p & 0x0f0f0f0f, b = (p >> 4) & 0x0f0f0f0f;
    if constexpr (Bits == 6) {
        unsigned h = reinterpret_cast<const unsigned *>(w.hi)[i / 2] >> (4 * (i % 2));
        a |= (h << 4) & 0x30303030u;
        b |= (h << 2) & 0x30303030u;
    }
    constexpr unsigned add = Bits == 6 ? 0x60606060u : 0x78787878u;
    uint2 codes = make_uint2((a + add) ^ 0x80808080u, (b + add) ^ 0x80808080u);
    out[i] = expand_pair(codes, __half2float(w.d[i / 4]));
}
// Each lane decodes eight neighboring coefficients. Keep the first three
// butterfly stages local, then exchange partial results within groups of eight.
static __global__ void inverse8(Packed<4> w, uint4 *out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n / 8) return;
    int lane = i & 7;
    unsigned v = reinterpret_cast<const unsigned *>(w.lo)[i];
    float d = __half2float(w.d[i / 4]), x[8];
#pragma unroll
    for (int k = 0; k < 8; k++)
        x[k] = float(int((v >> (8 * (k & 3) + 4 * (k >> 2))) & 15) - 8) * d;
#pragma unroll
    for (int j = 1; j <= 4; j *= 2) {
#pragma unroll
        for (int k = 0; k < 8; k++)
            if (!(k & j)) {
                float a = x[k], b = x[k + j];
                x[k] = a + b;
                x[k + j] = a - b;
            }
    }
    unsigned mask = 255u << (threadIdx.x & 24);
#pragma unroll
    for (int j = 1; j <= 4; j *= 2) {
#pragma unroll
        for (int k = 0; k < 8; k++) {
            float other = __shfl_xor_sync(mask, x[k], j, 8);
            x[k] = other + ((lane & j) ? -x[k] : x[k]);
        }
    }
    uint4 y;
#pragma unroll
    for (int k = 0; k < 4; k++)
        reinterpret_cast<__nv_bfloat162 *>(&y)[k] = __floats2bfloat162_rn(x[2 * k] * .125f, x[2 * k + 1] * .125f);
    out[i] = y;
}
} // namespace dense

using Q6_B32 = dense::Packed<6>;
using Q4_H64 = dense::Packed<4>;
template <int Bits>
inline void nc_dense_pack_sm86(const __nv_bfloat16 *bf, dense::Packed<Bits> w, int count, cudaStream_t stream) {
    constexpr int unit = Bits == 6 ? 256 : 512;
    dense::encode_weights<Bits><<<(count + unit - 1) / unit, 256, 0, stream>>>(bf, w, count);
}
// With rotated=true the Q4 result must be paired with nc_fwht64_bf16_sm86
// on the input before GEMM. The default returns weights in the original basis.
template <int Bits>
inline void nc_dense_expand_sm86(dense::Packed<Bits> w, __nv_bfloat16 *out, int count, cudaStream_t stream,
                                 bool rotated = false) {
    if constexpr (Bits == 4) {
        if (!rotated) {
            dense::inverse8<<<(count + 2047) / 2048, 256, 0, stream>>>(w, reinterpret_cast<uint4 *>(out), count);
            return;
        }
    }
    dense::expand_piece<Bits>
        <<<(count + 2047) / 2048, 256, 0, stream>>>(w, reinterpret_cast<uint4 *>(out), count);
}
inline void nc_fwht64_bf16_sm86(const __nv_bfloat16 *x, __nv_bfloat16 *y, int count, cudaStream_t s) {
    dense::rotate<false><<<(count + 511) / 512, 256, 0, s>>>(x, nullptr, nullptr, y, count);
}
template <int Bits>
inline void nc_dense_act_sm86(const __nv_bfloat16 *x, int8_t *act, int T, int K, cudaStream_t s) {
    if constexpr (Bits == 6)
        nc_q8_1_pack_sm86(x, act, T, K, s);
    else {
        int n = T * K;
        dense::rotate<true>
            <<<(n + 511) / 512, 256, 0, s>>>(x, act, reinterpret_cast<float *>(act + n), nullptr, n);
    }
}
namespace dense {
struct RotatePack {
    static __device__ __forceinline__ void apply(const B *x, Block *q, float *d, int t) {
        for (int i = threadIdx.x; i < 192 * t; i += blockDim.x) {
            int l = i % 32, off = i / 32 * 64 + l;
            float a = x[off], b = x[off + 32];
            fwht(a, b, l);
            float sa = amax(a) * (1.f / 127.f), sb = amax(b) * (1.f / 127.f);
            if (!l) {
                d[off / 32] = sa;
                d[off / 32 + 1] = sb;
            }
            reinterpret_cast<int8_t *>(q)[off] = byte(a, sa);
            reinterpret_cast<int8_t *>(q)[off + 32] = byte(b, sb);
        }
    }
};
template <int T, int Bits, class O>
inline void select_low(const B *x, int8_t *act, Packed<Bits> w, O *out, int N, int K, float relu, cudaStream_t s,
                       bool ready) {
    if (!ready && K == 384 && N == 3072) {
        using P = std::conditional_t<Bits == 6, Pack4, RotatePack>;
        shortk<T, 4, true, true, P><<<96, 128, 0, s>>>(x, {}, w, out, relu);
        return;
    }
    if (!ready) nc_dense_act_sm86<Bits>(x, act, T, K, s);
    auto a = view(act, T * K);
    if (K == 384) return run<T, 4, 12, false>(a, w, out, N, K, relu, s);
    if (K == 4096) return run<T, 32, 128, true>(a, w, out, N, K, relu, s);
    if (K == 3072 && (N == 3072 || T >= 3 || Bits == 4)) return run<T, 32, 96, true>(a, w, out, N, K, relu, s);
    if (K == 3072) return run<T, 32, 0, true, 64>(a, w, out, N, K, relu, s);
    run<T, 32, 0, true>(a, w, out, N, K, relu, s);
}
} // namespace dense

// For Q4_H64, ready means act was packed after a normalized FWHT.
// For Q6_B32 the Wave 2 activation bytes are directly reusable.
template <int Bits, class O>
inline bool nc_dense_lowbit_sm86(const __nv_bfloat16 *x, dense::Packed<Bits> w, int8_t *act, O *out, int N, int K,
                                 int T, cudaStream_t s, float relu = 0, bool ready = false) {
    static_assert(std::is_same_v<O, float> || std::is_same_v<O, __nv_bfloat16>);
    if (!dense::supported(N, K, T) || !act || !out || (!ready && !x) || !w.lo || !w.d || (Bits == 4 && K % 64) ||
        (Bits == 6 && !w.hi))
        return false;

#define NC_LOW_CALL(M)                                                                                           \
    case M:                                                                                                      \
        dense::select_low<M>(x, act, w, out, N, K, relu, s, ready);                                              \
        break
    switch (T) {
        NC_LOW_CALL(1);
        NC_LOW_CALL(2);
        NC_LOW_CALL(3);
        NC_LOW_CALL(4);
    }
#undef NC_LOW_CALL
    return true;
}
} // namespace strata::nemochonk::sm86
