// src/kernels/cuda/dense_bigblk.cu - STRATA_DENSE_BIGBLK=1 (off by default): the dense projections of a 2048-wide model in blocks that
// all fit on the card at once, for sm_86 cards with 64 SMs or more.  Compiled with native_mmvq.cu's flags (--use_fast_math).
//   in   2048 -> 4096 / 8192 (attn_qkv, attn_gate, attn_q)   IQ4_XS, Q4_K, Q5_K         128 blocks of 8 warps, 4 rows a warp
//   out  4096 -> 2048 (ssm_out, attn_output)                 IQ4_XS, Q4_K, Q5_K, Q6_K    64 blocks of 32 rows, 2 or 4 rows a warp
// Up to 8 columns, read from the plain q8_1 blocks (no native_q8_1_interleave launch); dense_bigblk_takes has the single-column calls
// that stay with the default kernels.
//
// Every output is native_mmvq's bit for bit (dense_bigblk_parity): a lane covers the same elements, forms the same integers, adds its
// blocks in the same order, and the warp reduces over the same xor tree.  The fused multiply-adds are spelled out here as nvcc contracts
// native_mmvq's expressions (checked with CUDA 12.8); a toolkit that contracts them another way changes native_mmvq's last bits, not
// these, and dense_bigblk_parity then fails.  What differs is the work around the arithmetic:
//   * a block stages the activations of all its columns in shared memory once, in the order the weights have in their words, together
//     with the products that depend on activations only;
//   * a warp owns several rows, so an activation is loaded once for all of them;
//   * the next weights are requested before the current ones are used up;
//   * an integer dot product starts at the bits of 1.5 * 2^23, so (float) dot * scale is one exact fma without a conversion.
#include "strata/kernels/dense_bigblk.hpp"
#include "strata/core/q4_opt.hpp"

#if defined(STRATA_Q4_OPT) && !defined(__HIPCC__)
#include "strata/kernels/dp4a.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <type_traits>

namespace strata::kernels {
namespace bigblk {

// A dot product p that starts at kMagicI is, read as a float, 1.5 * 2^23 + p exactly for |p| < 2^22.
constexpr int kMagicI = 0x4B400000;
constexpr float kMagicF = 12582912.0f;
__device__ __forceinline__ float half_bits(int h) { return __half2float(__ushort_as_half((unsigned short) h)); }

// ============================================ in: 2048 -> 4096 / 8192 ============================================
namespace in {
constexpr int ROWS = 4, WARPS = 8, BLOCKS = 128;   // rows a warp takes at a time; warps a block; blocks (two an SM)

// two instructions without a plain C++ spelling, and loads the compiler may not move behind the staging
__device__ __forceinline__ unsigned prmt(unsigned a, unsigned b, unsigned c) {
    unsigned r;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
}
__device__ __forceinline__ int dp4a_us(unsigned a, int b, int c) {
    int r;
    asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
}
__device__ __forceinline__ unsigned rotl(unsigned x, int s) { return __funnelshift_l(x, x, s); }
__device__ __forceinline__ int4 ldw4(const void* p) {
    int4 v;
    asm volatile("ld.global.nc.v4.s32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}
__device__ __forceinline__ int2 ldw2(const void* p) {
    int2 v;
    asm volatile("ld.global.nc.v2.s32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
    return v;
}
__device__ __forceinline__ int ldw1(const void* p) {
    int v;
    asm volatile("ld.global.nc.s32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}

// a small unsigned byte of r as a float, times 2^-SH: byte K under the bits of 2^(23 - SH), whose unit in the last place is 2^-SH
template <int K, int SH>
__device__ __forceinline__ float byte_f(unsigned r) {
    constexpr unsigned base = (unsigned) (150 - SH) << 23;
    constexpr float sub = (float) (1u << (23 - SH));
    return __fadd_rn(__int_as_float((int) prmt(r, base, 0x7640u + K)), -sub);
}

// one q8_1 block: half d, half sum, 32 codes
constexpr int kXB = 36;
__device__ __forceinline__ int xword(const uint8_t* x, int b, int p) { return __ldg(reinterpret_cast<const int*>(x + (size_t) b * kXB + 4 + 4 * p)); }
__device__ __forceinline__ float xscale(const uint8_t* x, int b) { return half_bits(__ldg(reinterpret_cast<const unsigned short*>(x + (size_t) b * kXB))); }

// ---- IQ4_XS ----
// block 136 bytes: half d, u16 scales_h, u8 scales_l[4], 128 bytes of codes.  A lane covers one 32-element sub-block; a step is 4 blocks.
struct FmtIQ4XS {
    static constexpr int BLOCK = 136, ROW = 8 * BLOCK, STEPS = 2, STEP_BYTES = 4 * BLOCK;
    struct Raw { int2 a, b, h; };
    struct Dec { unsigned w[8]; float fls, kls, dw; };
    struct Off { int q, h; };
    template <int NC> struct Act { int4 u[NC][64][2]; int2 a[NC][64]; };   // a: 1.5 * 2^23 - 128 * (sum of the 32 codes), d8
    struct Col { int4 u0, u1; int c; float d8; };

    __device__ static Off off(int lane) { return {(lane >> 3) * BLOCK + 8 + 16 * (lane & 7), (lane >> 3) * BLOCK}; }
    __device__ static Raw load(const uint8_t* p, const Off& o) { return {ldw2(p + o.q), ldw2(p + o.q + 8), ldw2(p + o.h)}; }

    // Four codes of an int as unsigned bytes 128 + value.  T0 T1 hold -value of codes 0..7 and T2 T3 value of codes 8..15, all below
    // 128: a selector nibble with bit 3 set replicates the sign of the byte it names, which is 0, so each half yields 0 for the other
    // half's codes.  Every byte of the sum is in 1..241: nothing carries.
    __device__ static void lut(int q, unsigned& w0, unsigned& w1) {
        constexpr unsigned T0 = 0x4153687Fu, T1 = 0x0A162331u, T2 = 0x26190D01u, T3 = 0x71594535u;
        const unsigned u = (unsigned) q, n = u ^ 0x88888888u;
        w0 = prmt(T2, T3, n) + 0x80808080u - prmt(T0, T1, u);
        w1 = prmt(T2, T3, n >> 16) + 0x80808080u - prmt(T0, T1, u >> 16);
    }
    __device__ static Dec decode(const Raw& r, int lane) {
        Dec d;
        lut(r.a.x, d.w[0], d.w[1]);
        lut(r.a.y, d.w[2], d.w[3]);
        lut(r.b.x, d.w[4], d.w[5]);
        lut(r.b.y, d.w[6], d.w[7]);
        const int s = lane & 7;
        const unsigned lo = ((unsigned) r.h.y >> (4 * s)) & 15u, hi = ((unsigned) r.h.x >> (16 + 2 * s)) & 3u;
        d.fls = (float) ((int) (lo | (hi << 4)) - 32);
        d.kls = __fmul_rn(d.fls, -kMagicF);
        d.dw = half_bits(r.h.x);
        return d;
    }
    template <int NC, int NT>
    __device__ static void stage(Act<NC>& act, const uint8_t* x, int tid) {
#pragma unroll
        for (int i0 = 0; i0 < NC * 64; i0 += NT) {
            const int i = i0 + tid;
            if (i < NC * 64) {
                const int c = i >> 6, b = i & 63;   // columns are 64 blocks apart
                int u[8], s = 0;
#pragma unroll
                for (int j = 0; j < 8; ++j) u[j] = xword(x, i, j);
                const float d = xscale(x, i);
#pragma unroll
                for (int j = 0; j < 8; ++j) s = STRATA_DP4A(0x01010101, u[j], s);
                int v[8];
#pragma unroll
                for (int j = 0; j < 4; ++j) {   // codes come nibble by nibble: elements 0, 16, 1, 17, ...
                    v[2 * j] = (int) prmt((unsigned) u[j], (unsigned) u[j + 4], 0x5140u);
                    v[2 * j + 1] = (int) prmt((unsigned) u[j], (unsigned) u[j + 4], 0x7362u);
                }
                act.u[c][b][0] = make_int4(v[0], v[1], v[2], v[3]);
                act.u[c][b][1] = make_int4(v[4], v[5], v[6], v[7]);
                act.a[c][b] = make_int2(kMagicI - 128 * s, __float_as_int(d));
            }
        }
    }
    template <int NC> __device__ static Col col(const Act<NC>& act, int c, int k) {
        const int2 a = act.a[c][k];
        return {act.u[c][k][0], act.u[c][k][1], a.x, __int_as_float(a.y)};
    }
    template <int NC> static constexpr bool lean = false;
    // native_mmvq: sumi = sum v u; sumi *= ls - 32; acc[v] = 0 + (dw * d8) * (float) sumi, one chunk per acc at 8 blocks a row
    template <bool LEAN>
    __device__ static float dot(const Dec& d, const Col& x) {
        int s = dp4a_us(d.w[0], x.u0.x, x.c);
        s = dp4a_us(d.w[1], x.u0.y, s);
        s = dp4a_us(d.w[2], x.u0.z, s);
        s = dp4a_us(d.w[3], x.u0.w, s);
        s = dp4a_us(d.w[4], x.u1.x, s);
        s = dp4a_us(d.w[5], x.u1.y, s);
        s = dp4a_us(d.w[6], x.u1.z, s);
        s = dp4a_us(d.w[7], x.u1.w, s);
        const float fs = fmaf(__int_as_float(s), d.fls, d.kls);   // exactly sumi * (ls - 32), |.| < 2^24
        return __fmul_rn(__fmul_rn(d.dw, x.d8), fs);
    }
};

// ---- Q4_K, Q5_K ----
// block: half2 (d, dmin), 12 bytes of 6-bit scales and mins, (Q5_K: 32 bytes of high bits), 128 bytes of low nibbles.  A lane covers 16
// elements: word p and p + 4 of the low nibbles of sub-block pair j (its first sub-block) and of the high ones (its second).
template <bool Q5>
struct FmtK {
    static constexpr int QS = Q5 ? 48 : 16, BLOCK = QS + 128, ROW = 8 * BLOCK, STEPS = 4, STEP_BYTES = 2 * BLOCK;
    static constexpr int SH1 = Q5 ? 1 : 4;   // the second sub-block's codes stay shifted left by SH1, its scale is divided by 2^SH1
    struct Raw { int q0, q1, b0, b1; int4 h; };
    struct Dec { unsigned v[4]; float s0, k0, s1, k1, m0, m1, dx, dy; };
    struct Off { int q, b, h; };
    template <int NC> struct Act { int4 u[NC][128]; float4 a[NC][128]; };   // a: d8 of the two q8_1 blocks, d8 * (sum of the lane's 8 codes) of each
    struct Col { int4 u; float4 a; };

    __device__ static Off off(int lane) {
        const int blk = (lane >> 4) * BLOCK, j = (lane >> 2) & 3, p = lane & 3;
        return {blk + QS + 32 * j + 4 * p, blk + 16 + 4 * p, blk};
    }
    __device__ static Raw load(const uint8_t* p, const Off& o) {
        Raw r;
        r.h = ldw4(p + o.h);
        r.q0 = ldw1(p + o.q);
        r.q1 = ldw1(p + o.q + 16);
        if constexpr (Q5) {
            r.b0 = ldw1(p + o.b);
            r.b1 = ldw1(p + o.b + 16);
        } else {
            r.b0 = r.b1 = 0;
        }
        return r;
    }
    __device__ static void codes(int q, int b, int rot, unsigned& lo, unsigned& hi) {
        const unsigned u = (unsigned) q;
        if constexpr (Q5) {   // the fifth bits of byte k sit at bits 2j and 2j + 1: turned to 4 and 5
            const unsigned t = rotl((unsigned) b, rot);
            lo = ((u & 0x0f0f0f0fu) | (t & ~0x0f0f0f0fu)) & 0x1f1f1f1fu;
            hi = (((u >> 3) & 0x1e1e1e1eu) | (t & ~0x1e1e1e1eu)) & 0x3e3e3e3eu;
        } else {
            lo = u & 0x0f0f0f0fu;
            hi = u & 0xf0f0f0f0u;
        }
    }
    __device__ static Dec decode(const Raw& r, int lane) {
        Dec d;
        const int j = (lane >> 2) & 3;
        const int rot = 4 - 2 * j;
        codes(r.q0, r.b0, rot, d.v[0], d.v[2]);
        codes(r.q1, r.b1, rot, d.v[1], d.v[3]);
        // bytes {scale 0, scale 1, min 0, min 1} of sub-blocks 2j, 2j + 1
        const unsigned pick = (j & 1) ? 0x7632u : 0x5410u;
        const unsigned a = prmt((unsigned) r.h.y, (unsigned) r.h.z, pick);
        const unsigned b = prmt((unsigned) r.h.w, (unsigned) r.h.w >> 4, pick);
        const unsigned s = j >= 2 ? (b & 0x0f0f0f0fu) | ((a >> 2) & 0x30303030u) : a & 0x3f3f3f3fu;
        d.s0 = byte_f<0, 0>(s);
        d.s1 = byte_f<1, SH1>(s);
        d.m0 = byte_f<2, 0>(s);
        d.m1 = byte_f<3, 0>(s);
        d.k0 = __fmul_rn(d.s0, -kMagicF);
        d.k1 = __fmul_rn(d.s1, -kMagicF);
        d.dx = half_bits(r.h.x);
        d.dy = half_bits((int) ((unsigned) r.h.x >> 16));
        return d;
    }
    template <int NC, int NT>
    __device__ static void stage(Act<NC>& act, const uint8_t* x, int tid) {
#pragma unroll
        for (int i0 = 0; i0 < NC * 128; i0 += NT) {
            const int i = i0 + tid;
            if (i < NC * 128) {
                const int c = i >> 7, k = i & 127, b = 2 * (i >> 2), p = i & 3;
                const int4 u = make_int4(xword(x, b, p), xword(x, b, p + 4), xword(x, b + 1, p), xword(x, b + 1, p + 4));
                const float d0 = xscale(x, b), d1 = xscale(x, b + 1);
                const int s0 = STRATA_DP4A(0x01010101, u.y, STRATA_DP4A(0x01010101, u.x, 0));
                const int s1 = STRATA_DP4A(0x01010101, u.w, STRATA_DP4A(0x01010101, u.z, 0));
                act.u[c][k] = u;
                act.a[c][k] = make_float4(d0, d1, __fmul_rn(d0, (float) s0), __fmul_rn(d1, (float) s1));   // 11 x 11 bits: exact
            }
        }
    }
    template <int NC> __device__ static Col col(const Act<NC>& act, int c, int k) { return {act.u[c][k], act.a[c][k]}; }
    template <int NC> static constexpr bool lean = Q5 && NC >= 6;   // one register a row fewer
    // native_mmvq: sd = fma(d8_1, dot1_1 * sc1, fma(d8_0, dot1_0 * sc0, 0)), sm the same with dot2 and m, o = fma(sd, dm.x, -(sm * dm.y))
    template <bool LEAN>
    __device__ static float dot(const Dec& d, const Col& x) {
        const int p0 = dp4a_us(d.v[1], x.u.y, dp4a_us(d.v[0], x.u.x, kMagicI));
        const int p1 = dp4a_us(d.v[3], x.u.w, dp4a_us(d.v[2], x.u.z, kMagicI));
        // exactly dot1_0 * sc0 and dot1_1 * sc1: one fma, or (LEAN) an add and a product, both exact
        const float f0 = fmaf(__int_as_float(p0), d.s0, d.k0);
        const float f1 = LEAN ? __fmul_rn(__fadd_rn(__int_as_float(p1), -kMagicF), d.s1) : fmaf(__int_as_float(p1), d.s1, d.k1);
        const float sd = fmaf(x.a.y, f1, __fmul_rn(x.a.x, f0));
        const float sm = fmaf(x.a.w, d.m1, __fmul_rn(x.a.z, d.m0));
        return fmaf(sd, d.dx, -__fmul_rn(sm, d.dy));
    }
};

// ---- the reduction ----
// CNT values a lane -> their CNT warp sums, value k in the lanes whose top bits spell k.  Each level adds the two values the xor
// butterfly (16, 8, 4, 2, 1) adds, so the sums are its bits (the scheme of s26_tsum.cuh).
template <int CNT, int O>
__device__ __forceinline__ float tsum(float* v, int lane) {
    if constexpr (CNT > 1) {
        constexpr int H = CNT / 2;
        const bool hi = (lane & O) != 0;
#pragma unroll
        for (int j = 0; j < H; ++j) {
            const float keep = hi ? v[j + H] : v[j], send = hi ? v[j] : v[j + H];
            v[j] = __fadd_rn(keep, __shfl_xor_sync(0xffffffffu, send, O));
        }
        return tsum<H, O / 2>(v, lane);
    } else if constexpr (O >= 1) {
        v[0] = __fadd_rn(v[0], __shfl_xor_sync(0xffffffffu, v[0], O));
        return tsum<1, O / 2>(v, lane);
    } else {
        return v[0];
    }
}
// the sums of columns C0..NC-1 of the four rows, in groups of 8, 4, 2, 1 columns (5 columns: 16 + 4 values, 22 shuffles and not 31)
template <int C0, int R, int NC>
__device__ __forceinline__ void reduce_store(const float (&acc)[R][NC], int lane, float* y, int n_out, int row0) {
    if constexpr (C0 < NC) {
        constexpr int left = NC - C0, C = left >= 7 ? 8 : left >= 4 ? 4 : left >= 2 ? 2 : 1, P = R * C;
        float v[P];
#pragma unroll
        for (int k = 0; k < P; ++k) v[k] = C0 + k / R < NC ? acc[k % R][C0 + k / R < NC ? C0 + k / R : 0] : 0.0f;
        const float s = tsum<P, 16>(v, lane);
        constexpr int L = P == 32 ? 5 : P == 16 ? 4 : P == 8 ? 3 : P == 4 ? 2 : 1;
        const int k = lane >> (5 - L), c = C0 + k / R;
        if ((lane & ((32 >> L) - 1)) == 0 && c < NC) y[(size_t) c * n_out + row0 + k % R] = s;
        reduce_store<C0 + C, R, NC>(acc, lane, y, n_out, row0);
    }
}

// ---- the kernel ----
// TASKS groups of four rows a warp, one after the other: a block computes 32 * TASKS rows.  Up to 5 columns the next step's weights are
// requested before this step's sums (PF); past that the 24 to 32 registers it takes are not there.
template <class F, int NC, int TASKS>
__launch_bounds__(32 * WARPS, 2)
__global__ void dense_bigblk_in_kernel(const uint8_t* __restrict__ w, const uint8_t* __restrict__ x, float* __restrict__ y, int n_out) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ == 860   // empty elsewhere, and never launched there: card_ok
    constexpr int R = ROWS;
    constexpr bool PF = NC <= 5;
    __shared__ typename F::template Act<NC> act;
    const int tid = int(threadIdx.x), lane = tid & 31;
    const int row0 = (int(blockIdx.x) * WARPS + (tid >> 5)) * TASKS * R;
    const typename F::Off off = F::off(lane);
    unsigned at = (unsigned) row0 * F::ROW;   // byte offset of the step (a matrix is at most 11.5 MB)
    typename F::Raw raw[R];
#pragma unroll
    for (int r = 0; r < R; ++r) raw[r] = F::load(w + (at + r * F::ROW), off);   // on their way while the activations are staged
    F::template stage<NC, 32 * WARPS>(act, x, tid);
    __syncthreads();
    float acc[R][NC];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[r][c] = 0.0f;
#pragma unroll 1
    for (int i = 0; i < TASKS * F::STEPS; ++i) {   // the steps of the warp's row groups, one group after the other
        const int s = i % F::STEPS;
        const bool wrap = s == F::STEPS - 1, more = i != TASKS * F::STEPS - 1;
        typename F::Dec d[R];
#pragma unroll
        for (int r = 0; r < R; ++r) d[r] = F::decode(raw[r], lane);
        at += TASKS > 1 && wrap ? R * F::ROW - (F::STEPS - 1) * F::STEP_BYTES : F::STEP_BYTES;   // the next step, or the next group's first
        if (PF && more)
#pragma unroll
            for (int r = 0; r < R; ++r) raw[r] = F::load(w + (at + r * F::ROW), off);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const typename F::Col a = F::template col<NC>(act, c, 32 * s + lane);
#pragma unroll
            for (int r = 0; r < R; ++r) acc[r][c] = __fadd_rn(acc[r][c], F::template dot<F::template lean<NC>>(d[r], a));
        }
        if (!PF && more)
#pragma unroll
            for (int r = 0; r < R; ++r) raw[r] = F::load(w + (at + r * F::ROW), off);
        if (wrap) {
            reduce_store<0, R, NC>(acc, lane, y, n_out, row0 + i / F::STEPS * R);
#pragma unroll
            for (int r = 0; r < R; ++r)
#pragma unroll
                for (int c = 0; c < NC; ++c) acc[r][c] = 0.0f;
        }
    }
#endif
}

template <class F, int NC>
void launch(const uint8_t* w, const uint8_t* x, float* y, int n_out, cudaStream_t s) {
    if (n_out == 8192) dense_bigblk_in_kernel<F, NC, 2><<<BLOCKS, 32 * WARPS, 0, s>>>(w, x, y, n_out);
    else dense_bigblk_in_kernel<F, NC, 1><<<BLOCKS, 32 * WARPS, 0, s>>>(w, x, y, n_out);
}
}  // namespace in

// ============================================ out: 4096 -> 2048 ============================================
// A lane holds the raw weight bytes of D chunks a row and asks for the chunk D steps ahead as soon as one is decoded.
// Sums (native_mmvq's exact layout): chunk m = 4k + v; a_v = the chunks of v in ascending k; ((a_0 + a_1) + a_2) + a_3 a lane; then the
// xor butterfly.  s starts at +0, so a lane's s is never -0 and the sign of a zero below it cannot reach y.
namespace out {
constexpr int N_IN = 4096, N_OUT = 2048, BPR = N_IN / 256, XB = N_IN / 32;   // weight blocks a row; q8_1 blocks a column
constexpr int GRID = 64, ROWS = N_OUT / GRID;                                // blocks; rows a block
constexpr int Q8B = 36;                                                      // bytes of a q8_1 block: half2 (d, sum), int8 q[32]

// float(p) * k from the bits t of 1.5 * 2^23 + p, k an integer with |p * k| < 2^24 and nk = -kMagicF * k (exact): one fma whose exact
// result p * k is a float, so it is the float of the integer product, +0 included.
__device__ __forceinline__ float scaled(int t, float k, float nk) { return fmaf(__int_as_float(t), k, nk); }

__device__ __forceinline__ int ld32(const uint8_t* p) { return __ldg(reinterpret_cast<const int*>(p)); }
__device__ __forceinline__ int ld16(const uint8_t* p) { return (int) __ldg(reinterpret_cast<const unsigned short*>(p)); }
__device__ __forceinline__ int lds8(const uint8_t* p) { return (int) __ldg(reinterpret_cast<const signed char*>(p)); }
__device__ __forceinline__ int half_pair(float a, float b) {
    return (int) __half_as_ushort(__float2half(a)) | ((int) __half_as_ushort(__float2half(b)) << 16);
}

__host__ __device__ constexpr int pow2_ceil(int t) { return t <= 1 ? 1 : t <= 2 ? 2 : t <= 4 ? 4 : t <= 8 ? 8 : t <= 16 ? 16 : 32; }
__host__ __device__ constexpr int log2c(int p) { return p <= 1 ? 0 : 1 + log2c(p / 2); }

// The warp sums of the V values v[0..V) at once (the scheme of s26_tsum.cuh, without exchanging padding): each level
// adds the pair of values the plain butterfly adds.  Returns the sum of value tsum_token(lane); P = pow2_ceil(V).
template <int P, int V, int O = 16>
__device__ __forceinline__ float tsum(float* v, int lane) {
    if constexpr (P > 1) {
        constexpr int H = P / 2;
        const bool hi = (lane & O) != 0;
#pragma unroll
        for (int j = 0; j < H; ++j) {
            if (j >= V) continue;
            const float up = j + H < V ? v[j + H < V ? j + H : 0] : 0.0f;
            v[j] = __fadd_rn(hi ? up : v[j], __shfl_xor_sync(0xffffffffu, hi ? v[j] : up, O));
        }
        return tsum<H, (V < H ? V : H), O / 2>(v, lane);
    } else {
        float x = v[0];
#pragma unroll
        for (int o = O; o > 0; o >>= 1) x = __fadd_rn(x, __shfl_xor_sync(0xffffffffu, x, o));
        return x;
    }
}
template <int P> __device__ __forceinline__ int tsum_token(int lane) {   // bits 4, 3, .. of the lane, most significant first
    int k = 0;
#pragma unroll
    for (int b = 0; b < log2c(P); ++b) k = (k << 1) | ((lane >> (4 - b)) & 1);
    return k;
}

// ---- the formats ----
// CH      weight bytes of a chunk (what 32 lanes cover)            K      chunks a virtual warp has in a row (m = 4k + v)
// D       chunks a lane holds undecoded (K % D = 0)
// Smem    the staged activations of NC columns                    Raw    one lane's bytes of a chunk, as loaded
// X       one entry of Smem (E a column) as loaded: fetch, store   Dec    what the dot needs of them
// Act     one lane's activation of a chunk and column             add    a = a + dot (k > 0) or dot (k = 0), native_mmvq's floats

template <bool Q5>
struct KQ {   // Q4_K (144 bytes), Q5_K (176): {half2 dm; scales[12]; (qh[32];) qs[128]}; 16 lanes a block, two blocks a chunk
    static constexpr int BYTES = Q5 ? 176 : 144, CH = 2 * BYTES, K = 2, D = 2, ALIGN = 16;
    // [chunk * 32 + lane]: the lane's ints of its two q8_1 blocks, and Act::f; past 6 columns (static shared memory ends at 48 KB)
    // the half d0, d1 and the half sums it is made of
    template <int NC> struct Smem { int4 u[NC][256]; std::conditional_t<(NC <= 6), float4, int2> f[NC][256]; };
    struct Act { int4 u; float4 f; };   // f: d0, d1, d0 * sum(u.xy), d1 * sum(u.zw)
    struct Raw { uint4 h; int l0, l1, b0, b1; };
    struct Dec { int v00, v10, v01, v11; float k0, k1, n0, n1, m0, m1, dx, dy; };
    struct Ptr { const uint8_t *h, *l, *b; };

    static constexpr int E = 256;
    struct X { int u[4], d0, d1; };
    __device__ __forceinline__ static X fetch(const uint8_t* col, int i) {   // i = chunk * 32 + lane
        const uint8_t* const b = col + ((i >> 4) * 8 + 2 * ((i >> 2) & 3)) * Q8B;
        const uint8_t* const q = b + 4 + 4 * (i & 3);
        return {{ld32(q), ld32(q + 16), ld32(q + Q8B), ld32(q + Q8B + 16)}, ld16(b), ld16(b + Q8B)};
    }
    // 11 bits of d times 11 bits of sum: exact
    __device__ __forceinline__ static float4 facts(float d0, float d1, float s0, float s1) { return make_float4(d0, d1, __fmul_rn(d0, s0), __fmul_rn(d1, s1)); }
    template <int NC>
    __device__ __forceinline__ static void store(Smem<NC>& s, int c, int i, const X& x) {
        // the sum of 8 codes is at most 1024: a half holds it
        const float s0 = __fadd_rn(__int_as_float(STRATA_DP4A(0x01010101, x.u[1], STRATA_DP4A(0x01010101, x.u[0], kMagicI))), -kMagicF);
        const float s1 = __fadd_rn(__int_as_float(STRATA_DP4A(0x01010101, x.u[3], STRATA_DP4A(0x01010101, x.u[2], kMagicI))), -kMagicF);
        s.u[c][i] = make_int4(x.u[0], x.u[1], x.u[2], x.u[3]);
        if constexpr (NC <= 6) s.f[c][i] = facts(half_bits(x.d0), half_bits(x.d1), s0, s1);
        else s.f[c][i] = make_int2(x.d0 | (x.d1 << 16), half_pair(s0, s1));
    }
    __device__ __forceinline__ static Ptr ptr(const uint8_t* row, int lane) {
        const uint8_t* const b = row + (lane >> 4) * BYTES;
        const int g = (lane >> 2) & 3, p = lane & 3;
        return {b, b + (Q5 ? 48 : 16) + 32 * g + 4 * p, b + 16 + 4 * p};
    }
    __device__ __forceinline__ static Ptr next(const Ptr& p) { return {p.h + CH, p.l + CH, p.b + CH}; }
    __device__ __forceinline__ static Raw load(const Ptr& p, int o) {
        Raw r;
        r.h = __ldg(reinterpret_cast<const uint4*>(p.h + o));
        r.l0 = ld32(p.l + o);
        r.l1 = ld32(p.l + o + 16);
        r.b0 = r.b1 = 0;
        if constexpr (Q5) {
            r.b0 = ld32(p.b + o);
            r.b1 = ld32(p.b + o + 16);
        }
        return r;
    }
    __device__ __forceinline__ static Dec dec(const Raw& r, int lane) {
        constexpr int M = 0x0f0f0f0f;
        const int g = (lane >> 2) & 3;
        Dec w;
        if constexpr (Q5) {   // bit 2g (2g + 1) of every byte of qh is bit 4 of the low (high) nibble's code
            const int c0 = r.b0 >> (2 * g), c1 = r.b1 >> (2 * g);
            w.v00 = ((r.l0 & M) | ((c0 << 4) & ~M)) & 0x1f1f1f1f;
            w.v10 = ((r.l1 & M) | ((c1 << 4) & ~M)) & 0x1f1f1f1f;
            w.v01 = (((r.l0 >> 4) & M) | ((c0 << 3) & ~M)) & 0x1f1f1f1f;
            w.v11 = (((r.l1 >> 4) & M) | ((c1 << 3) & ~M)) & 0x1f1f1f1f;
        } else {
            w.v00 = r.l0 & M;
            w.v10 = r.l1 & M;
            w.v01 = (r.l0 >> 4) & M;
            w.v11 = (r.l1 >> 4) & M;
        }
        // the four 6-bit scales in one word: bytes sc[0], sc[1], m[0], m[1]
        const unsigned sel = (g & 1) ? 0x7632u : 0x5410u;
        const unsigned a = __byte_perm(r.h.y, r.h.z, sel), f = __byte_perm(r.h.w, r.h.w >> 4, sel);
        const unsigned s = g >= 2 ? (((a >> 2) & 0x30303030u) | (f & 0x0f0f0f0fu)) : (a & 0x3f3f3f3fu);
        w.k0 = (float) (int) (s & 0xffu);
        w.k1 = (float) (int) ((s >> 8) & 0xffu);
        w.m0 = (float) (int) ((s >> 16) & 0xffu);
        w.m1 = (float) (int) (s >> 24);
        w.n0 = __fmul_rn(w.k0, -kMagicF);
        w.n1 = __fmul_rn(w.k1, -kMagicF);
        w.dx = half_bits((int) (r.h.x & 0xffffu));
        w.dy = half_bits((int) (r.h.x >> 16));
        return w;
    }
    template <int NC>
    __device__ __forceinline__ static Act act(const Smem<NC>& s, int c, int i) {
        if constexpr (NC <= 6) return {s.u[c][i], s.f[c][i]};
        else {
            const int2 f = s.f[c][i];
            return {s.u[c][i], facts(half_bits(f.x & 0xffff), half_bits((int) ((unsigned) f.x >> 16)), half_bits(f.y & 0xffff),
                                     half_bits((int) ((unsigned) f.y >> 16)))};
        }
    }
    template <int STEP>
    __device__ __forceinline__ static void add(float& a, const Dec& w, const Act& x) {
        const int t0 = STRATA_DP4A(w.v10, x.u.y, STRATA_DP4A(w.v00, x.u.x, kMagicI));
        const int t1 = STRATA_DP4A(w.v11, x.u.w, STRATA_DP4A(w.v01, x.u.z, kMagicI));
        const float sd = fmaf(x.f.y, scaled(t1, w.k1, w.n1), __fmul_rn(x.f.x, scaled(t0, w.k0, w.n0)));
        const float sm = fmaf(x.f.w, w.m1, __fmul_rn(x.f.z, w.m0));
        const float o = fmaf(sd, w.dx, -__fmul_rn(sm, w.dy));
        if constexpr (STEP == 0) a = o;
        else a = __fadd_rn(a, o);
    }
};

struct Q6 {   // 210 bytes: ql[128], qh[64], int8 scales[16], half d; 32 lanes a block, one block a chunk
    static constexpr int BYTES = 210, CH = BYTES, K = 4, D = 2, ALIGN = 2;
    // [chunk * 32 + lane]: two ints and the bits of d0, d1; past 6 columns (static shared memory ends at 48 KB) d0, d1 as halves
    struct Wide { int4 u[512]; };
    struct Slim { int2 u[512]; int d[512]; };
    template <int NC> struct Smem { std::conditional_t<(NC <= 6), Wide, Slim> c[NC]; };
    struct Act { int u0, u1; float d0, d1; };
    struct Raw { int l0, l1, h0, h1, s0, s1, d; };
    struct Dec { int v0, v1; float k0, k1, n0, n1, d; };
    struct Ptr { const uint8_t *l, *h, *s, *d; };

    static constexpr int E = 512;
    struct X { int u0, u1, d0, d1; };
    __device__ __forceinline__ static X fetch(const uint8_t* col, int i) {   // i = chunk * 32 + lane
        const uint8_t* const b = col + ((i >> 5) * 8 + 4 * ((i >> 4) & 1) + ((i >> 3) & 1)) * Q8B;
        const uint8_t* const q = b + 4 + 4 * (i & 7);
        return {ld32(q), ld32(q + 2 * Q8B), ld16(b), ld16(b + 2 * Q8B)};
    }
    template <int NC>
    __device__ __forceinline__ static void store(Smem<NC>& s, int c, int i, const X& x) {
        if constexpr (NC <= 6) s.c[c].u[i] = make_int4(x.u0, x.u1, __float_as_int(half_bits(x.d0)), __float_as_int(half_bits(x.d1)));
        else {
            s.c[c].u[i] = make_int2(x.u0, x.u1);
            s.c[c].d[i] = x.d0 | (x.d1 << 16);
        }
    }
    __device__ __forceinline__ static Ptr ptr(const uint8_t* row, int lane) {
        const int hh = lane >> 4;
        return {row + 4 * lane, row + 128 + 4 * (8 * hh + (lane & 7)), row + 192 + 8 * hh + ((lane & 15) >> 2), row + 208};
    }
    __device__ __forceinline__ static Ptr next(const Ptr& p) { return {p.l + CH, p.h + CH, p.s + CH, p.d + CH}; }
    __device__ __forceinline__ static Raw load(const Ptr& p, int o) {   // blocks are 2-byte aligned
        return {ld16(p.l + o), ld16(p.l + o + 2), ld16(p.h + o), ld16(p.h + o + 2), lds8(p.s + o), lds8(p.s + o + 4), ld16(p.d + o)};
    }
    __device__ __forceinline__ static int sub32(int v) { return (int) (((unsigned) v + 0x60606060u) ^ 0x80808080u); }   // bytes 0..63 minus 32
    __device__ __forceinline__ static Dec dec(const Raw& r, int lane) {
        const int vl = r.l0 | (r.l1 << 16), vh = (r.h0 | (r.h1 << 16)) >> (2 * ((lane >> 3) & 1));
        Dec w;
        w.v0 = sub32((vl & 0x0f0f0f0f) | ((vh << 4) & 0x30303030));
        w.v1 = sub32(((vl >> 4) & 0x0f0f0f0f) | (vh & 0x30303030));
        w.k0 = (float) r.s0;
        w.k1 = (float) r.s1;
        w.n0 = __fmul_rn(w.k0, -kMagicF);
        w.n1 = __fmul_rn(w.k1, -kMagicF);
        w.d = half_bits(r.d);
        return w;
    }
    template <int NC>
    __device__ __forceinline__ static Act act(const Smem<NC>& s, int c, int i) {
        const auto v = s.c[c].u[i];
        if constexpr (NC <= 6) return {v.x, v.y, __int_as_float(v.z), __int_as_float(v.w)};
        else {
            const int d = s.c[c].d[i];
            return {v.x, v.y, half_bits(d & 0xffff), half_bits((int) ((unsigned) d >> 16))};
        }
    }
    template <int STEP>
    __device__ __forceinline__ static void add(float& a, const Dec& w, const Act& x) {
        const int t0 = STRATA_DP4A(w.v0, x.u0, kMagicI), t1 = STRATA_DP4A(w.v1, x.u1, kMagicI);
        const float s = fmaf(x.d1, scaled(t1, w.k1, w.n1), __fmul_rn(x.d0, scaled(t0, w.k0, w.n0)));
        if constexpr (STEP == 0) a = __fmul_rn(w.d, s);
        else a = fmaf(w.d, s, a);   // native_mmvq's acc = fma(d, s, acc)
    }
};

struct I4 {   // IQ4_XS, 136 bytes: half d; u16 scales_h; u8 scales_l[4]; qs[128]; 8 lanes a block, four blocks a chunk
    static constexpr int BYTES = 136, CH = 4 * BYTES, K = 1, D = 1, ALIGN = 8;
    // [chunk * 32 + lane] is a whole q8_1 block; its bytes are permuted so that the four nibbles of 16 weight bits meet their codes in
    // the order the table lookup produces them (native_mmvq: the lookup's result is permuted instead)
    template <int NC> struct Smem { int4 u[NC][2][128]; float d[NC][128]; };
    struct Act { int u[8]; float d; };
    struct Raw { uint2 h, q0, q1; };
    struct Dec { int v[8]; float k, n, d; };
    struct Ptr { const uint8_t *h, *q; };

    static constexpr int E = 256;
    struct X { int a0, a1, b0, b1, d; };
    __device__ __forceinline__ static X fetch(const uint8_t* col, int i) {   // half i / 128 of q8_1 block i % 128 = chunk * 32 + lane
        const uint8_t* const b = col + (i & 127) * Q8B;
        const uint8_t* const q = b + 4 + 8 * (i >> 7);
        return {ld32(q), ld32(q + 4), ld32(q + 16), ld32(q + 20), ld16(b)};
    }
    template <int NC>
    __device__ __forceinline__ static void store(Smem<NC>& s, int c, int i, const X& x) {
        const auto lo = [](int a, int b) { return (int) __byte_perm((unsigned) a, (unsigned) b, 0x5140u); };
        const auto hi = [](int a, int b) { return (int) __byte_perm((unsigned) a, (unsigned) b, 0x7362u); };
        s.u[c][i >> 7][i & 127] = make_int4(lo(x.a0, x.b0), hi(x.a0, x.b0), lo(x.a1, x.b1), hi(x.a1, x.b1));
        if (i < 128) s.d[c][i] = half_bits(x.d);
    }
    __device__ __forceinline__ static Ptr ptr(const uint8_t* row, int lane) {
        const uint8_t* const b = row + (lane >> 3) * BYTES;
        return {b, b + 8 + 16 * (lane & 7)};
    }
    __device__ __forceinline__ static Ptr next(const Ptr& p) { return {p.h + CH, p.q + CH}; }
    __device__ __forceinline__ static Raw load(const Ptr& p, int o) {
        return {__ldg(reinterpret_cast<const uint2*>(p.h + o)), __ldg(reinterpret_cast<const uint2*>(p.q + o)),
                __ldg(reinterpret_cast<const uint2*>(p.q + o + 8))};
    }
    // the codebook -127 -104 -83 -65 -49 -35 -22 -10 1 13 25 38 53 69 89 113: nibbles 0..3 of q as four bytes, in order
    __device__ __forceinline__ static int look(unsigned q, unsigned sel) {
        const unsigned lo = __byte_perm(0xBFAD9881u, 0xF6EADDCFu, q), hi = __byte_perm(0x26190D01u, 0x71594535u, q);
        return (int) __byte_perm(lo, hi, sel);
    }
    __device__ __forceinline__ static Dec dec(const Raw& r, int lane) {
        const unsigned q[4] = {r.q0.x, r.q0.y, r.q1.x, r.q1.y};
        const int k = lane & 7;
        Dec w;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const unsigned sel = 0x32103210u | ((q[j] >> 1) & 0x44444444u);
            w.v[2 * j] = look(q[j], sel);
            w.v[2 * j + 1] = look(q[j] >> 16, sel >> 16);
        }
        const int ls = (int) (((r.h.y >> (4 * k)) & 0xfu) | (((r.h.x >> (16 + 2 * k)) & 3u) << 4));
        w.k = (float) (ls - 32);
        w.n = __fmul_rn(w.k, -kMagicF);
        w.d = half_bits((int) (r.h.x & 0xffffu));
        return w;
    }
    template <int NC>
    __device__ __forceinline__ static Act act(const Smem<NC>& s, int c, int i) {
        const int4 a = s.u[c][0][i], b = s.u[c][1][i];
        return {{a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w}, s.d[c][i]};
    }
    template <int STEP>
    __device__ __forceinline__ static void add(float& a, const Dec& w, const Act& x) {
        int t = kMagicI;   // |sum| <= 32 * 127 * 127 < 2^22, times |ls - 32| <= 32 < 2^24
#pragma unroll
        for (int j = 0; j < 8; ++j) t = STRATA_DP4A(w.v[j], x.u[j], t);
        a = __fmul_rn(__fmul_rn(w.d, x.d), scaled(t, w.k, w.n));   // a_v = fma(dw * d8, sum, +0): one chunk a virtual warp
    }
};

// ---- the kernel ----
// R: rows a warp (2: 512 threads; 4: 256 threads).  GRID blocks.
template <class F, int NC, int R>
__launch_bounds__(ROWS / R * 32, 1)
__global__ void dense_bigblk_out_kernel(const uint8_t* __restrict__ w, const uint8_t* __restrict__ x, float* __restrict__ y) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ == 860   // empty elsewhere, and never launched there: card_ok
    constexpr int TH = ROWS / R * 32, NX = (NC * F::E + TH - 1) / TH;   // threads; entries a thread stages
    constexpr int NS = NX * TH / F::E;   // columns staged: NC, or one more that nobody reads when the threads do not come out even
    constexpr int V = R * NC, P = pow2_ceil(V), ROW = BPR * F::BYTES, K = F::K, D = F::D;
    using Smem = typename F::template Smem<NS>;
    __shared__ Smem sm;   // 16-byte aligned: int4

    const int t = int(threadIdx.x), lane = t & 31, warp = t >> 5;
    const int row0 = int(blockIdx.x) * ROWS + warp * R;
    typename F::Ptr p = F::ptr(w + (size_t) row0 * ROW, lane);
    typename F::Raw raw[D][R];

    // The activations (4.5 KB a column, in the L2) are asked for first and the weights right behind them, without a wait between.  No
    // branch: around the first loads it makes ptxas move the weights' in front.  So surplus threads stage an earlier column again, into
    // a column of their own: two warps storing to one word without a barrier would be a data race, even with equal bits.
    typename F::X e[NX];
#pragma unroll
    for (int i = 0; i < NX; ++i) {
        const int j = t + i * TH;
        e[i] = F::fetch(x + j / F::E % NC * (XB * Q8B), j % F::E);
    }
#pragma unroll
    for (int k = 0; k < D; ++k)
#pragma unroll
        for (int r = 0; r < R; ++r) raw[k][r] = F::load(p, k * 4 * F::CH + r * ROW);
#pragma unroll
    for (int i = 0; i < NX; ++i) F::template store<NS>(sm, (t + i * TH) / F::E, (t + i * TH) % F::E, e[i]);
    __syncthreads();

    float s[V];
#pragma unroll
    for (int i = 0; i < V; ++i) s[i] = 0.0f;
#pragma unroll 1
    for (int v = 0; v < 4; ++v) {
        const bool more = v < 3;
        const int i0 = v * 32 + lane;
        float a[V];
        auto step = [&]<int k>() {
            typename F::Dec d[R];
#pragma unroll
            for (int r = 0; r < R; ++r) d[r] = F::dec(raw[k % D][r], lane);
            // D steps ahead: this v's chunk k + D, or chunk k + D - K of the next v
            constexpr int off = k + D < K ? (k + D) * 4 * F::CH : (k + D - K) * 4 * F::CH + F::CH;
            if (k + D < K || more)
#pragma unroll
                for (int r = 0; r < R; ++r) raw[k % D][r] = F::load(p, off + r * ROW);
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const typename F::Act u = F::template act<NS>(sm, c, k * 128 + i0);
#pragma unroll
                for (int r = 0; r < R; ++r) F::template add<k>(a[c * R + r], d[r], u);
            }
        };
        step.template operator()<0>();
        if constexpr (K > 1) step.template operator()<1>();
        if constexpr (K > 2) { step.template operator()<2>(); step.template operator()<3>(); }
#pragma unroll
        for (int i = 0; i < V; ++i) s[i] = __fadd_rn(s[i], a[i]);
        p = F::next(p);
    }
    const float sum = tsum<P, V>(s, lane);
    const int k = tsum_token<P>(lane);
    if ((lane & (32 / P - 1)) == 0 && k < V) y[(size_t) (k / R) * N_OUT + row0 + k % R] = sum;
#endif
}

template <class F, int NC>
void launch(const uint8_t* w, const uint8_t* x, float* y, cudaStream_t s) {
    constexpr int R = NC > 4 && F::K > 1 ? 2 : 4;   // the K-quants past 4 columns: 16 warps of 2 rows, else 8 of 4
    dense_bigblk_out_kernel<F, NC, R><<<GRID, ROWS / R * 32, 0, s>>>(w, x, y);
}
}  // namespace out

// ============================================ dispatch ============================================
template <class L> void for_columns(int ncols, const L& f) {
    switch (ncols) {
    case 1: f.template operator()<1>(); break;
    case 2: f.template operator()<2>(); break;
    case 3: f.template operator()<3>(); break;
    case 4: f.template operator()<4>(); break;
    case 5: f.template operator()<5>(); break;
    case 6: f.template operator()<6>(); break;
    case 7: f.template operator()<7>(); break;
    default: f.template operator()<8>(); break;
    }
}
bool card_ok() {   // sm_86 with 64 SMs or more, running code compiled for sm_86 (an sm_80 cubin or older PTX has empty kernels); by device
    static std::atomic<int> ok[64]{};   // 0 unknown, 1 yes, -1 no
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void) cudaGetLastError(); return false; }
    int cur = ok[dev].load(std::memory_order_acquire);
    if (cur == 0) {
        int ma = 0, mi = 0, sm = 0;
        const bool good = cudaDeviceGetAttribute(&ma, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                          cudaDeviceGetAttribute(&mi, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess &&
                          cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess;
        cudaFuncAttributes fa{};
        const bool code = good && ma == 8 && mi == 6 && sm >= 64 && cudaFuncGetAttributes(&fa, out::dense_bigblk_out_kernel<out::I4, 2, 4>) == cudaSuccess;
        (void) cudaGetLastError();
        cur = code && fa.ptxVersion == 86 ? 1 : -1;
        ok[dev].store(cur, std::memory_order_release);
    }
    return cur > 0;
}
std::atomic<long long> g_calls{0};
}  // namespace bigblk

bool dense_bigblk_takes(int type, int n_in, int n_out, int ncols) {
    const bool k = type == 12 || type == 13 || type == 23;   // Q4_K, Q5_K, IQ4_XS; 14: Q6_K
    const bool in = n_in == 2048 && (n_out == 4096 || n_out == 8192) && k;
    const bool out = n_in == 4096 && n_out == 2048 && (k || type == 14);
    if (ncols < 1 || ncols > 8 || !(in || out)) return false;
    if (ncols == 1 && (out || (type == 13 && n_out == 4096))) return false;   // these took 3% to 9% longer than the default kernels
    const char* v = std::getenv("STRATA_DENSE_BIGBLK");
    return v != nullptr && v[0] == '1' && strata::core::q4_opt_enabled() && bigblk::card_ok();
}
bool dense_bigblk_mmvq(int type, const void* w, const void* x_q8_1, float* y, int n_out, int ncols, void* stream) {
    using namespace bigblk;
    const auto at = [](const void* p) { return reinterpret_cast<uintptr_t>(p); };
    const uintptr_t wa = type == 14 ? 2 : type == 23 ? 8 : 16;
    if (w == nullptr || x_q8_1 == nullptr || y == nullptr || stream == nullptr || at(w) % wa != 0 || at(x_q8_1) % 4 != 0 || at(y) % 4 != 0) return false;
    const auto *wb = static_cast<const uint8_t*>(w), *xb = static_cast<const uint8_t*>(x_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);
    for_columns(ncols, [&]<int NC>() {
        if (n_out != 2048) {
            switch (type) {
            case 12: in::launch<in::FmtK<false>, NC>(wb, xb, y, n_out, s); break;
            case 13: in::launch<in::FmtK<true>, NC>(wb, xb, y, n_out, s); break;
            default: in::launch<in::FmtIQ4XS, NC>(wb, xb, y, n_out, s); break;
            }
        } else if constexpr (NC > 1) {
            switch (type) {
            case 12: out::launch<out::KQ<false>, NC>(wb, xb, y, s); break;
            case 13: out::launch<out::KQ<true>, NC>(wb, xb, y, s); break;
            case 14: out::launch<out::Q6, NC>(wb, xb, y, s); break;
            default: out::launch<out::I4, NC>(wb, xb, y, s); break;
            }
        }
    });
    if (g_calls.fetch_add(1) == 0) std::fprintf(stderr, "strata: STRATA_DENSE_BIGBLK=1: the dense projections use the sm_86 large-block kernels\n");
    return true;
}
long long dense_bigblk_calls() { return bigblk::g_calls.load(); }
}  // namespace strata::kernels
#else   // another model shape, or HIP
namespace strata::kernels {
bool dense_bigblk_takes(int, int, int, int) { return false; }
bool dense_bigblk_mmvq(int, const void*, const void*, float*, int, int, void*) { return false; }
long long dense_bigblk_calls() { return 0; }
}  // namespace strata::kernels
#endif
