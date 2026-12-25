// Exact bound-and-recheck LM head screening for hy4flash_gguf (sm_86+).
// Clean-room MIT implementation.
//
// Mathematical invariant:
//   For every token m and every vocabulary row i in [0, V):
//     |true_dot(m, i) - screen_dot(m, i)| <= err_w[i] * x_norm[m] + kAbsEps = bound(m, i).
//   Therefore:
//     lb(m, i) = screen_dot(m, i) - bound(m, i) <= true_dot(m, i) <= screen_dot(m, i) + bound(m, i) = ub(m, i).
//   For exact greedy (K = 1):
//     thresh[m] = max_j lb(m, j) <= max_j true_dot(m, j).
//   For exact top-K (K > 1):
//     thresh[m] = T_K from 65536-bin ordered-float histogram over lb(m, *), with #{j : lb(m, j) >= T_K} >= K,
//     so T_K <= true_(K).
//   Every row with ub(m, i) >= thresh[m] is rechecked to 0-ULP exact true_dot(m, i) matching
//   own::bf16_gemv_cols (BF16) or own::mmvq (Q8_0 / Q6_K). Pruned rows hold ub(m, i) < thresh[m] <= true_(K).
//   If candidate count exceeds cand_cap or x contains non-finite values, a guarded full exact kernel
//   (zero host sync, CUDA Graph safe) computes all V rows to 0-ULP exactness.

#include "strata/hy4flash_gguf/head_screen.hpp"

#include "strata/hy4flash_gguf/own_decode.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>

namespace strata::hy4_flash::own {
namespace {

constexpr float kAbsEps = 1.0e-6f;
constexpr int kHistBins = 65536;
constexpr int kFallbackBlocks = 256;

// --------------------------------------------------------------------------- env parsing

int parse_env_int(const char* name, int def) {
    const char* v = std::getenv(name);
    if (!v || !*v) return def;
    char* end = nullptr;
    const long parsed = std::strtol(v, &end, 10);
    if (end == v) return def;
    return static_cast<int>(parsed);
}

// --------------------------------------------------------------------------- device helpers

__device__ __forceinline__ int dp4a_s8(int a, int b, int c) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
    return __dp4a(a, b, c);
#else
    int r = c;
    r += ((a << 24) >> 24) * ((b << 24) >> 24);
    r += ((a << 16) >> 24) * ((b << 16) >> 24);
    r += ((a << 8) >> 24) * ((b << 8) >> 24);
    r += (a >> 24) * (b >> 24);
    return r;
#endif
}

__device__ __forceinline__ unsigned ld_u16(const char* p) {
    return __ldg(reinterpret_cast<const unsigned short*>(p));
}
__device__ __forceinline__ unsigned ld_u32(const char* p) {
    return __ldg(reinterpret_cast<const unsigned*>(p));
}
__device__ __forceinline__ unsigned ld_u32_h(const char* p) {
    return ld_u16(p) | (ld_u16(p + 2) << 16);
}
__device__ __forceinline__ float ld_f32(const char* p) {
    return __ldg(reinterpret_cast<const float*>(p));
}
__device__ __forceinline__ int ld_i32(const char* p) {
    return __ldg(reinterpret_cast<const int*>(p));
}
__device__ __forceinline__ int4 ld_i32x4(const char* p) {
    return __ldg(reinterpret_cast<const int4*>(p));
}
__device__ __forceinline__ uint2 ld_u32x2(const char* p) {
    return __ldg(reinterpret_cast<const uint2*>(p));
}
__device__ __forceinline__ uint4 ld_u32x4(const char* p) {
    return __ldg(reinterpret_cast<const uint4*>(p));
}
__device__ __forceinline__ float4 ld_f32x4(const char* p) {
    return __ldg(reinterpret_cast<const float4*>(p));
}
__device__ __forceinline__ float h2f(unsigned bits) {
    return __half2float(__ushort_as_half(static_cast<unsigned short>(bits)));
}
__device__ __forceinline__ float bf16_to_f32(unsigned short bits) {
    return __uint_as_float(static_cast<unsigned>(bits) << 16);
}

// Ordered uint32 <-> float bijection (monotone for all finite floats).
__device__ __forceinline__ uint32_t float_to_ordered_u32(float f) {
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}
__device__ __forceinline__ float ordered_u32_to_float(uint32_t o) {
    const uint32_t u = (o & 0x80000000u) ? (o ^ 0x80000000u) : ~o;
    return __uint_as_float(u);
}

// Ordered int32 <-> float bijection for signed atomicMax.
__device__ __forceinline__ int float_to_ordered_i32(float f) {
    const int bits = __float_as_int(f);
    return (bits >= 0) ? bits : (bits ^ 0x7fffffff);
}
__device__ __forceinline__ float ordered_i32_to_float(int o) {
    const int bits = (o >= 0) ? o : (o ^ 0x7fffffff);
    return __int_as_float(bits);
}

// Convert four packed unsigned 6-bit values in [0..63] to four signed int8 in [-32..31].
__device__ __forceinline__ int bias32_bytes(unsigned x) {
    const unsigned mk = (~x) & 0x20202020u;
    return static_cast<int>((x & 0x1f1f1f1fu) | (mk * 7u));
}

// Convert four packed unsigned 4-bit values in [0..15] to four signed int8 in [-8..7].
__device__ __forceinline__ int bias8_bytes(unsigned x) {
    const unsigned mk = (~x) & 0x08080808u;
    return static_cast<int>((x & 0x07070707u) | (mk * 31u));
}

__device__ __forceinline__ float warp_butterfly_sum(float v) {
    v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 16));
    v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 8));
    v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 4));
    v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 2));
    v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return v;
}

__device__ __forceinline__ double warp_sum_f64(double v) {
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

__device__ __forceinline__ float warp_max_f32(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 16));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 8));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return v;
}

// Dequantize one element (row, col) from BF16, Q8_0, or Q6_K output.weight.
__device__ __forceinline__ float dequant_elem(int wtype, const unsigned char* w, int row, int col, int n_in) {
    if (wtype == kTypeBF16) {
        const auto* p = reinterpret_cast<const unsigned short*>(w) + (size_t) row * n_in + col;
        return bf16_to_f32(__ldg(p));
    }
    if (wtype == kTypeQ8_0) {
        const int nb = n_in / 32;
        const size_t blk = (size_t) row * nb + (col >> 5);
        const unsigned char* bp = w + blk * 34;
        const float d = h2f(ld_u16(reinterpret_cast<const char*>(bp)));
        const int q = static_cast<int>(static_cast<signed char>(__ldg(bp + 2 + (col & 31))));
        return d * static_cast<float>(q);
    }
    // kTypeQ6_K: 210 bytes per 256 elements (128 ql, 64 qh, 16 scales, 2 d)
    const int nsb = n_in / 256;
    const size_t sb = (size_t) row * nsb + (col >> 8);
    const unsigned char* bp = w + sb * 210;
    const int j = col & 255;
    const int n = j >> 7;
    const int m = j & 127;
    const int q = m >> 5;
    const int l = m & 31;
    const unsigned char ql_b = __ldg(bp + 64 * n + ((q & 1) ? 32 : 0) + l);
    const unsigned char qh_b = __ldg(bp + 128 + 32 * n + l);
    const int low4 = (q >= 2) ? (ql_b >> 4) : (ql_b & 0x0f);
    const int hi2 = (qh_b >> (2 * q)) & 0x03;
    const int qv = (low4 | (hi2 << 4)) - 32;
    const int is = 8 * n + 2 * q + (l >> 4);
    const int sc = static_cast<int>(static_cast<signed char>(__ldg(bp + 192 + is)));
    const float d = h2f(ld_u16(reinterpret_cast<const char*>(bp + 208)));
    return d * static_cast<float>(sc * qv);
}

// --------------------------------------------------------------------------- Index build kernels
// One block (256 threads = 8 warps) builds one row for Q8Row, or one warp per row for Q6Blk/Q4Blk.

// Build Q8Row: 1 warp per row; each row has n_in int8 bytes + row_scale + err_w + row_norm.
__global__ void build_q8row_k(int wtype, const unsigned char* w, int n_in, int n_out,
                              signed char* q8_out, float* scale_out, float* err_w_out, float* row_norm_out) {
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (row >= n_out) return;

    // Pass 1: find row max_abs and row ||w||_2^2 in FP64.
    float max_abs = 0.0f;
    double sum_w2 = 0.0;
    for (int col = lane; col < n_in; col += 32) {
        const float v = dequant_elem(wtype, w, row, col, n_in);
        max_abs = fmaxf(max_abs, fabsf(v));
        sum_w2 += static_cast<double>(v) * static_cast<double>(v);
    }
    max_abs = warp_max_f32(max_abs);
    sum_w2 = warp_sum_f64(sum_w2);

    const float sc = (max_abs > 0.0f) ? (max_abs / 127.0f) : 0.0f;
    const float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;

    // Pass 2: quantize row and compute exact FP64 residual ||w - w_hat||_2^2.
    signed char* dst = q8_out + (size_t) row * n_in;
    double sum_e2 = 0.0;
    for (int col = lane; col < n_in; col += 32) {
        const float v = dequant_elem(wtype, w, row, col, n_in);
        int q = __float2int_rn(v * inv_sc);
        q = max(-127, min(127, q));
        dst[col] = static_cast<signed char>(q);
        const double w_hat = static_cast<double>(sc) * static_cast<double>(q);
        const double diff = static_cast<double>(v) - w_hat;
        sum_e2 += diff * diff;
    }
    sum_e2 = warp_sum_f64(sum_e2);

    if (lane == 0) {
        const double rn = sqrt(sum_w2);
        const double en = sqrt(sum_e2);
        // Conservative IEEE-754 binary32 dot-product rounding margin for both screen & exact passes.
        const double fp_margin = 2.5 * static_cast<double>(n_in) * 6.0e-8 * rn;
        const double total_err = (en + fp_margin) * 1.0001;
        scale_out[row] = sc;
        row_norm_out[row] = static_cast<float>(rn * 1.00001);
        err_w_out[row] = static_cast<float>(total_err);
    }
}

// Q6Blk super-chunk layout (256 elements = 8 blocks of 32 = 208 bytes, 16-byte aligned):
//   [0..127]   ql: 8 blocks * 16 bytes (4 uint32 per block; low nibble = e[0..3], high nibble = e[4..7])
//   [128..191] qh: 8 blocks * 8 bytes (2 uint32 per block; 2 bits per element matching ql order)
//   [192..207] d : 8 half scales
constexpr size_t kQ6ChunkBytes = 208;

__global__ void build_q6blk_k(int wtype, const unsigned char* w, int n_in, int n_out,
                              unsigned char* out_buf, float* err_w_out, float* row_norm_out) {
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (row >= n_out) return;

    const int nchunks = n_in / 256;
    unsigned char* row_dst = out_buf + (size_t) row * nchunks * kQ6ChunkBytes;

    double sum_w2 = 0.0;
    double sum_e2 = 0.0;

    for (int ch = 0; ch < nchunks; ++ch) {
        unsigned char* cp = row_dst + (size_t) ch * kQ6ChunkBytes;
        for (int b = 0; b < 8; ++b) {
            const int col = ch * 256 + b * 32 + lane;
            const float v = dequant_elem(wtype, w, row, col, n_in);
            const float ma = warp_max_f32(fabsf(v));
            const __half dh = __float2half_rn((ma > 0.0f) ? (ma / 31.0f) : 0.0f);
            const float d = __half2float(dh);
            const float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;

            int q = __float2int_rn(v * inv_d);
            q = max(-31, min(31, q));
            const double diff = static_cast<double>(v) - static_cast<double>(d) * static_cast<double>(q);
            sum_w2 += static_cast<double>(v) * static_cast<double>(v);
            sum_e2 += diff * diff;

            const unsigned u6 = static_cast<unsigned>(q + 32); // in [1..63]
            // Gather 8 values (e0..e3 and e4..e7) into lanes 0, 8, 16, 24 to emit 4 uint32 ql + 2 uint32 qh.
            const unsigned u_lo = u6 & 0x0fu;
            const unsigned u_hi = (u6 >> 4) & 0x03u;
            const unsigned lo0 = u_lo;
            const unsigned lo1 = __shfl_down_sync(0xffffffffu, u_lo, 1);
            const unsigned lo2 = __shfl_down_sync(0xffffffffu, u_lo, 2);
            const unsigned lo3 = __shfl_down_sync(0xffffffffu, u_lo, 3);
            const unsigned lo4 = __shfl_down_sync(0xffffffffu, u_lo, 4);
            const unsigned lo5 = __shfl_down_sync(0xffffffffu, u_lo, 5);
            const unsigned lo6 = __shfl_down_sync(0xffffffffu, u_lo, 6);
            const unsigned lo7 = __shfl_down_sync(0xffffffffu, u_lo, 7);

            const unsigned hi0 = u_hi;
            const unsigned hi1 = __shfl_down_sync(0xffffffffu, u_hi, 1);
            const unsigned hi2 = __shfl_down_sync(0xffffffffu, u_hi, 2);
            const unsigned hi3 = __shfl_down_sync(0xffffffffu, u_hi, 3);
            const unsigned hi4 = __shfl_down_sync(0xffffffffu, u_hi, 4);
            const unsigned hi5 = __shfl_down_sync(0xffffffffu, u_hi, 5);
            const unsigned hi6 = __shfl_down_sync(0xffffffffu, u_hi, 6);
            const unsigned hi7 = __shfl_down_sync(0xffffffffu, u_hi, 7);

            const unsigned ql_w =
                (lo0 | (lo4 << 4)) |
                ((lo1 | (lo5 << 4)) << 8) |
                ((lo2 | (lo6 << 4)) << 16) |
                ((lo3 | (lo7 << 4)) << 24);
            const unsigned qh_half =
                (hi0 | (hi4 << 2)) |
                ((hi1 | (hi5 << 2)) << 8) |
                ((hi2 | (hi6 << 2)) << 16) |
                ((hi3 | (hi7 << 2)) << 24);

            const unsigned qh_next = __shfl_down_sync(0xffffffffu, qh_half, 8);
            if ((lane & 7) == 0) {
                const int widx = lane >> 3; // 0..3
                reinterpret_cast<unsigned*>(cp + b * 16)[widx] = ql_w;
            }
            if (lane == 0 || lane == 16) {
                const int hidx = lane >> 4; // 0..1
                reinterpret_cast<unsigned*>(cp + 128 + b * 8)[hidx] = qh_half | (qh_next << 4);
            }
            if (lane == 0) {
                reinterpret_cast<unsigned short*>(cp + 192)[b] = __half_as_ushort(dh);
            }
        }
    }

    sum_w2 = warp_sum_f64(sum_w2);
    sum_e2 = warp_sum_f64(sum_e2);
    if (lane == 0) {
        const double rn = sqrt(sum_w2);
        const double en = sqrt(sum_e2);
        const double fp_margin = 2.5 * static_cast<double>(n_in) * 6.0e-8 * rn;
        row_norm_out[row] = static_cast<float>(rn * 1.00001);
        err_w_out[row] = static_cast<float>((en + fp_margin) * 1.0001);
    }
}

// Q4Blk super-chunk layout (256 elements = 8 blocks of 32 = 144 bytes, 16-byte aligned):
//   [0..127]   q4: 8 blocks * 16 bytes (4 uint32 per block; low nibble = e[0..3]+8, high nibble = e[4..7]+8)
//   [128..143] d : 8 half scales
constexpr size_t kQ4ChunkBytes = 144;

__global__ void build_q4blk_k(int wtype, const unsigned char* w, int n_in, int n_out,
                              unsigned char* out_buf, float* err_w_out, float* row_norm_out) {
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (row >= n_out) return;

    const int nchunks = n_in / 256;
    unsigned char* row_dst = out_buf + (size_t) row * nchunks * kQ4ChunkBytes;

    double sum_w2 = 0.0;
    double sum_e2 = 0.0;

    for (int ch = 0; ch < nchunks; ++ch) {
        unsigned char* cp = row_dst + (size_t) ch * kQ4ChunkBytes;
        for (int b = 0; b < 8; ++b) {
            const int col = ch * 256 + b * 32 + lane;
            const float v = dequant_elem(wtype, w, row, col, n_in);
            const float ma = warp_max_f32(fabsf(v));
            const __half dh = __float2half_rn((ma > 0.0f) ? (ma / 7.0f) : 0.0f);
            const float d = __half2float(dh);
            const float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;

            int q = __float2int_rn(v * inv_d);
            q = max(-7, min(7, q));
            const double diff = static_cast<double>(v) - static_cast<double>(d) * static_cast<double>(q);
            sum_w2 += static_cast<double>(v) * static_cast<double>(v);
            sum_e2 += diff * diff;

            const unsigned u4 = static_cast<unsigned>(q + 8); // in [1..15]
            const unsigned lo0 = u4;
            const unsigned lo1 = __shfl_down_sync(0xffffffffu, u4, 1);
            const unsigned lo2 = __shfl_down_sync(0xffffffffu, u4, 2);
            const unsigned lo3 = __shfl_down_sync(0xffffffffu, u4, 3);
            const unsigned lo4 = __shfl_down_sync(0xffffffffu, u4, 4);
            const unsigned lo5 = __shfl_down_sync(0xffffffffu, u4, 5);
            const unsigned lo6 = __shfl_down_sync(0xffffffffu, u4, 6);
            const unsigned lo7 = __shfl_down_sync(0xffffffffu, u4, 7);

            const unsigned q4_w =
                (lo0 | (lo4 << 4)) |
                ((lo1 | (lo5 << 4)) << 8) |
                ((lo2 | (lo6 << 4)) << 16) |
                ((lo3 | (lo7 << 4)) << 24);

            if ((lane & 7) == 0) {
                reinterpret_cast<unsigned*>(cp + b * 16)[lane >> 3] = q4_w;
            }
            if (lane == 0) {
                reinterpret_cast<unsigned short*>(cp + 128)[b] = __half_as_ushort(dh);
            }
        }
    }

    sum_w2 = warp_sum_f64(sum_w2);
    sum_e2 = warp_sum_f64(sum_e2);
    if (lane == 0) {
        const double rn = sqrt(sum_w2);
        const double en = sqrt(sum_e2);
        const double fp_margin = 2.5 * static_cast<double>(n_in) * 6.0e-8 * rn;
        row_norm_out[row] = static_cast<float>(rn * 1.00001);
        err_w_out[row] = static_cast<float>((en + fp_margin) * 1.0001);
    }
}

// --------------------------------------------------------------------------- Stage 0: init + x_norm + BF16 Q8_1 staging

// Reset per-token state and compute conservative FP64 upper bounds on ||x_hat||_2 and ||x - x_hat||_2.
// For BF16, also quantizes x_f32 into Rule-E Q8_1 staging buffer (`bf16_act_q8`) so Stage 1 runs pure dp4a
// while Stage 3 exact recheck still uses exact FP32 x_f32 (0-ULP exact). Zero host sync.
__global__ void stage0_prep_k(int wtype, const float* x_f32, const char* act_q8, char* bf16_act_q8,
                              size_t act_col_stride, int n_in, int n_tok,
                              float* d_x_norm, float* d_dx_norm, int* d_thresh_bits, int* d_cand_count,
                              int* d_overflow, uint64_t* d_stat_calls) {
    const int m = blockIdx.x;
    if (m >= n_tok) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int nwarps = blockDim.x >> 5;

    __shared__ double smem_xh[8];
    __shared__ double smem_dx[8];
    __shared__ int s_nonfin;
    if (tid == 0) s_nonfin = 0;
    __syncthreads();

    double sum_xh2 = 0.0;
    double sum_dx2 = 0.0;
    int nonfin = 0;
    const int nb = n_in / 32;

    if (wtype == kTypeBF16) {
        const float* xm = x_f32 + (size_t) m * n_in;
        char* dst = bf16_act_q8 + (size_t) m * act_col_stride;
        signed char* dst_q = reinterpret_cast<signed char*>(dst);
        float* dst_d = reinterpret_cast<float*>(dst + n_in);
        for (int b = warp; b < nb; b += nwarps) {
            const float v = __ldg(xm + b * 32 + lane);
            if (!isfinite(v)) nonfin = 1;
            const float ma = warp_max_f32(fabsf(v));
            const float d = (ma > 0.0f && isfinite(ma)) ? (ma / 127.0f) : 0.0f;
            const float inv_d = (d > 0.0f) ? (127.0f / ma) : 0.0f;
            int q = __float2int_rn(v * inv_d);
            q = max(-127, min(127, q));
            dst_q[b * 32 + lane] = static_cast<signed char>(q);
            if (lane == 0) dst_d[b] = d;
            const double xh = static_cast<double>(d) * static_cast<double>(q);
            const double dx = static_cast<double>(v) - xh;
            sum_xh2 += xh * xh;
            sum_dx2 += dx * dx;
        }
    } else {
        // Compute exact ||x_hat||_2^2 from Rule-E decode activation image (q + d); dx_norm == 0.
        const char* xc = act_q8 + (size_t) m * act_col_stride;
        for (int b = tid; b < nb; b += blockDim.x) {
            const float da = ld_f32(xc + n_in + 4 * b);
            if (!isfinite(da)) nonfin = 1;
            const int4 a0 = ld_i32x4(xc + 32 * (size_t) b);
            const int4 a1 = ld_i32x4(xc + 32 * (size_t) b + 16);
            int sq = 0;
            sq = dp4a_s8(a0.x, a0.x, sq);
            sq = dp4a_s8(a0.y, a0.y, sq);
            sq = dp4a_s8(a0.z, a0.z, sq);
            sq = dp4a_s8(a0.w, a0.w, sq);
            sq = dp4a_s8(a1.x, a1.x, sq);
            sq = dp4a_s8(a1.y, a1.y, sq);
            sq = dp4a_s8(a1.z, a1.z, sq);
            sq = dp4a_s8(a1.w, a1.w, sq);
            const double dd = static_cast<double>(da);
            sum_xh2 += dd * dd * static_cast<double>(sq);
        }
    }

    if (nonfin) atomicOr(&s_nonfin, 1);
    sum_xh2 = warp_sum_f64(sum_xh2);
    sum_dx2 = warp_sum_f64(sum_dx2);
    if (lane == 0) {
        smem_xh[warp] = sum_xh2;
        smem_dx[warp] = sum_dx2;
    }
    __syncthreads();

    if (tid == 0) {
        double tot_xh = 0.0;
        double tot_dx = 0.0;
        for (int w = 0; w < nwarps; ++w) {
            tot_xh += smem_xh[w];
            tot_dx += smem_dx[w];
        }
        const bool bad = (s_nonfin != 0) || !isfinite(tot_xh) || !isfinite(tot_dx);
        d_x_norm[m] = bad ? 0.0f : static_cast<float>(sqrt(tot_xh) * 1.00001);
        d_dx_norm[m] = (bad || wtype != kTypeBF16) ? 0.0f : static_cast<float>(sqrt(tot_dx) * 1.0001);
        d_thresh_bits[m] = float_to_ordered_i32(-INFINITY);
        d_cand_count[m] = 0;
        d_overflow[m] = bad ? 1 : 0;
        if (d_stat_calls && m == 0) atomicAdd(reinterpret_cast<unsigned long long*>(d_stat_calls),
                                              static_cast<unsigned long long>(n_tok));
    }
}

// --------------------------------------------------------------------------- Stage 1: Unified dp4a Screening passes
// Shared warp-end finalize for all 3 modes (both K=1 greedy and K>1 histogram).

template <int NC, bool HIST>
__device__ __forceinline__ void screen_finalize_warp(
    const float (&s_dot)[NC], int row, int n_out, int n_tok,
    float ew, float rn, const float* d_x_norm, const float* d_dx_norm,
    float* logits_out, float* d_lb, uint32_t* d_hist,
    int* d_thresh_bits, int* d_overflow,
    float (&s_block_max)[4][NC], int warp_id, int lane) {
    if (lane == 0) {
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            if (j < n_tok) {
                const float sd = s_dot[j];
                const float dx_term = __fmaf_rn(rn, __ldg(d_dx_norm + j), kAbsEps);
                const float bnd = __fmaf_rn(ew, __ldg(d_x_norm + j), dx_term);
                const float lb = sd - bnd;
                const float ub = sd + bnd;
                logits_out[(size_t) j * n_out + row] = ub;
                if (!isfinite(lb) || !isfinite(ub)) {
                    atomicExch(d_overflow + j, 1);
                } else if constexpr (HIST) {
                    d_lb[(size_t) j * n_out + row] = lb;
                    const uint32_t bin = float_to_ordered_u32(lb) >> 16;
                    atomicAdd(d_hist + (size_t) j * kHistBins + bin, 1u);
                } else {
                    s_block_max[warp_id][j] = lb;
                }
            }
        }
    }
}

template <int NC>
__device__ __forceinline__ void flush_block_max_lb(
    float (&s_block_max)[4][NC], int n_tok, int active_warps, int* d_thresh_bits) {
    __syncthreads();
    if (threadIdx.x < n_tok) {
        const int j = threadIdx.x;
        float mx = s_block_max[0][j];
        for (int w = 1; w < active_warps; ++w) mx = fmaxf(mx, s_block_max[w][j]);
        if (isfinite(mx)) atomicMax(d_thresh_bits + j, float_to_ordered_i32(mx));
    }
}

// --- Mode 1: Q8Row screening (1.00 B/elem; 1 lane = 1 full 32-elem block, 8 dp4a / 1 FMA) ---
template <int NC, bool HIST, int Rows = 1>
__global__ void __launch_bounds__(128) screen_q8row_dp4a_k(
    const signed char* __restrict__ q8, const float* __restrict__ row_scale,
    const float* __restrict__ err_w, const float* __restrict__ row_norm,
    const char* __restrict__ act_q8, size_t act_col_stride,
    const float* __restrict__ d_x_norm, const float* __restrict__ d_dx_norm,
    float* __restrict__ logits_out, float* __restrict__ d_lb, uint32_t* __restrict__ d_hist,
    int* __restrict__ d_thresh_bits, int* __restrict__ d_overflow,
    int n_in, int n_out, int n_tok) {
    const int lane = threadIdx.x & 31;
    const int warp_id = threadIdx.x >> 5;
    const int row0 = blockIdx.x * 4 * Rows;
    const int row = row0 + warp_id;

    __shared__ float s_block_max[Rows][4][NC];
    if constexpr (!HIST) {
        if (lane == 0) {
#pragma unroll
            for (int r = 0; r < Rows; ++r)
#pragma unroll
                for (int j = 0; j < NC; ++j) s_block_max[r][warp_id][j] = -INFINITY;
        }
    }

    if (row < n_out) {
        const char* wr = reinterpret_cast<const char*>(q8 + (size_t) row * n_in);
        const int nb = n_in / 32;
        // Paired dispatch requires a whole eight-row tile. Reuse the
        // activation block for two vocabulary rows, each shared over NC.
        float acc[Rows][NC] = {};
        for (int b = lane; b < nb; b += 32) {
            int4 lo[Rows], hi[Rows];
#pragma unroll
            for (int r = 0; r < Rows; ++r) {
                const char* p = wr + size_t(4 * r) * n_in + 32 * size_t(b);
                lo[r] = ld_i32x4(p);
                hi[r] = ld_i32x4(p + 16);
            }
#pragma unroll
            for (int j = 0; j < NC; ++j) {
                if (j < n_tok) {
                    const char* xc = act_q8 + (size_t) j * act_col_stride;
                    const float da = ld_f32(xc + n_in + 4 * b);
                    const int4 a0 = ld_i32x4(xc + 32 * (size_t) b);
                    const int4 a1 = ld_i32x4(xc + 32 * (size_t) b + 16);
#pragma unroll
                    for (int r = 0; r < Rows; ++r) {
                        const int4 w0 = lo[r], w1 = hi[r];
                        int s = dp4a_s8(w0.x, a0.x, 0);
                        s = dp4a_s8(w0.y, a0.y, s);
                        s = dp4a_s8(w0.z, a0.z, s);
                        s = dp4a_s8(w0.w, a0.w, s);
                        s = dp4a_s8(w1.x, a1.x, s);
                        s = dp4a_s8(w1.y, a1.y, s);
                        s = dp4a_s8(w1.z, a1.z, s);
                        s = dp4a_s8(w1.w, a1.w, s);
                        acc[r][j] = __fmaf_rn(static_cast<float>(s), da, acc[r][j]);
                    }
                }
            }
        }

#pragma unroll
        for (int r = 0; r < Rows; ++r) {
            const int vocab = row + 4 * r;
            const float sc = __ldg(row_scale + vocab);
            const float ew = __ldg(err_w + vocab);
            const float rn = __ldg(row_norm + vocab);
            float s_dot[NC];
#pragma unroll
            for (int j = 0; j < NC; ++j) {
                s_dot[j] = (j < n_tok) ? (warp_butterfly_sum(acc[r][j]) * sc) : 0.0f;
            }
            screen_finalize_warp<NC, HIST>(s_dot, vocab, n_out, n_tok, ew, rn, d_x_norm, d_dx_norm,
                                           logits_out, d_lb, d_hist, d_thresh_bits, d_overflow,
                                           s_block_max[r], warp_id, lane);
        }
    }

    if constexpr (!HIST) {
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
            const int active = min(4, max(0, n_out - row0 - 4 * r));
            if (active > 0) flush_block_max_lb<NC>(s_block_max[r], n_tok, active, d_thresh_bits);
        }
    }
}

// --- Mode 2: Q6Blk screening (208 B per 256 elems; 1 lane = 1 full 32-elem block, 8 dp4a / 1 FMA) ---
template <int NC, bool HIST>
__global__ void __launch_bounds__(128) screen_q6blk_dp4a_k(
    const unsigned char* __restrict__ q6,
    const float* __restrict__ err_w, const float* __restrict__ row_norm,
    const char* __restrict__ act_q8, size_t act_col_stride,
    const float* __restrict__ d_x_norm, const float* __restrict__ d_dx_norm,
    float* __restrict__ logits_out, float* __restrict__ d_lb, uint32_t* __restrict__ d_hist,
    int* __restrict__ d_thresh_bits, int* __restrict__ d_overflow,
    int n_in, int n_out, int n_tok) {
    const int lane = threadIdx.x & 31;
    const int warp_id = threadIdx.x >> 5;
    const int row0 = blockIdx.x * 4;
    const int row = row0 + warp_id;

    __shared__ float s_block_max[4][NC];
    if constexpr (!HIST) {
        if (lane == 0) {
#pragma unroll
            for (int j = 0; j < NC; ++j) s_block_max[warp_id][j] = -INFINITY;
        }
    }

    if (row < n_out) {
        const int nchunks = n_in / 256;
        const char* wr = reinterpret_cast<const char*>(q6 + (size_t) row * nchunks * kQ6ChunkBytes);
        const int ch_off = lane >> 3; // 0..3 (4 chunks in parallel per warp)
        const int b = lane & 7;       // 0..7 (8 coalesced 16B blocks = 128B per quarter-warp)
        float acc[NC];
#pragma unroll
        for (int j = 0; j < NC; ++j) acc[j] = 0.0f;

        for (int ch0 = 0; ch0 < nchunks; ch0 += 4) {
            const int ch = ch0 + ch_off;
            if (ch < nchunks) {
                const char* cp = wr + (size_t) ch * kQ6ChunkBytes;
                const uint4 ql = ld_u32x4(cp + b * 16);
                const uint2 qh = ld_u32x2(cp + 128 + b * 8);
                const float d = h2f(ld_u16(cp + 192 + b * 2));
                const int v0 = bias32_bytes((ql.x & 0x0f0f0f0fu) | ((qh.x & 0x03030303u) << 4));
                const int v1 = bias32_bytes(((ql.x >> 4) & 0x0f0f0f0fu) | (((qh.x >> 2) & 0x03030303u) << 4));
                const int v2 = bias32_bytes((ql.y & 0x0f0f0f0fu) | (((qh.x >> 4) & 0x03030303u) << 4));
                const int v3 = bias32_bytes(((ql.y >> 4) & 0x0f0f0f0fu) | (((qh.x >> 6) & 0x03030303u) << 4));
                const int v4 = bias32_bytes((ql.z & 0x0f0f0f0fu) | ((qh.y & 0x03030303u) << 4));
                const int v5 = bias32_bytes(((ql.z >> 4) & 0x0f0f0f0fu) | (((qh.y >> 2) & 0x03030303u) << 4));
                const int v6 = bias32_bytes((ql.w & 0x0f0f0f0fu) | (((qh.y >> 4) & 0x03030303u) << 4));
                const int v7 = bias32_bytes(((ql.w >> 4) & 0x0f0f0f0fu) | (((qh.y >> 6) & 0x03030303u) << 4));
                const int blk = ch * 8 + b;
                const size_t qoff = 32 * (size_t) blk;
#pragma unroll
                for (int j = 0; j < NC; ++j) {
                    if (j < n_tok) {
                        const char* xc = act_q8 + (size_t) j * act_col_stride;
                        const float da = ld_f32(xc + n_in + 4 * blk);
                        const int4 a0 = ld_i32x4(xc + qoff);
                        const int4 a1 = ld_i32x4(xc + qoff + 16);
                        int s = dp4a_s8(v0, a0.x, 0);
                        s = dp4a_s8(v1, a0.y, s);
                        s = dp4a_s8(v2, a0.z, s);
                        s = dp4a_s8(v3, a0.w, s);
                        s = dp4a_s8(v4, a1.x, s);
                        s = dp4a_s8(v5, a1.y, s);
                        s = dp4a_s8(v6, a1.z, s);
                        s = dp4a_s8(v7, a1.w, s);
                        acc[j] = __fmaf_rn(static_cast<float>(s), __fmul_rn(d, da), acc[j]);
                    }
                }
            }
        }

        const float ew = __ldg(err_w + row);
        const float rn = __ldg(row_norm + row);
        float s_dot[NC];
#pragma unroll
        for (int j = 0; j < NC; ++j) s_dot[j] = (j < n_tok) ? warp_butterfly_sum(acc[j]) : 0.0f;
        screen_finalize_warp<NC, HIST>(s_dot, row, n_out, n_tok, ew, rn, d_x_norm, d_dx_norm,
                                       logits_out, d_lb, d_hist, d_thresh_bits, d_overflow,
                                       s_block_max, warp_id, lane);
    }

    if constexpr (!HIST) {
        const int active = min(4, max(0, n_out - row0));
        if (active > 0) flush_block_max_lb<NC>(s_block_max, n_tok, active, d_thresh_bits);
    }
}

// --- Mode 4: Q4Blk screening (144 B per 256 elems; 1 lane = 1 full 32-elem block, 8 dp4a / 1 FMA) ---
template <int NC, bool HIST>
__global__ void __launch_bounds__(128) screen_q4blk_dp4a_k(
    const unsigned char* __restrict__ q4,
    const float* __restrict__ err_w, const float* __restrict__ row_norm,
    const char* __restrict__ act_q8, size_t act_col_stride,
    const float* __restrict__ d_x_norm, const float* __restrict__ d_dx_norm,
    float* __restrict__ logits_out, float* __restrict__ d_lb, uint32_t* __restrict__ d_hist,
    int* __restrict__ d_thresh_bits, int* __restrict__ d_overflow,
    int n_in, int n_out, int n_tok) {
    const int lane = threadIdx.x & 31;
    const int warp_id = threadIdx.x >> 5;
    const int row0 = blockIdx.x * 4;
    const int row = row0 + warp_id;

    __shared__ float s_block_max[4][NC];
    if constexpr (!HIST) {
        if (lane == 0) {
#pragma unroll
            for (int j = 0; j < NC; ++j) s_block_max[warp_id][j] = -INFINITY;
        }
    }

    if (row < n_out) {
        const int nchunks = n_in / 256;
        const char* wr = reinterpret_cast<const char*>(q4 + (size_t) row * nchunks * kQ4ChunkBytes);
        const int ch_off = lane >> 3; // 0..3
        const int b = lane & 7;       // 0..7 (8 coalesced 16B blocks = 128B per quarter-warp)
        float acc[NC];
#pragma unroll
        for (int j = 0; j < NC; ++j) acc[j] = 0.0f;

        for (int ch0 = 0; ch0 < nchunks; ch0 += 4) {
            const int ch = ch0 + ch_off;
            if (ch < nchunks) {
                const char* cp = wr + (size_t) ch * kQ4ChunkBytes;
                const uint4 qw = ld_u32x4(cp + b * 16);
                const float d = h2f(ld_u16(cp + 128 + b * 2));
                const int v0 = bias8_bytes(qw.x & 0x0f0f0f0fu);
                const int v1 = bias8_bytes((qw.x >> 4) & 0x0f0f0f0fu);
                const int v2 = bias8_bytes(qw.y & 0x0f0f0f0fu);
                const int v3 = bias8_bytes((qw.y >> 4) & 0x0f0f0f0fu);
                const int v4 = bias8_bytes(qw.z & 0x0f0f0f0fu);
                const int v5 = bias8_bytes((qw.z >> 4) & 0x0f0f0f0fu);
                const int v6 = bias8_bytes(qw.w & 0x0f0f0f0fu);
                const int v7 = bias8_bytes((qw.w >> 4) & 0x0f0f0f0fu);
                const int blk = ch * 8 + b;
                const size_t qoff = 32 * (size_t) blk;
#pragma unroll
                for (int j = 0; j < NC; ++j) {
                    if (j < n_tok) {
                        const char* xc = act_q8 + (size_t) j * act_col_stride;
                        const float da = ld_f32(xc + n_in + 4 * blk);
                        const int4 a0 = ld_i32x4(xc + qoff);
                        const int4 a1 = ld_i32x4(xc + qoff + 16);
                        int s = dp4a_s8(v0, a0.x, 0);
                        s = dp4a_s8(v1, a0.y, s);
                        s = dp4a_s8(v2, a0.z, s);
                        s = dp4a_s8(v3, a0.w, s);
                        s = dp4a_s8(v4, a1.x, s);
                        s = dp4a_s8(v5, a1.y, s);
                        s = dp4a_s8(v6, a1.z, s);
                        s = dp4a_s8(v7, a1.w, s);
                        acc[j] = __fmaf_rn(static_cast<float>(s), __fmul_rn(d, da), acc[j]);
                    }
                }
            }
        }

        const float ew = __ldg(err_w + row);
        const float rn = __ldg(row_norm + row);
        float s_dot[NC];
#pragma unroll
        for (int j = 0; j < NC; ++j) s_dot[j] = (j < n_tok) ? warp_butterfly_sum(acc[j]) : 0.0f;
        screen_finalize_warp<NC, HIST>(s_dot, row, n_out, n_tok, ew, rn, d_x_norm, d_dx_norm,
                                       logits_out, d_lb, d_hist, d_thresh_bits, d_overflow,
                                       s_block_max, warp_id, lane);
    }

    if constexpr (!HIST) {
        const int active = min(4, max(0, n_out - row0));
        if (active > 0) flush_block_max_lb<NC>(s_block_max, n_tok, active, d_thresh_bits);
    }
}

// --------------------------------------------------------------------------- Stage 1b: Threshold extraction

// Greedy K=1: convert atomicMax ordered int32 to float threshold.
__global__ void thresh_from_max_k(const int* d_thresh_bits, float* d_thresh, int n_tok) {
    const int m = threadIdx.x;
    if (m < n_tok) d_thresh[m] = ordered_i32_to_float(d_thresh_bits[m]);
}

// Exact top-K (K > 1): reverse scan over 65536 histogram bins per token (1 block = 256 threads per token).
__global__ void thresh_from_hist_k(uint32_t* d_hist, float* d_thresh, int* d_overflow, int top_k, int n_tok) {
    const int m = blockIdx.x;
    if (m >= n_tok) return;
    const int tid = threadIdx.x;

    // 256 chunks of 256 bins each = 65536 bins.
    uint32_t* hist = d_hist + (size_t) m * kHistBins;
    __shared__ uint32_t chunk_sum[256];

    // Sum chunk (255 - tid) in parallel (tid=0 owns highest bins [65280..65535]).
    const int ch = 255 - tid;
    const int base = ch * 256;
    uint32_t s = 0;
    for (int i = 0; i < 256; ++i) s += hist[base + i];
    chunk_sum[tid] = s;
    __syncthreads();

    if (tid == 0) {
        if (d_overflow[m]) {
            d_thresh[m] = -INFINITY;
        } else {
            uint32_t acc = 0;
            int found_bin = 0;
            for (int c = 0; c < 256; ++c) {
                if (acc + chunk_sum[c] >= static_cast<uint32_t>(top_k)) {
                    const int b_hi = (255 - c) * 256 + 255;
                    const int b_lo = (255 - c) * 256;
                    for (int b = b_hi; b >= b_lo; --b) {
                        acc += hist[b];
                        if (acc >= static_cast<uint32_t>(top_k)) {
                            found_bin = b;
                            break;
                        }
                    }
                    break;
                }
                acc += chunk_sum[c];
            }
            d_thresh[m] = ordered_u32_to_float(static_cast<uint32_t>(found_bin) << 16);
        }
    }
    __syncthreads();
    // Self-reset histogram to 0 for CUDA Graph replay without extra cudaMemsetAsync.
    for (int i = 0; i < 256; ++i) hist[base + i] = 0u;
}

// --------------------------------------------------------------------------- Stage 2: Candidate filter

__global__ void __launch_bounds__(256) filter_cands_k(
    const float* __restrict__ logits_ub, const float* __restrict__ d_thresh,
    int* __restrict__ d_cand_count, int* __restrict__ d_overflow, int* __restrict__ d_cand_rows,
    int n_out, int cand_cap, int n_tok) {
    const int m = blockIdx.y;
    if (m >= n_tok) return;
    if (d_overflow[m]) return;

    const int row = blockIdx.x * 256 + threadIdx.x;
    const float thresh = d_thresh[m];
    bool keep = false;
    if (row < n_out) {
        const float ub = __ldg(logits_ub + (size_t) m * n_out + row);
        keep = !(ub < thresh); // keeps ub >= thresh and NaN (defensive)
    }

    const unsigned mask = __ballot_sync(0xffffffffu, keep);
    if (!mask) return;

    const int lane = threadIdx.x & 31;
    const int n_keep = __popc(mask);
    int base = 0;
    if (lane == 0) base = atomicAdd(d_cand_count + m, n_keep);
    base = __shfl_sync(0xffffffffu, base, 0);

    if (keep) {
        const int pos = base + __popc(mask & ((1u << lane) - 1u));
        if (pos < cand_cap) {
            d_cand_rows[(size_t) m * cand_cap + pos] = row;
        } else {
            atomicExch(d_overflow + m, 1);
        }
    }
}

// --------------------------------------------------------------------------- Stage 3 & 4: Exact 0-ULP recheck
// Exact warp dot-product functions matching own::bf16_gemv_cols and own::mmvq bit-for-bit.

__device__ __forceinline__ float exact_dot_bf16_warp(
    const unsigned short* __restrict__ w, const float* __restrict__ x, int row, int n_in, int lane) {
    const unsigned short* wr = w + (size_t) row * n_in;
    const bool vec_w = ((n_in & 7) == 0) && ((reinterpret_cast<std::uintptr_t>(wr) & 15u) == 0);
    const bool vec_x = ((n_in & 7) == 0) && ((reinterpret_cast<std::uintptr_t>(x) & 15u) == 0);
    float acc = 0.0f;
    for (int c = lane; c * 8 < n_in; c += 32) {
        unsigned short wv[8];
        if (vec_w) {
            const uint4 t = __ldg(reinterpret_cast<const uint4*>(wr) + c);
            wv[0] = (unsigned short) t.x; wv[1] = (unsigned short) (t.x >> 16);
            wv[2] = (unsigned short) t.y; wv[3] = (unsigned short) (t.y >> 16);
            wv[4] = (unsigned short) t.z; wv[5] = (unsigned short) (t.z >> 16);
            wv[6] = (unsigned short) t.w; wv[7] = (unsigned short) (t.w >> 16);
        } else {
#pragma unroll
            for (int t = 0; t < 8; ++t) wv[t] = (c * 8 + t < n_in) ? __ldg(wr + c * 8 + t) : (unsigned short) 0;
        }
        float xr[8];
        if (vec_x) {
            const float4* xp = reinterpret_cast<const float4*>(x + c * 8);
            const float4 a = __ldg(xp), b = __ldg(xp + 1);
            xr[0] = a.x; xr[1] = a.y; xr[2] = a.z; xr[3] = a.w;
            xr[4] = b.x; xr[5] = b.y; xr[6] = b.z; xr[7] = b.w;
        } else {
#pragma unroll
            for (int t = 0; t < 8; ++t) xr[t] = (c * 8 + t < n_in) ? __ldg(x + c * 8 + t) : 0.0f;
        }
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            const float wf = bf16_to_f32(wv[t]);
            if (vec_w || c * 8 + t < n_in) acc = __fmaf_rn(xr[t], wf, acc);
        }
    }
    return warp_butterfly_sum(acc);
}

__device__ __forceinline__ float exact_dot_q8_0_warp(
    const char* __restrict__ w, const char* __restrict__ xc, int row, int n_in, int lane) {
    const int nb = n_in / 32;
    const char* wr = w + (size_t) row * nb * 34;
    const int part = lane & 1;
    const int bl = lane >> 1;
    float acc = 0.0f;
    for (int b0 = 0; b0 < nb; b0 += 16) {
        const int b = b0 + bl;
        if (b < nb) {
            const char* wp = wr + 34 * b;
            const float dw = h2f(ld_u16(wp));
            const char* a = wp + 2 + 16 * part;
            const std::uintptr_t ua = reinterpret_cast<std::uintptr_t>(a);
            const char* base = reinterpret_cast<const char*>(ua & ~static_cast<std::uintptr_t>(3));
            const unsigned sh = static_cast<unsigned>(ua & 2u) * 8u;
            const unsigned w0 = ld_u32(base), w1 = ld_u32(base + 4), w2 = ld_u32(base + 8), w3 = ld_u32(base + 12);
            const unsigned tl = ld_u16(a + 14);
            const unsigned v0 = __funnelshift_r(w0, w1, sh);
            const unsigned v1 = __funnelshift_r(w1, w2, sh);
            const unsigned v2 = __funnelshift_r(w2, w3, sh);
            const unsigned v3 = __funnelshift_r(w3, tl, sh);
            const float da = ld_f32(xc + n_in + 4 * b);
            const int4 av = ld_i32x4(xc + 32 * (size_t) b + 16 * part);
            int s = dp4a_s8(static_cast<int>(v0), av.x, 0);
            s = dp4a_s8(static_cast<int>(v1), av.y, s);
            s = dp4a_s8(static_cast<int>(v2), av.z, s);
            s = dp4a_s8(static_cast<int>(v3), av.w, s);
            acc = __fmaf_rn(static_cast<float>(s), __fmul_rn(dw, da), acc);
        }
    }
    return warp_butterfly_sum(acc);
}

__device__ __forceinline__ float exact_dot_q6_k_warp(
    const char* __restrict__ w, const char* __restrict__ xc, int row, int n_in, int lane) {
    const int nsb = n_in / 256;
    const char* wr = w + (size_t) row * nsb * 210;
    const int h = lane >> 4;
    const int u = lane & 15;
    const int n = u >> 3;
    const int up = u & 7;
    const int sub = up >> 2;
    float acc = 0.0f;
    for (int it = 0; 2 * it < nsb; ++it) {
        const int sb = 2 * it + h;
        if (sb < nsb) {
            const char* p = wr + 210 * sb;
            const unsigned qla = ld_u32_h(p + 64 * n + 4 * up);
            const unsigned qlb = ld_u32_h(p + 64 * n + 32 + 4 * up);
            const unsigned qh = ld_u32_h(p + 128 + 32 * n + 4 * up);
            const float d = h2f(ld_u16(p + 208));
            int qv[4], sc[4];
            qv[0] = bias32_bytes((qla & 0x0f0f0f0fu) | ((qh & 0x03030303u) << 4));
            qv[1] = bias32_bytes((qlb & 0x0f0f0f0fu) | (((qh >> 2) & 0x03030303u) << 4));
            qv[2] = bias32_bytes(((qla >> 4) & 0x0f0f0f0fu) | (((qh >> 4) & 0x03030303u) << 4));
            qv[3] = bias32_bytes(((qlb >> 4) & 0x0f0f0f0fu) | (((qh >> 6) & 0x03030303u) << 4));
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                sc[r] = static_cast<int>(static_cast<signed char>(
                    __ldg(reinterpret_cast<const unsigned char*>(p + 192 + 8 * n + 2 * r + sub))));
            }
            const size_t blk = 8 * (size_t) sb + 4 * n;
            const float4 da = ld_f32x4(xc + n_in + 4 * blk);
            const float dav[4] = {da.x, da.y, da.z, da.w};
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int aq = ld_i32(xc + 32 * (blk + r) + 4 * up);
                const int isum = dp4a_s8(qv[r], aq, 0);
                acc = __fmaf_rn(static_cast<float>(sc[r] * isum), __fmul_rn(d, dav[r]), acc);
            }
        }
    }
    return warp_butterfly_sum(acc);
}

// Stage 3: recheck only surviving candidates (0-ULP exact).
__global__ void __launch_bounds__(128) recheck_cands_k(
    int wtype, const void* __restrict__ weight,
    const float* __restrict__ x_f32, const char* __restrict__ act_q8, size_t act_col_stride,
    const int* __restrict__ d_cand_count, const int* __restrict__ d_overflow, const int* __restrict__ d_cand_rows,
    float* __restrict__ logits_out, uint64_t* d_stat_cands,
    int n_in, int n_out, int cand_cap, int n_tok) {
    const int m = blockIdx.y;
    if (m >= n_tok) return;

    const int lane = threadIdx.x & 31;
    const int warp_global = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int total_warps = gridDim.x * 4;

    if (d_overflow[m]) return;
    const int cnt = d_cand_count[m];
    if (d_stat_cands && warp_global == 0 && lane == 0) {
        atomicAdd(reinterpret_cast<unsigned long long*>(d_stat_cands), static_cast<unsigned long long>(cnt));
    }

    const int* crows = d_cand_rows + (size_t) m * cand_cap;
    const float* xm = x_f32 ? (x_f32 + (size_t) m * n_in) : nullptr;
    const char* xc = act_q8 ? (act_q8 + (size_t) m * act_col_stride) : nullptr;
    float* ym = logits_out + (size_t) m * n_out;

    for (int c = warp_global; c < cnt; c += total_warps) {
        const int row = crows[c];
        float v = 0.0f;
        if (wtype == kTypeBF16) {
            v = exact_dot_bf16_warp(reinterpret_cast<const unsigned short*>(weight), xm, row, n_in, lane);
        } else if (wtype == kTypeQ8_0) {
            v = exact_dot_q8_0_warp(reinterpret_cast<const char*>(weight), xc, row, n_in, lane);
        } else {
            v = exact_dot_q6_k_warp(reinterpret_cast<const char*>(weight), xc, row, n_in, lane);
        }
        if (lane == 0) ym[row] = v;
    }
}

// Stage 4: guarded exact fallback (256 blocks per token -> < 2 us no-op when overflow == 0).
__global__ void __launch_bounds__(128) fallback_exact_k(
    int wtype, const void* __restrict__ weight,
    const float* __restrict__ x_f32, const char* __restrict__ act_q8, size_t act_col_stride,
    const int* __restrict__ d_overflow, float* __restrict__ logits_out, uint64_t* d_stat_fallbacks,
    int n_in, int n_out, int n_tok) {
    const int m = blockIdx.y;
    if (m >= n_tok) return;
    if (!d_overflow[m]) return;

    const int lane = threadIdx.x & 31;
    const int warp_global = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int total_warps = gridDim.x * 4;

    if (d_stat_fallbacks && warp_global == 0 && lane == 0) {
        atomicAdd(reinterpret_cast<unsigned long long*>(d_stat_fallbacks), 1ull);
    }

    const float* xm = x_f32 ? (x_f32 + (size_t) m * n_in) : nullptr;
    const char* xc = act_q8 ? (act_q8 + (size_t) m * act_col_stride) : nullptr;
    float* ym = logits_out + (size_t) m * n_out;

    for (int row = warp_global; row < n_out; row += total_warps) {
        float v = 0.0f;
        if (wtype == kTypeBF16) {
            v = exact_dot_bf16_warp(reinterpret_cast<const unsigned short*>(weight), xm, row, n_in, lane);
        } else if (wtype == kTypeQ8_0) {
            v = exact_dot_q8_0_warp(reinterpret_cast<const char*>(weight), xc, row, n_in, lane);
        } else {
            v = exact_dot_q6_k_warp(reinterpret_cast<const char*>(weight), xc, row, n_in, lane);
        }
        if (lane == 0) ym[row] = v;
    }
}

// Dispatch Stage 1 across (mode, NC, HIST) using unified dp4a kernels for BF16/Q8_0/Q6_K.
template <int NC, bool HIST>
void launch_stage1(const HeadScreenIndex& idx, const char* screen_act_q8, size_t act_col_stride,
                   float* logits_out, int n_tok, cudaStream_t s) {
    const unsigned grid = static_cast<unsigned>((idx.n_out + 3) / 4);
    if (idx.mode == HeadScreenMode::Q8Row) {
        const auto* q8 = reinterpret_cast<const signed char*>(idx.screen_data);
        static const bool pair = [] {
            const char* v = std::getenv("STRATA_HY41_PAIRED_SCREEN");
            return v && std::atoi(v) != 0;
        }();
        const bool paired = NC == 8 && n_tok == 8 && idx.n_out % 8 == 0 && pair;
        const auto screen = paired ? screen_q8row_dp4a_k<NC, HIST, 2> : screen_q8row_dp4a_k<NC, HIST>;
        screen<<<paired ? grid / 2 : grid, 128, 0, s>>>(
            q8, idx.row_scale, idx.err_w, idx.row_norm, screen_act_q8, act_col_stride,
            idx.d_x_norm, idx.d_dx_norm, logits_out, idx.d_lb, idx.d_hist, idx.d_thresh_bits,
            idx.d_overflow, idx.n_in, idx.n_out, n_tok);
    } else if (idx.mode == HeadScreenMode::Q6Blk) {
        const auto* q6 = reinterpret_cast<const unsigned char*>(idx.screen_data);
        screen_q6blk_dp4a_k<NC, HIST><<<grid, 128, 0, s>>>(
            q6, idx.err_w, idx.row_norm, screen_act_q8, act_col_stride,
            idx.d_x_norm, idx.d_dx_norm, logits_out, idx.d_lb, idx.d_hist, idx.d_thresh_bits,
            idx.d_overflow, idx.n_in, idx.n_out, n_tok);
    } else {
        const auto* q4 = reinterpret_cast<const unsigned char*>(idx.screen_data);
        screen_q4blk_dp4a_k<NC, HIST><<<grid, 128, 0, s>>>(
            q4, idx.err_w, idx.row_norm, screen_act_q8, act_col_stride,
            idx.d_x_norm, idx.d_dx_norm, logits_out, idx.d_lb, idx.d_hist, idx.d_thresh_bits,
            idx.d_overflow, idx.n_in, idx.n_out, n_tok);
    }
}

template <bool HIST>
void launch_stage1_nc(const HeadScreenIndex& idx, const char* screen_act_q8, size_t act_col_stride,
                      float* logits_out, int n_tok, cudaStream_t s) {
    if (n_tok == 1) launch_stage1<1, HIST>(idx, screen_act_q8, act_col_stride, logits_out, n_tok, s);
    else if (n_tok == 2) launch_stage1<2, HIST>(idx, screen_act_q8, act_col_stride, logits_out, n_tok, s);
    else if (n_tok <= 4) launch_stage1<4, HIST>(idx, screen_act_q8, act_col_stride, logits_out, n_tok, s);
    else launch_stage1<8, HIST>(idx, screen_act_q8, act_col_stride, logits_out, n_tok, s);
}

bool cuda_alloc(void** p, size_t bytes, std::string& error) {
    const cudaError_t e = cudaMalloc(p, bytes);
    if (e != cudaSuccess) {
        error = std::string("head_screen cudaMalloc(") + std::to_string(bytes) + "): " + cudaGetErrorString(e);
        return false;
    }
    return true;
}

}  // namespace

// --------------------------------------------------------------------------- Public API

HeadScreenMode head_screen_env_mode() {
    const int v = parse_env_int("STRATA_HY4_FLASH_HEAD_SCREEN", 0);
    if (v == 1) return HeadScreenMode::Q8Row;
    if (v == 2) return HeadScreenMode::Q6Blk;
    if (v == 4) return HeadScreenMode::Q4Blk;
    return HeadScreenMode::Off;
}

int head_screen_env_topk() {
    const int k = parse_env_int("STRATA_HY4_FLASH_HEAD_SCREEN_TOPK", 1);
    return k < 1 ? 1 : k;
}

int head_screen_env_cap() {
    const int c = parse_env_int("STRATA_HY4_FLASH_HEAD_SCREEN_CAP", 2048);
    return c < 64 ? 64 : c;
}

bool head_screen_env_stats() {
    return parse_env_int("STRATA_HY4_FLASH_HEAD_SCREEN_STATS", 0) != 0;
}

HeadScreenIndex::~HeadScreenIndex() { release(); }

HeadScreenIndex::HeadScreenIndex(HeadScreenIndex&& other) noexcept {
    *this = std::move(other);
}

HeadScreenIndex& HeadScreenIndex::operator=(HeadScreenIndex&& other) noexcept {
    if (this == &other) return *this;
    release();
    mode = other.mode;
    weight_type = other.weight_type;
    weight_ptr = other.weight_ptr;
    n_in = other.n_in;
    n_out = other.n_out;
    max_tokens = other.max_tokens;
    cand_cap = other.cand_cap;
    screen_data = other.screen_data; other.screen_data = nullptr;
    screen_bytes = other.screen_bytes; other.screen_bytes = 0;
    row_scale = other.row_scale; other.row_scale = nullptr;
    err_w = other.err_w; other.err_w = nullptr;
    row_norm = other.row_norm; other.row_norm = nullptr;
    d_bf16_act_q8 = other.d_bf16_act_q8; other.d_bf16_act_q8 = nullptr;
    d_x_norm = other.d_x_norm; other.d_x_norm = nullptr;
    d_dx_norm = other.d_dx_norm; other.d_dx_norm = nullptr;
    d_thresh = other.d_thresh; other.d_thresh = nullptr;
    d_thresh_bits = other.d_thresh_bits; other.d_thresh_bits = nullptr;
    d_cand_count = other.d_cand_count; other.d_cand_count = nullptr;
    d_overflow = other.d_overflow; other.d_overflow = nullptr;
    d_cand_rows = other.d_cand_rows; other.d_cand_rows = nullptr;
    d_hist = other.d_hist; other.d_hist = nullptr;
    d_lb = other.d_lb; other.d_lb = nullptr;
    d_stat_calls = other.d_stat_calls; other.d_stat_calls = nullptr;
    d_stat_cands = other.d_stat_cands; other.d_stat_cands = nullptr;
    d_stat_fallbacks = other.d_stat_fallbacks; other.d_stat_fallbacks = nullptr;
    return *this;
}

void HeadScreenIndex::release() {
    if (d_stat_calls && head_screen_env_stats()) {
        uint64_t calls = 0, cands = 0, fb = 0;
        if (cudaMemcpy(&calls, d_stat_calls, sizeof(uint64_t), cudaMemcpyDeviceToHost) == cudaSuccess && calls > 0) {
            cudaMemcpy(&cands, d_stat_cands, sizeof(uint64_t), cudaMemcpyDeviceToHost);
            cudaMemcpy(&fb, d_stat_fallbacks, sizeof(uint64_t), cudaMemcpyDeviceToHost);
            std::fprintf(stderr,
                         "[head_screen] mode=%d wtype=%d shape=[%dx%d] bytes=%.1fMiB calls=%llu avg_cands=%.2f fallbacks=%llu\n",
                         static_cast<int>(mode), weight_type, n_out, n_in,
                         static_cast<double>(screen_bytes) / (1024.0 * 1024.0),
                         static_cast<unsigned long long>(calls),
                         static_cast<double>(cands) / static_cast<double>(calls),
                         static_cast<unsigned long long>(fb));
        }
    }
    auto freep = [](auto*& p) {
        if (p) { cudaFree(p); p = nullptr; }
    };
    freep(screen_data);
    freep(row_scale);
    freep(err_w);
    freep(row_norm);
    freep(d_bf16_act_q8);
    freep(d_x_norm);
    freep(d_dx_norm);
    freep(d_thresh);
    freep(d_thresh_bits);
    freep(d_cand_count);
    freep(d_overflow);
    freep(d_cand_rows);
    freep(d_hist);
    freep(d_lb);
    freep(d_stat_calls);
    freep(d_stat_cands);
    freep(d_stat_fallbacks);
    screen_bytes = 0;
    mode = HeadScreenMode::Off;
    weight_ptr = nullptr;
}

bool head_screen_build(HeadScreenIndex& idx, HeadScreenMode mode, int weight_type, const void* weight_dev,
                       int n_in, int n_out, int max_tokens, int cand_cap, bool alloc_topk_hist, void* stream,
                       std::string& error) {
    idx.release();
    if (mode == HeadScreenMode::Off) return true;
    const bool ok_type = (weight_type == kTypeBF16 || weight_type == kTypeQ8_0 || weight_type == kTypeQ6_K);
    if (!ok_type || weight_dev == nullptr || n_in < 32 || n_out < 1 || max_tokens < 1 || max_tokens > 8) {
        error = "head_screen_build: unsupported weight type or geometry";
        return false;
    }
    if ((mode == HeadScreenMode::Q8Row && (n_in % 32) != 0) ||
        ((mode == HeadScreenMode::Q6Blk || mode == HeadScreenMode::Q4Blk) && (n_in % 256) != 0) ||
        (weight_type == kTypeQ6_K && (n_in % 256) != 0)) {
        error = "head_screen_build: n_in alignment incompatible with selected screen/weight mode";
        return false;
    }

    size_t sbytes = 0;
    if (mode == HeadScreenMode::Q8Row) sbytes = (size_t) n_out * n_in;
    else if (mode == HeadScreenMode::Q6Blk) sbytes = (size_t) n_out * (n_in / 256) * kQ6ChunkBytes;
    else sbytes = (size_t) n_out * (n_in / 256) * kQ4ChunkBytes;

    if (!cuda_alloc(&idx.screen_data, sbytes, error)) { idx.release(); return false; }
    if (mode == HeadScreenMode::Q8Row) {
        if (!cuda_alloc(reinterpret_cast<void**>(&idx.row_scale), (size_t) n_out * sizeof(float), error)) {
            idx.release(); return false;
        }
    }
    if (weight_type == kTypeBF16) {
        const size_t bf16_act_bytes = own::act_size(n_in, 1) * static_cast<size_t>(max_tokens);
        if (!cuda_alloc(&idx.d_bf16_act_q8, bf16_act_bytes, error)) {
            idx.release(); return false;
        }
    }
    if (!cuda_alloc(reinterpret_cast<void**>(&idx.err_w), (size_t) n_out * sizeof(float), error) ||
        !cuda_alloc(reinterpret_cast<void**>(&idx.row_norm), (size_t) n_out * sizeof(float), error) ||
        !cuda_alloc(reinterpret_cast<void**>(&idx.d_x_norm), (size_t) max_tokens * sizeof(float), error) ||
        !cuda_alloc(reinterpret_cast<void**>(&idx.d_dx_norm), (size_t) max_tokens * sizeof(float), error) ||
        !cuda_alloc(reinterpret_cast<void**>(&idx.d_thresh), (size_t) max_tokens * sizeof(float), error) ||
        !cuda_alloc(reinterpret_cast<void**>(&idx.d_thresh_bits), (size_t) max_tokens * sizeof(int), error) ||
        !cuda_alloc(reinterpret_cast<void**>(&idx.d_cand_count), (size_t) max_tokens * sizeof(int), error) ||
        !cuda_alloc(reinterpret_cast<void**>(&idx.d_overflow), (size_t) max_tokens * sizeof(int), error) ||
        !cuda_alloc(reinterpret_cast<void**>(&idx.d_cand_rows), (size_t) max_tokens * cand_cap * sizeof(int), error) ||
        !cuda_alloc(reinterpret_cast<void**>(&idx.d_stat_calls), sizeof(uint64_t), error) ||
        !cuda_alloc(reinterpret_cast<void**>(&idx.d_stat_cands), sizeof(uint64_t), error) ||
        !cuda_alloc(reinterpret_cast<void**>(&idx.d_stat_fallbacks), sizeof(uint64_t), error)) {
        idx.release();
        return false;
    }

    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    cudaMemsetAsync(idx.d_stat_calls, 0, sizeof(uint64_t), s);
    cudaMemsetAsync(idx.d_stat_cands, 0, sizeof(uint64_t), s);
    cudaMemsetAsync(idx.d_stat_fallbacks, 0, sizeof(uint64_t), s);
    cudaMemsetAsync(idx.d_dx_norm, 0, (size_t) max_tokens * sizeof(float), s);

    if (alloc_topk_hist) {
        if (!cuda_alloc(reinterpret_cast<void**>(&idx.d_hist), (size_t) max_tokens * kHistBins * sizeof(uint32_t), error) ||
            !cuda_alloc(reinterpret_cast<void**>(&idx.d_lb), (size_t) max_tokens * n_out * sizeof(float), error)) {
            idx.release();
            return false;
        }
        cudaMemsetAsync(idx.d_hist, 0, (size_t) max_tokens * kHistBins * sizeof(uint32_t), s);
    }

    const unsigned grid = static_cast<unsigned>((n_out + 3) / 4);
    const auto* wbytes = reinterpret_cast<const unsigned char*>(weight_dev);
    if (mode == HeadScreenMode::Q8Row) {
        build_q8row_k<<<grid, 128, 0, s>>>(
            weight_type, wbytes, n_in, n_out,
            reinterpret_cast<signed char*>(idx.screen_data), idx.row_scale, idx.err_w, idx.row_norm);
    } else if (mode == HeadScreenMode::Q6Blk) {
        build_q6blk_k<<<grid, 128, 0, s>>>(
            weight_type, wbytes, n_in, n_out,
            reinterpret_cast<unsigned char*>(idx.screen_data), idx.err_w, idx.row_norm);
    } else {
        build_q4blk_k<<<grid, 128, 0, s>>>(
            weight_type, wbytes, n_in, n_out,
            reinterpret_cast<unsigned char*>(idx.screen_data), idx.err_w, idx.row_norm);
    }

    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        error = std::string("head_screen_build launch failed: ") + cudaGetErrorString(e);
        idx.release();
        return false;
    }

    idx.mode = mode;
    idx.weight_type = weight_type;
    idx.weight_ptr = weight_dev;
    idx.n_in = n_in;
    idx.n_out = n_out;
    idx.max_tokens = max_tokens;
    idx.cand_cap = cand_cap;
    idx.screen_bytes = sbytes;
    return true;
}

bool head_screen_run(const HeadScreenIndex& idx, const float* x_f32, const void* act_q8, float* logits_out,
                     int n_tok, int top_k, void* stream) {
    if (idx.mode == HeadScreenMode::Off || idx.screen_data == nullptr || logits_out == nullptr ||
        n_tok < 1 || n_tok > idx.max_tokens || top_k < 1) {
        return false;
    }
    if (idx.weight_type == kTypeBF16 && x_f32 == nullptr) return false;
    if (idx.weight_type != kTypeBF16 && act_q8 == nullptr) return false;
    const bool use_hist = (top_k > 1);
    if (use_hist && (idx.d_hist == nullptr || idx.d_lb == nullptr)) return false;

    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    const char* aq = reinterpret_cast<const char*>(act_q8);
    char* bf16_aq = reinterpret_cast<char*>(idx.d_bf16_act_q8);
    const size_t col_stride = own::act_size(idx.n_in, 1);
    const char* screen_aq = (idx.weight_type == kTypeBF16) ? bf16_aq : aq;

    // Stage 0: compute exact FP64 x_norm/dx_norm (+ Q8_1 staging for BF16) and reset per-token flags.
    stage0_prep_k<<<static_cast<unsigned>(n_tok), 256, 0, s>>>(
        idx.weight_type, x_f32, aq, bf16_aq, col_stride, idx.n_in, n_tok,
        idx.d_x_norm, idx.d_dx_norm, idx.d_thresh_bits, idx.d_cand_count, idx.d_overflow, idx.d_stat_calls);

    // Stage 1: unified dp4a compact screening GEMV + upper-bound write + max(lb) or histogram.
    if (use_hist) {
        launch_stage1_nc<true>(idx, screen_aq, col_stride, logits_out, n_tok, s);
        thresh_from_hist_k<<<static_cast<unsigned>(n_tok), 256, 0, s>>>(
            idx.d_hist, idx.d_thresh, idx.d_overflow, top_k, n_tok);
    } else {
        launch_stage1_nc<false>(idx, screen_aq, col_stride, logits_out, n_tok, s);
        thresh_from_max_k<<<1, 32, 0, s>>>(idx.d_thresh_bits, idx.d_thresh, n_tok);
    }

    // Stage 2: device-side candidate filtering (ub >= thresh).
    const dim3 fgrid(static_cast<unsigned>((idx.n_out + 255) / 256), static_cast<unsigned>(n_tok));
    filter_cands_k<<<fgrid, 256, 0, s>>>(
        logits_out, idx.d_thresh, idx.d_cand_count, idx.d_overflow, idx.d_cand_rows,
        idx.n_out, idx.cand_cap, n_tok);

    // Stage 3: exact 0-ULP recheck on surviving candidates only.
    const unsigned rblocks = static_cast<unsigned>(idx.cand_cap < 1024 ? ((idx.cand_cap + 3) / 4) : 256);
    const dim3 rgrid(rblocks, static_cast<unsigned>(n_tok));
    recheck_cands_k<<<rgrid, 128, 0, s>>>(
        idx.weight_type, idx.weight_ptr, x_f32, aq, col_stride,
        idx.d_cand_count, idx.d_overflow, idx.d_cand_rows, logits_out, idx.d_stat_cands,
        idx.n_in, idx.n_out, idx.cand_cap, n_tok);

    // Stage 4: guarded exact fallback (< 2 us no-op when overflow == 0; 0-ULP exact on overflow).
    const dim3 fbgrid(static_cast<unsigned>(kFallbackBlocks), static_cast<unsigned>(n_tok));
    fallback_exact_k<<<fbgrid, 128, 0, s>>>(
        idx.weight_type, idx.weight_ptr, x_f32, aq, col_stride,
        idx.d_overflow, logits_out, idx.d_stat_fallbacks, idx.n_in, idx.n_out, n_tok);

    return true;
}

HeadScreenStats head_screen_read_stats(const HeadScreenIndex& idx, void* stream) {
    HeadScreenStats out{};
    if (!idx.d_stat_calls) return out;
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    cudaMemcpyAsync(&out.calls, idx.d_stat_calls, sizeof(uint64_t), cudaMemcpyDeviceToHost, s);
    cudaMemcpyAsync(&out.candidates, idx.d_stat_cands, sizeof(uint64_t), cudaMemcpyDeviceToHost, s);
    cudaMemcpyAsync(&out.fallbacks, idx.d_stat_fallbacks, sizeof(uint64_t), cudaMemcpyDeviceToHost, s);
    cudaStreamSynchronize(s);
    return out;
}

}  // namespace strata::hy4_flash::own
