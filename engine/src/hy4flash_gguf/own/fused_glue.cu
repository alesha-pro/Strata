// Fused glue kernels for the Hy4-Flash GGUF engine (clean-room MIT).
// Every kernel preserves 0-ULP bit-exact parity with its unfused sequence:
//   - rms_norm_quantize_act         == rms_norm_block + quantize_act
//   - hc_reduce_rms_quantize_act    == reduce_streams_gated + rms_norm_weighted_wide + quantize_act
//   - hc_post_flat_rms_quantize_act == hc_post + hc_flat_rms + quantize_act
//   - sigmoid_gate_quantize_act     == sigmoid_gate_k + quantize_act

#include "strata/hy4flash_gguf/own.hpp"

#include "strata/hy4flash_gguf/own_decode.hpp"
#include "own/act_quant.cuh"

#include <cuda_runtime.h>

#include <cstdlib>
#include <mutex>
#include <stdexcept>
#include <string>

namespace strata::hy4_flash::own {
namespace {

constexpr int kSmemOptInBytes = 65536;

int threads_for(std::int64_t cols) { return cols <= 256 ? 64 : cols <= 2048 ? 256 : 512; }

int parse_env_flag(const char* name) {
    const char* v = std::getenv(name);
    if (!v || !*v) return 0;
    return std::atoi(v) != 0 ? 1 : 0;
}

template <class Kernel>
bool ensure_dynamic_smem(Kernel k, std::size_t need_bytes) {
    if (need_bytes <= 45056) return true;
    static std::once_flag once;
    static int max_optin = 49152;
    std::call_once(once, [] {
        int dev = 0;
        if (cudaGetDevice(&dev) == cudaSuccess) {
            int attr = 0;
            if (cudaDeviceGetAttribute(&attr, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) == cudaSuccess &&
                attr > max_optin) {
                max_optin = attr;
            }
        }
    });
    if (need_bytes + 512 > static_cast<std::size_t>(max_optin)) return false;
    const int req = static_cast<int>(need_bytes < kSmemOptInBytes ? kSmemOptInBytes : need_bytes);
    cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, req);
    return cudaGetLastError() == cudaSuccess;
}

__device__ __forceinline__ float rms_reduce_inv(float acc, long long cols, float eps, float* warp_sum) {
    acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, 16));
    acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, 8));
    acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, 4));
    acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, 2));
    acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, 1));
    if ((threadIdx.x & 31) == 0) warp_sum[threadIdx.x >> 5] = acc;
    __syncthreads();
    float total = 0.0f;
    for (int i = 0; i < static_cast<int>(blockDim.x >> 5); ++i) total = __fadd_rn(total, warp_sum[i]);
    const float mean = __fdiv_rn(total, static_cast<float>(cols));
    return __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(mean, eps)));
}

// All call sites cover rows in whole warps. Each lane owns one value
// of a 32-element block. Keep the scale and sum identical to store_dec_block.
__device__ __forceinline__ void store_q8_lane(char* out, int width, size_t dsz, int col, float v) {
    float peak = fmaxf(0.f, fabsf(v));
#if __CUDA_ARCH__ >= 800
    // Nonnegative floats sort in the same order as unsigned integers.
    peak = __uint_as_float(__reduce_max_sync(0xffffffffu, __float_as_uint(peak)));
#else
#pragma unroll
    for (int m = 16; m; m >>= 1) peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, m));
#endif
    const bool live = peak >= kActFlush;
    const float id = live ? __fdiv_rn(127.f, peak) : 0.f;
    const int q = int(fminf(127.f, fmaxf(-127.f, round_half_away_dev(__fmul_rn(v, id)))));
    out[col] = static_cast<char>(q);
#if __CUDA_ARCH__ >= 800
    const int sum = __reduce_add_sync(0xffffffffu, q);
#else
    int sum = q;
#pragma unroll
    for (int m = 16; m; m >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, m);
#endif
    if (!(col & 31)) {
        const float step = live ? __fdiv_rn(peak, 127.f) : 0.f;
        reinterpret_cast<float*>(out + width)[col / 32] = step;
        reinterpret_cast<float*>(out + width + dsz)[col / 32] = __fmul_rn(step, float(sum));
    }
}

// --------------------------------------------------------------------------- 1. RMSNorm + Q8_1

__global__ void rms_norm_quantize_k(const float* __restrict__ x, const float* __restrict__ w,
                                    float* out_f32, char* __restrict__ out_q8,
                                    long long cols, float eps, size_t row_bytes, size_t dsz) {
    extern __shared__ float s_buf[];
    __shared__ float warp_sum[32];

    const long long r = blockIdx.x;
    const float* xr = x + r * cols;
    float* orow = out_f32 ? (out_f32 + r * cols) : nullptr;

    float acc = 0.0f;
    for (long long c = threadIdx.x; c < cols; c += blockDim.x) {
        const float v = xr[c];
        s_buf[c] = v;
        acc = __fmaf_rn(v, v, acc);
    }
    const float inv = rms_reduce_inv(acc, cols, eps, warp_sum);

    for (long long c = threadIdx.x; c < cols; c += blockDim.x) {
        float v = __fmul_rn(s_buf[c], inv);
        if (w != nullptr) v = __fmul_rn(v, w[c]);
        if (orow != nullptr) orow[c] = v;
        store_q8_lane(out_q8 + r * row_bytes, int(cols), dsz, int(c), v);
    }
}

// --------------------------------------------------------------------------- 2. HC Reduce + RMSNorm + Q8_1

__global__ void hc_reduce_rms_quantize_k(const float* __restrict__ x, const float* __restrict__ mixes,
                                         const float* __restrict__ scale, const float* __restrict__ base,
                                         const float* __restrict__ norm_w,
                                         int hidden, int hc, int n_out, float rms_eps, float hc_eps, float magnitude,
                                         float* __restrict__ post, float* __restrict__ reduced_out,
                                         char* __restrict__ q8_out, int nb, size_t row_bytes, size_t dsz) {
    extern __shared__ float s_buf[];
    __shared__ float warp_sum[32];
    __shared__ float s_pre[16];

    const int t = static_cast<int>(blockIdx.x);
    const float* mcol = mixes + static_cast<long long>(t) * n_out;
    if (threadIdx.x < static_cast<unsigned>(hc)) {
        const int ih = static_cast<int>(threadIdx.x);
        const float p = __fadd_rn(__fmul_rn(mcol[ih], scale[0]), base[ih]);
        s_pre[ih] = __fdividef(1.f, 1.f + __expf(-p)) + hc_eps;
        if (post != nullptr) {
            const float q = __fadd_rn(__fmul_rn(mcol[hc + ih], scale[1]), base[hc + ih]);
            post[t * hc + ih] = __fdividef(1.f, 1.f + __expf(-q)) * magnitude + hc_eps;
        }
    }
    __syncthreads();

    const float* xtok = x + static_cast<long long>(t) * hidden * hc;
    float acc = 0.0f;
    for (int d = static_cast<int>(threadIdx.x); d < hidden; d += static_cast<int>(blockDim.x)) {
        float rval = 0.f;
        for (int ih = 0; ih < hc; ++ih) rval += xtok[static_cast<long long>(ih) * hidden + d] * s_pre[ih];
        s_buf[d] = rval;
        acc = __fmaf_rn(rval, rval, acc);
    }
    const float inv = rms_reduce_inv(acc, hidden, rms_eps, warp_sum);

    float* rdst = reduced_out ? (reduced_out + static_cast<long long>(t) * hidden) : nullptr;
    for (int d = static_cast<int>(threadIdx.x); d < hidden; d += static_cast<int>(blockDim.x)) {
        float v = __fmul_rn(s_buf[d], inv);
        if (norm_w != nullptr) v = __fmul_rn(v, norm_w[d]);
        s_buf[d] = v;
        if (rdst != nullptr) rdst[d] = v;
    }
    __syncthreads();

    for (int b = static_cast<int>(threadIdx.x); b < nb; b += static_cast<int>(blockDim.x)) {
        float v[32];
        load32<true>(s_buf + 32 * b, v);
        store_dec_block(q8_out, static_cast<long long>(t) * nb + b, nb, hidden, row_bytes, dsz, v);
    }
}

// --------------------------------------------------------------------------- 3. HC Post + Flat RMSNorm + Q8_1

// Exactly 512 threads own one stream. Accumulate the whole projection
// from the original row, even for rank > 1. No scratch in global memory.
__device__ __forceinline__ void project(float (&x)[6], Cvec cv, float* partial) {
    float delta[6] = {};
    const int i = threadIdx.x;
    for (int r = 0; r < cv.rank; ++r) {
        float dot = 0.f, u[6];
#pragma unroll
        for (int j = 0; j < 6; ++j) {
            u[j] = cv.basis[r * 3072 + j * 512 + i];
            dot = __fmaf_rn(x[j], u[j], dot);
        }
#pragma unroll
        for (int m = 16; m; m >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, m);
        if (!(i & 31)) partial[i >> 5] = dot;
        __syncthreads();
        dot = (i & 31) < 16 ? partial[i & 31] : 0.f;
#pragma unroll
        for (int m = 16; m; m >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, m);
        __syncthreads();
#pragma unroll
        for (int j = 0; j < 6; ++j) delta[j] = __fmaf_rn(dot, u[j], delta[j]);
    }
#pragma unroll
    for (int j = 0; j < 6; ++j) x[j] = __fmaf_rn(-cv.scale, delta[j], x[j]);
}

__global__ __launch_bounds__(512) void post_project_k(const float* y, const float* x, const float* post,
                                                       float* dst, Cvec cv) {
    __shared__ float partial[16];
    int h = blockIdx.x, i = threadIdx.x;
    float v[6];
#pragma unroll
    for (int j = 0; j < 6; ++j) {
        int d = i + 512 * j;
        v[j] = x[h * 3072 + d] + y[(h / 4) * 3072 + d] * post[h];
    }
    project(v, cv, partial);
#pragma unroll
    for (int j = 0; j < 6; ++j) dst[h * 3072 + i + 512 * j] = v[j];
}

template<bool Project>
__global__ void hc_post_flat_rms_quantize_k(const float* __restrict__ y, const float* __restrict__ residual,
                                            const float* __restrict__ post, int hidden, int hc, float rms_eps,
                                            float* state_out, float* __restrict__ norm_out,
                                            char* __restrict__ q8_out, int nb, size_t row_bytes, size_t dsz, Cvec cv) {
    extern __shared__ float s_buf[];
    __shared__ float warp_sum[32];
    __shared__ float s_post[16];

    const int t = static_cast<int>(blockIdx.x);
    if (threadIdx.x < static_cast<unsigned>(hc)) {
        s_post[threadIdx.x] = post[t * hc + static_cast<int>(threadIdx.x)];
    }
    __syncthreads();

    const int hc_width = hidden * hc;
    const float* ytok = y + static_cast<long long>(t) * hidden;
    const float* rtok = residual + static_cast<long long>(t) * hc_width;
    float* stok = state_out + static_cast<long long>(t) * hc_width;
    float* ntok = norm_out ? (norm_out + static_cast<long long>(t) * hc_width) : nullptr;

    float acc = 0.0f;
    if constexpr (Project) {
        for (int h = 0; h < 4; ++h) {
            float v[6];
#pragma unroll
            for (int j = 0; j < 6; ++j) {
                int d = threadIdx.x + 512 * j;
                v[j] = rtok[h * 3072 + d] + ytok[d] * s_post[h];
            }
            project(v, cv, warp_sum);
#pragma unroll
            for (int j = 0; j < 6; ++j) {
                int c = h * 3072 + threadIdx.x + j * 512;
                stok[c] = s_buf[c] = v[j];
                acc = __fmaf_rn(v[j], v[j], acc);
            }
        }
    } else for (int c = static_cast<int>(threadIdx.x); c < hc_width; c += static_cast<int>(blockDim.x)) {
        const int d = c % hidden;
        const int ih = c / hidden;
        const float val = rtok[c] + ytok[d] * s_post[ih];
        stok[c] = val;
        s_buf[c] = val;
        acc = __fmaf_rn(val, val, acc);
    }
    const float inv = rms_reduce_inv(acc, hc_width, rms_eps, warp_sum);

    for (int c = static_cast<int>(threadIdx.x); c < hc_width; c += static_cast<int>(blockDim.x)) {
        const float nv = __fmul_rn(s_buf[c], inv);
        s_buf[c] = nv;
        if (ntok != nullptr) ntok[c] = nv;
    }
    __syncthreads();

    for (int b = static_cast<int>(threadIdx.x); b < nb; b += static_cast<int>(blockDim.x)) {
        float v[32];
        load32<true>(s_buf + 32 * b, v);
        store_dec_block(q8_out, static_cast<long long>(t) * nb + b, nb, hc_width, row_bytes, dsz, v);
    }
}

// --------------------------------------------------------------------------- 4. Sigmoid Gate + Q8_1

__global__ void __launch_bounds__(256) sigmoid_gate_quantize_k(
    float* __restrict__ attn_kqv, const float* __restrict__ gate, char* __restrict__ q8_out,
    int width, int row_blocks, size_t row_bytes, size_t dsz) {
    const int token = blockIdx.x / row_blocks;
    const int col = (blockIdx.x % row_blocks) * blockDim.x + threadIdx.x;
    if (col >= width) return;
    const size_t i = size_t(token) * width + col;
    const float gated = attn_kqv[i] * __fdividef(1.f, 1.f + __expf(-gate[i]));
    attn_kqv[i] = gated;
    store_q8_lane(q8_out + token * row_bytes, width, dsz, col, gated);
}

// One CTA owns a token through both normalizations. Keep the unnormalized
// streams in registers. The first layer and Engram boundaries start with
// an existing state, so they skip the residual update and input post gates.
// The two half-CTAs emulate independent 256-thread f32_matvec_k trees.
template<bool Update, int Mixes = 8, bool Project = false>
__global__ __launch_bounds__(512) void hc_transition_k(
        const float* y, const float* residual, float* post, const float* fn,
        const float* scale, const float* base, const float* weight,
        float eps, float gate_eps, float magnitude, float* state, float* norm,
        float* mixes, float* reduced, char* q8, size_t pitch,
        const float* output_norm, const float* shared_expert, Cvec cv) {
    constexpr int D = 3072, N = 4 * D, dots = Mixes / 2;
    extern __shared__ float buf[];
    __shared__ float sums[16], part[Mixes][8], gate[4];
    const int t = blockIdx.x, i = threadIdx.x;
    const int row = t * N;
    float update[6];
    if constexpr (Update) {
        if (i < 4) gate[i] = post[4 * t + i];
        __syncthreads();
        // Match the 512-lane output RMS tree before the residual update.
        float energy = 0.f;
#pragma unroll
        for (int j = 0; j < 6; ++j) {
            int at = t * D + i + 512 * j;
            float u = y[at];
            if (shared_expert) u = __fadd_rn(u, shared_expert[at]);
            update[j] = u;
            if (output_norm) energy = __fmaf_rn(u, u, energy);
        }
        if (output_norm) {
            const float gain = rms_reduce_inv(energy, D, eps, sums);
#pragma unroll
            for (int j = 0; j < 6; ++j)
                update[j] = __fmul_rn(__fmul_rn(update[j], gain), output_norm[i + j * 512]);
            __syncthreads(); // all warps have consumed sums before its next use
        }
    }
    float raw[4][6];
    float acc = 0.f;
#pragma unroll
    for (int h = 0; h < 4; ++h) {
#pragma unroll
        for (int j = 0; j < 6; ++j) {
            const int d = i + 512 * j, c = row + h * D + d;
            float v = residual[c];
            if constexpr (Update) {
                v += update[j] * gate[h];
                if constexpr (!Project) state[c] = v;
            }
            raw[h][j] = v;
            if constexpr (!Project) acc = __fmaf_rn(v, v, acc);
        }
        if constexpr (Project) {
            project(raw[h], cv, sums);
#pragma unroll
            for (int j = 0; j < 6; ++j) {
                state[row + h * D + i + 512 * j] = raw[h][j];
                acc = __fmaf_rn(raw[h][j], raw[h][j], acc);
            }
        }
    }
    const float inv = rms_reduce_inv(acc, N, eps, sums);
#pragma unroll
    for (int h = 0; h < 4; ++h) {
#pragma unroll
        for (int j = 0; j < 6; ++j) {
            const int c = i + 512 * j + h * D;
            norm[row + c] = buf[c] = __fmul_rn(raw[h][j], inv);
        }
    }
    __syncthreads();
    const int group = i / 256, thread = i % 256;
    float dot[dots] = {};
#pragma unroll 4
    for (int j = thread; j < N / 2; j += 256) {
        const float2 x = reinterpret_cast<const float2*>(buf)[j];
#pragma unroll
        for (int a = 0; a < dots; ++a) {
            const float2 w = reinterpret_cast<const float2*>(fn + (group * dots + a) * N)[j];
            dot[a] += w.x * x.x;
            dot[a] += w.y * x.y;
        }
    }
#pragma unroll
    for (int a = 0; a < dots; ++a) {
#pragma unroll
        for (int m = 16; m; m >>= 1) dot[a] += __shfl_xor_sync(0xffffffffu, dot[a], m);
        if (!(i & 31)) part[group * dots + a][thread / 32] = dot[a];
    }
    __syncthreads();
    const int warp = i / 32, lane = i % 32;
    if (warp < Mixes) {
        float v = lane < 8 ? part[warp][lane] : 0.f;
#pragma unroll
        for (int m = 16; m; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
        if (!lane) {
            mixes[Mixes * t + warp] = v;
            float p = __fadd_rn(__fmul_rn(v, scale[warp / 4]), base[warp]);
            float g = __fdividef(1.f, 1.f + __expf(-p));
            if (warp < 4) gate[warp] = g + gate_eps;
            else if constexpr (Mixes == 8) post[t * 4 + warp - 4] = g * magnitude + gate_eps;
        }
    }
    __syncthreads();
    float r[6] = {};
    acc = 0.f;
#pragma unroll
    for (int j = 0; j < 6; ++j) {
#pragma unroll
        for (int h = 0; h < 4; ++h) r[j] += raw[h][j] * gate[h];
        acc = __fmaf_rn(r[j], r[j], acc);
    }
    const float rinv = rms_reduce_inv(acc, D, eps, sums);
#pragma unroll
    for (int j = 0; j < 6; ++j) {
        const int d = i + j * 512;
        const float v = __fmul_rn(__fmul_rn(r[j], rinv), weight[d]);
        reduced[t * D + d] = v;
        store_q8_lane(q8 + t * pitch, D, row_dsz(D), d, v);
    }
}

void check_launch(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

}  // namespace

void hc_post_project(const float* y, const float* residual, const float* post, int tokens,
                     float* state, void* stream, Cvec cv) {
    post_project_k<<<tokens * 4, 512, 0, static_cast<cudaStream_t>(stream)>>>(y, residual, post, state, cv);
    check_launch("hc_post_project");
}

bool hc_transition(const float* y, const float* residual, float* post, const float* fn,
                   const float* scale, const float* base, const float* weight, int tokens,
                   float eps, float gate_eps, float magnitude, float* state, float* norm,
                   float* mixes, float* reduced, void* q8, void* stream,
                   const float* output_norm, const float* shared_expert, Cvec cv) {
    constexpr size_t bytes = 4 * 3072 * sizeof(float);
    auto kernel = cv.basis ? hc_transition_k<true, 8, true> : y ? hc_transition_k<true> : (post ? hc_transition_k<false> : hc_transition_k<false, 4>);
    if (!ensure_dynamic_smem(kernel, bytes)) return false;
    kernel<<<tokens, 512, bytes, static_cast<cudaStream_t>(stream)>>>(
        y, residual, post, fn, scale, base, weight, eps, gate_eps, magnitude, state,
        norm, mixes, reduced, static_cast<char*>(q8), act_size(3072, 1), output_norm, shared_expert, cv);
    check_launch("hc_transition");
    return true;
}

bool fused_glue_enabled() {
    static const bool on = parse_env_flag("STRATA_HY4_FLASH_FUSED_GLUE") != 0;
    return on;
}

bool fused_router_enabled() {
    static const bool on = parse_env_flag("STRATA_HY4_FLASH_FUSED_ROUTER") != 0;
    return on;
}

void rms_norm_quantize_act(const float* x, const float* w, float* out_f32, void* out_q8, std::int64_t rows,
                           std::int64_t cols, float eps, void* stream) {
    if (x == nullptr || out_q8 == nullptr || stream == nullptr || rows < 0 || cols < 32 || (cols % 32) != 0) {
        throw std::invalid_argument("rms_norm_quantize_act: invalid arguments");
    }
    if (rows == 0) return;
    const std::size_t smem = static_cast<std::size_t>(cols) * sizeof(float);
    if (!ensure_dynamic_smem(rms_norm_quantize_k, smem)) {
        // Fallback for very wide rows or GPUs without sufficient opt-in SMEM.
        if (out_f32 == nullptr) {
            throw std::runtime_error("rms_norm_quantize_act: cols exceeds shared memory and out_f32 is null");
        }
        rms_norm_block(x, w, out_f32, rows, cols, eps, stream);
        quantize_act(out_f32, out_q8, static_cast<int>(cols), static_cast<int>(rows), stream);
        return;
    }
    const size_t row_bytes = act_size(static_cast<int>(cols), 1);
    const size_t dsz = row_dsz(static_cast<int>(cols));
    rms_norm_quantize_k<<<static_cast<unsigned>(rows), threads_for(cols), smem, static_cast<cudaStream_t>(stream)>>>(
        x, w, out_f32, static_cast<char*>(out_q8), cols, eps, row_bytes, dsz);
    check_launch("rms_norm_quantize_act");
}

void hc_reduce_rms_quantize_act(const float* x, const float* mixes, const float* scale, const float* base,
                                const float* norm_w, int hidden, int hc, int n_tok, int n_out, float rms_eps,
                                float hc_eps, float magnitude, float* post, float* reduced_out, void* q8_out,
                                void* stream) {
    if (x == nullptr || mixes == nullptr || scale == nullptr || base == nullptr || q8_out == nullptr ||
        stream == nullptr || hidden < 32 || (hidden % 32) != 0 || hc < 1 || hc > 16 || n_tok < 1) {
        throw std::invalid_argument("hc_reduce_rms_quantize_act: invalid arguments");
    }
    const std::size_t smem = static_cast<std::size_t>(hidden) * sizeof(float);
    if (!ensure_dynamic_smem(hc_reduce_rms_quantize_k, smem)) {
        throw std::runtime_error("hc_reduce_rms_quantize_act: hidden exceeds shared memory capacity");
    }
    const int nb = hidden / 32;
    const size_t row_bytes = act_size(hidden, 1);
    const size_t dsz = row_dsz(hidden);
    hc_reduce_rms_quantize_k<<<static_cast<unsigned>(n_tok), threads_for(hidden), smem,
                               static_cast<cudaStream_t>(stream)>>>(
        x, mixes, scale, base, norm_w, hidden, hc, n_out, rms_eps, hc_eps, magnitude,
        post, reduced_out, static_cast<char*>(q8_out), nb, row_bytes, dsz);
    check_launch("hc_reduce_rms_quantize_act");
}

void hc_post_flat_rms_quantize_act(const float* y, const float* residual, const float* post, int hidden, int hc,
                                   int n_tok, float rms_eps, float* state_out, float* norm_out, void* q8_out,
                                   void* stream, Cvec cv) {
    if (y == nullptr || residual == nullptr || post == nullptr || state_out == nullptr || q8_out == nullptr ||
        stream == nullptr || hidden < 1 || hc < 1 || hc > 16 || ((hidden * hc) % 32) != 0 || n_tok < 1) {
        throw std::invalid_argument("hc_post_flat_rms_quantize_act: invalid arguments");
    }
    const int hc_width = hidden * hc;
    const std::size_t smem = static_cast<std::size_t>(hc_width) * sizeof(float);
    auto kernel = cv.basis ? hc_post_flat_rms_quantize_k<true> : hc_post_flat_rms_quantize_k<false>;
    if (!ensure_dynamic_smem(kernel, smem)) {
        throw std::runtime_error("hc_post_flat_rms_quantize_act: hc_width exceeds shared memory capacity");
    }
    const int nb = hc_width / 32;
    const size_t row_bytes = act_size(hc_width, 1);
    const size_t dsz = row_dsz(hc_width);
    kernel<<<static_cast<unsigned>(n_tok), threads_for(hc_width), smem,
                                  static_cast<cudaStream_t>(stream)>>>(
        y, residual, post, hidden, hc, rms_eps, state_out, norm_out, static_cast<char*>(q8_out),
        nb, row_bytes, dsz, cv);
    check_launch("hc_post_flat_rms_quantize_act");
}

void sigmoid_gate_quantize_act(float* attn_kqv, const float* gate, void* q8_out, int width, int n_tok, void* stream) {
    if (attn_kqv == nullptr || gate == nullptr || q8_out == nullptr || stream == nullptr ||
        width < 32 || (width % 32) != 0 || n_tok < 1) {
        throw std::invalid_argument("sigmoid_gate_quantize_act: invalid arguments");
    }
    const unsigned row_blocks = (unsigned(width) + 255) / 256;
    const unsigned grid = row_blocks * n_tok;
    const size_t row_bytes = act_size(width, 1);
    const size_t dsz = row_dsz(width);
    sigmoid_gate_quantize_k<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        attn_kqv, gate, static_cast<char*>(q8_out), width, row_blocks, row_bytes, dsz);
    check_launch("sigmoid_gate_quantize_act");
}

}  // namespace strata::hy4_flash::own
