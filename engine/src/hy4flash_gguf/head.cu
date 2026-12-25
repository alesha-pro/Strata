// src/hy4flash_gguf/head.cu - the graph's two ends: the token embedding into the 4 streams, and the output head.
//
#include "strata/hy4flash_gguf/attention.hpp"
#include "strata/hy4flash_gguf/head_screen.hpp"
#include "strata/hy4flash_gguf/ihc.hpp"
#include "strata/hy4flash_gguf/mat.hpp"
#include "teacher_fp32.hpp"

#include "strata/kernels/elementwise.hpp"
#include "strata/hy4flash_gguf/own.hpp"
#include "strata/hy4flash_gguf/own_decode.hpp"

#include "sharded_head.hpp"
#include "peer_team.hpp"
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

#if defined(__HIP_PLATFORM_AMD__) || defined(STRATA_USE_HIP)
#include <hip/hip_runtime.h>
#else
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#endif

#include "sharded_head.cuh"

namespace strata::hy4_flash {
namespace {

constexpr int kBlock = 256;

/// out[d, h, t] = row[d, t] for every stream h: the reference's hc_init is a BROADCAST of one embedding into
/// all hc streams, not a per-stream projection.
__global__ __launch_bounds__(kBlock) void broadcast_streams_k(const float* __restrict__ rows,
                                                              float* __restrict__ out, int n_embd, int hc,
                                                              int n_tok) {
    const long long n = (long long) n_embd * hc * n_tok;
    for (long long i = blockIdx.x * (long long) blockDim.x + threadIdx.x; i < n;
         i += (long long) gridDim.x * blockDim.x) {
        const int d = (int) (i % n_embd);
        const long long rest = i / n_embd;
        const long long t = rest / hc;
        out[i] = rows[t * n_embd + d];
    }
}

__device__ __forceinline__ float embed_half_bits(unsigned bits) {
    return __half2float(__ushort_as_half(static_cast<unsigned short>(bits)));
}

/// Single-launch device-side token lookup + hc-stream broadcast (0-ULP identical to dequant_f32 + broadcast_streams_k).
__global__ __launch_bounds__(kBlock) void embed_tokens_dev_k(
    int type, const unsigned char* __restrict__ blocks, const int32_t* __restrict__ d_tokens,
    int n_embd, int hc, int n_tok, float* __restrict__ out) {
    const long long total = static_cast<long long>(n_embd) * n_tok;
    for (long long e = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; e < total;
         e += static_cast<long long>(gridDim.x) * blockDim.x) {
        const long long t = e / n_embd;
        const int c = static_cast<int>(e - t * n_embd);
        const long long r = static_cast<long long>(d_tokens[t]);
        float v = 0.0f;
        switch (type) {
            case own::kTypeQ8_0: {
                const unsigned char* b = blocks + (r * (n_embd / 32) + c / 32) * 34;
                const float d = embed_half_bits(b[0] | (b[1] << 8));
                v = __fmul_rn(d, static_cast<float>(static_cast<int>(static_cast<signed char>(b[2 + (c & 31)]))));
                break;
            }
            case own::kTypeQ4_K: {
                const unsigned char* b = blocks + (r * (n_embd / 256) + c / 256) * 144;
                const int i = c & 255, g = i >> 6, hh = (i >> 5) & 1, l = i & 31, j = 2 * g + hh;
                const float d = embed_half_bits(b[0] | (b[1] << 8));
                const float dmin = embed_half_bits(b[2] | (b[3] << 8));
                const unsigned char* sc = b + 4;
                int s, m;
                if (j < 4) {
                    s = sc[j] & 63;
                    m = sc[j + 4] & 63;
                } else {
                    s = (sc[j + 4] & 15) | ((sc[j - 4] >> 6) << 4);
                    m = (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4);
                }
                const unsigned char qb = b[16 + 32 * g + l];
                const int q = hh ? (qb >> 4) : (qb & 15);
                v = __fsub_rn(__fmul_rn(__fmul_rn(d, static_cast<float>(s)), static_cast<float>(q)),
                              __fmul_rn(dmin, static_cast<float>(m)));
                break;
            }
            case own::kTypeQ6_K: {
                const unsigned char* b = blocks + (r * (n_embd / 256) + c / 256) * 210;
                const int i = c & 255, n = i >> 7, p = (i >> 5) & 3, l = i & 31;
                const unsigned char qlb = b[64 * n + (p & 1) * 32 + l];
                const int low4 = (p >> 1) ? (qlb >> 4) : (qlb & 15);
                const int high2 = (b[128 + 32 * n + l] >> (2 * p)) & 3;
                const int q = low4 + 16 * high2 - 32;
                const int sc = static_cast<int>(static_cast<signed char>(b[192 + 8 * n + 2 * p + (l >> 4)]));
                const float d = embed_half_bits(b[208] | (b[209] << 8));
                v = __fmul_rn(__fmul_rn(d, static_cast<float>(sc)), static_cast<float>(q));
                break;
            }
            case own::kTypeBF16: {
                const unsigned short* h = reinterpret_cast<const unsigned short*>(blocks) + r * n_embd + c;
                v = __uint_as_float(static_cast<unsigned>(*h) << 16);
                break;
            }
            case own::kTypeF16: {
                const unsigned short* h = reinterpret_cast<const unsigned short*>(blocks) + r * n_embd + c;
                v = embed_half_bits(*h);
                break;
            }
            default: {
                v = reinterpret_cast<const float*>(blocks)[r * n_embd + c];
                break;
            }
        }
        float* dst = out + t * static_cast<long long>(hc) * n_embd + c;
        for (int ih = 0; ih < hc; ++ih) dst[static_cast<long long>(ih) * n_embd] = v;
    }
}

unsigned grid_for(long long n) {
    const long long g = (n + kBlock - 1) / kBlock;
    return (unsigned) (g < 1 ? 1 : (g > 65535 ? 65535 : g));
}

}  // namespace

std::size_t embed_tokens_scratch_bytes(int n_embd, int n_tok) {
    return n_tok > 0 ? (std::size_t) n_embd * n_tok * sizeof(float) + 64 : 0;
}

void embed_tokens(const void* token_embd, int type, const int32_t* tokens, int n_embd, int hc, int n_tok,
                  float* out, void* scratch, void* stream) {
    if (token_embd == nullptr || tokens == nullptr || out == nullptr || scratch == nullptr ||
        stream == nullptr)
        throw std::invalid_argument("embed_tokens: a stream and non-null buffers");
    if (n_embd <= 0 || hc <= 0 || n_tok <= 0) throw std::invalid_argument("embed_tokens: positive extents");

    // One dequantise per token into the scratch: a row of a 120,832-row quantised table, so a gather kernel
    // would have to know the quantisation, while dequant_f32's row0 slice already does.
    float* rows = static_cast<float*>(scratch);
    for (int t = 0; t < n_tok; ++t) {
        if (tokens[t] < 0) throw std::invalid_argument("embed_tokens: a negative token id");
        own::dequant_f32(type, token_embd, tokens[t], 1, n_embd, rows + (std::size_t) t * n_embd, stream);
    }
    // Then the broadcast into all hc streams, reading the scratch and writing `out` - so no element is read
    // after being overwritten, which an in-place version would have had to reason about.
    broadcast_streams_k<<<grid_for((long long) n_embd * hc * n_tok), kBlock, 0,
                          static_cast<cudaStream_t>(stream)>>>(rows, out, n_embd, hc, n_tok);

    const auto e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("embed_tokens: ") + cudaGetErrorString(e));
}

void embed_tokens_dev(const void* token_embd, int type, const int32_t* d_tokens, int n_embd, int hc, int n_tok,
                      float* out, void* stream) {
    if (token_embd == nullptr || d_tokens == nullptr || out == nullptr || stream == nullptr)
        throw std::invalid_argument("embed_tokens_dev: a stream and non-null buffers");
    if (n_embd <= 0 || hc <= 0 || n_tok <= 0) throw std::invalid_argument("embed_tokens_dev: positive extents");
    const bool known = type == own::kTypeQ8_0 || type == own::kTypeQ4_K || type == own::kTypeQ6_K ||
                       type == own::kTypeBF16 || type == own::kTypeF16 || type == own::kTypeF32;
    if (!known) throw std::invalid_argument("embed_tokens_dev: unsupported embedding type");
    embed_tokens_dev_k<<<grid_for(static_cast<long long>(n_embd) * n_tok), kBlock, 0,
                         static_cast<cudaStream_t>(stream)>>>(
        type, static_cast<const unsigned char*>(token_embd), d_tokens, n_embd, hc, n_tok, out);
    const auto e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("embed_tokens_dev: ") + cudaGetErrorString(e));
}

std::size_t output_head_scratch_bytes(int n_embd, int hc, int vocab, int n_tok) {
    if (n_tok <= 0) return 0;
    const std::size_t f = sizeof(float);
    std::size_t b = hc_scratch_bytes(n_embd * hc, n_tok);        // the reduce's own norm + Q8_1
    b += (std::size_t) hc * n_tok * f;                            // the mixes
    b += (std::size_t) hc * n_tok * f;                            // the pre gate
    b += (std::size_t) n_embd * n_tok * f;                        // the reduced hidden
    b += own::act_size(n_embd, n_tok);               // for the LM head
    return b + 256;
}

void output_head(const float* x, const void* hc_fn, int hc_fn_type, const float* hc_scale,
                 const float* hc_base, const float* output_norm, const void* output, int output_type,
                 int n_embd, int hc, int vocab, int n_tok, float rms_eps, float hc_eps, float* logits,
                 void* scratch, void* stream, MatCtx* mc, float* hidden_out, int logits_rows,
                 float* export_hidden, int export_rows, const own::HeadScreenIndex* screen, int screen_top_k,
                 own::ShardedHead* tp_head, int tp_candidates, peer::Team* tp_team) {
    if (x == nullptr || hc_fn == nullptr || hc_scale == nullptr || hc_base == nullptr ||
        output_norm == nullptr || output == nullptr || (logits == nullptr && logits_rows != 0) || scratch == nullptr ||
        stream == nullptr)
        throw std::invalid_argument("output_head: a stream and every weight");
    if (n_embd <= 0 || hc <= 0 || vocab <= 0 || n_tok <= 0)
        throw std::invalid_argument("output_head: positive extents");

    char* p = static_cast<char*>(scratch);
    auto take = [&p](std::size_t bytes) {
        void* at = p;
        p += (bytes + 15) & ~(std::size_t) 15;
        return at;
    };
    const std::size_t f = sizeof(float);
    void* hc_sc = take(hc_scratch_bytes(n_embd * hc, n_tok));
    float* mixes = (float*) take((std::size_t) hc * n_tok * f);
    float* pre = (float*) take((std::size_t) hc * n_tok * f);
    float* reduced = (float*) take((std::size_t) n_embd * n_tok * f);
    void* q8 = take(own::act_size(n_embd, n_tok));

    const int eff_logits_rows = (logits_rows < 0) ? n_tok : logits_rows;
    if (eff_logits_rows > n_tok) throw std::invalid_argument("output_head: too many logit rows");

    const bool fuse_head_norm_q8 = !teacher_fp32 && own::fused_glue_enabled() && eff_logits_rows == n_tok &&
                                   eff_logits_rows > 0 && output_type != 30 && (n_embd % 32) == 0;
    if (fuse_head_norm_q8) {
        hc_pre_fused_norm_q8(x, hc_fn, hc_scale, hc_base, output_norm, n_embd, hc, n_tok, /*n_out=*/hc,
                             rms_eps, hc_eps, /*magnitude=*/0.f, hc_sc, mixes, pre, /*post=*/nullptr,
                             reduced, q8, stream, mc, hc_fn_type, /*pre_staged=*/false);
    } else {
        // The final residual reduction uses only the pre-mix coefficients.
        hc_pre(x, hc_fn, hc_scale, hc_base, n_embd, hc, n_tok, /*n_out=*/hc, rms_eps, hc_eps,
               /*magnitude=*/0.f, hc_sc, mixes, pre, /*post=*/nullptr, reduced, stream, mc, hc_fn_type);
        own::rms_norm_weighted_wide(reduced, output_norm, n_tok, n_embd, rms_eps, stream);
    }
    if (hidden_out)
        cudaMemcpyAsync(hidden_out, reduced, (std::size_t) n_embd * n_tok * sizeof(float),
                        cudaMemcpyDeviceToDevice, static_cast<cudaStream_t>(stream));
    if (export_hidden != nullptr) {
        if (export_rows < 1 || export_rows > n_tok)
            throw std::invalid_argument("output_head: export_rows outside the rows computed");
        if (cudaMemcpyAsync(export_hidden, reduced + (std::size_t) (n_tok - export_rows) * n_embd,
                            (std::size_t) export_rows * n_embd * f, cudaMemcpyDeviceToDevice,
                            static_cast<cudaStream_t>(stream)) != cudaSuccess)
            throw std::runtime_error("output_head: the hidden export copy failed");
    }
    if (eff_logits_rows == 0) return;
    reduced += (std::size_t) (n_tok - eff_logits_rows) * n_embd;
    if (teacher_fp32)
        return teacher_product(output_type, output, reduced, logits, n_embd, vocab, eff_logits_rows, 1, stream);
    if (output_type != 30 && !fuse_head_norm_q8) own::quantize_act(reduced, q8, n_embd, eff_logits_rows, stream);

    // The peer projection writes disjoint vocabulary ranges into the full
    // score buffer. A team without that capability falls back to dense MMVQ.
    if (tp_team && tp_team->project(-1, false, output_type, output, q8, logits,
                                    n_embd, vocab, eff_logits_rows, stream))
        return;
    if (tp_head) {
        tp_head->run(q8, logits, eff_logits_rows, tp_candidates, stream);
        return;
    }
    const bool screened = screen != nullptr && screen->mode != own::HeadScreenMode::Off &&
                          screen->weight_ptr == output && screen->weight_type == output_type &&
                          eff_logits_rows <= screen->max_tokens && screen_top_k >= 1 &&
                          own::head_screen_run(*screen, output_type == 30 ? reduced : nullptr,
                                               output_type == 30 ? nullptr : q8,
                                               logits, eff_logits_rows, screen_top_k, stream);
    if (!screened) {
        // Keep the output head on the matvec path to bound workspace use.
        if (output_type == 30)
            own::bf16_gemv_cols(reduced, static_cast<const uint16_t*>(output), logits,
                                n_embd, vocab, eff_logits_rows, stream);
        else
            own::mmvq(output_type, output, q8, logits, n_embd, vocab, eff_logits_rows, stream);
    }

    const auto e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("output_head: ") + cudaGetErrorString(e));
}

}  // namespace strata::hy4_flash
