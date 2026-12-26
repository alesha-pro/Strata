// Strata's own device kernels for the Hy4-Flash GGUF engine (clean-room: written from the model's maths and the
// block-format spec, not from llama.cpp / ggml code). Namespace strata::hy4_flash::own.
#pragma once
#include "strata/hy4flash_gguf/cvec.hpp"

#include <cstddef>
#include <cstdint>

// A pause inside a single-thread doorbell wait. __nanosleep exists from sm_70; on sm_6x the loop simply spins (correct,
// merely busier), which keeps the cuda12 package that serves Pascal buildable.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
#define STRATA_HY4_NAP(ns) ((void) 0)
#else
#define STRATA_HY4_NAP(ns) __nanosleep(ns)
#endif

#include <atomic>

namespace strata::hy4_flash::own {

/// Acquire load / release store of a flag word shared with another thread or a device (host code; MSVC has no
/// __atomic_* builtins, and its volatile accesses are ordered by the fences here).
template <class T> inline T load_acquire(const volatile T* p) {
#if defined(_MSC_VER)
    const T v = *p;
    std::atomic_thread_fence(std::memory_order_acquire);
    return v;
#else
    return __atomic_load_n(p, __ATOMIC_ACQUIRE);
#endif
}
template <class T> inline void store_release(volatile T* p, T x) {
#if defined(_MSC_VER)
    std::atomic_thread_fence(std::memory_order_release);
    *p = x;
#else
    __atomic_store_n(p, x, __ATOMIC_RELEASE);
#endif
}

/// out[r][c] = x[r][c] * rsqrt(mean_c(x[r][c]^2) + eps) * (w ? w[c] : 1) for `rows` rows of `cols` floats.
/// `out` may be `x` (in place). fp32 throughout; the sum of squares is a fixed-shape reduction (one block a row), so a
/// row's bits do not depend on `rows` or on the launch.
void rms_norm_block(const float* x, const float* w, float* out, std::int64_t rows, std::int64_t cols, float eps,
                    void* stream);

/// In place, weighted: `rms_norm_block(x, w, x, ...)`. (Kept as the name the call sites already use.)
void rms_norm_weighted_wide(float* x, const float* w, std::int64_t rows, std::int64_t cols, float eps, void* stream);

/// Opt-in toggles (all default to false so the baseline path stays byte-identical until explicitly enabled).
bool fused_glue_enabled();
bool fused_router_enabled();

/// Fused RMSNorm + Rule-E Q8_1 activation quantisation (0-ULP bit-identical to rms_norm_block + quantize_act).
/// `out_f32` may be nullptr (skip F32 store when only the Q8_1 image is consumed) or equal `x` (in-place).
/// `cols` must be a positive multiple of 32.
void rms_norm_quantize_act(const float* x, const float* w, float* out_f32, void* out_q8, std::int64_t rows,
                           std::int64_t cols, float eps, void* stream);

/// Fused HC gate-reduce + weighted RMSNorm + Rule-E Q8_1 quantisation (3 kernels -> 1, 0-ULP bit-identical).
/// `post` may be nullptr; `reduced_out` may be nullptr if only `q8_out` is needed; `norm_w` may be nullptr.
void hc_reduce_rms_quantize_act(const float* x, const float* mixes, const float* scale, const float* base,
                                const float* norm_w, int hidden, int hc, int n_tok, int n_out, float rms_eps,
                                float hc_eps, float magnitude, float* post, float* reduced_out, void* q8_out,
                                void* stream);

/// Fused HC residual add (`hc_post`) + flat RMSNorm (`hc_flat_rms`) + Rule-E Q8_1 quantisation (3 kernels -> 1,
/// 0-ULP bit-identical). Always writes `state_out`; `norm_out` may be nullptr when only `q8_out` is consumed.
void hc_post_flat_rms_quantize_act(const float* y, const float* residual, const float* post, int hidden, int hc,
                                   int n_tok, float rms_eps, float* state_out, float* norm_out, void* q8_out,
                                   void* stream, Cvec cv = {});
void hc_post_project(const float* y, const float* residual, const float* post, int tokens,
                     float* state, void* stream, Cvec cv);

/// Fused `attn_kqv *= sigmoid(gate)` + Rule-E Q8_1 quantisation (2 kernels -> 1, 0-ULP bit-identical to
/// sigmoid_gate_k + quantize_act).
void sigmoid_gate_quantize_act(float* attn_kqv, const float* gate, void* q8_out, int width, int n_tok, void* stream);

/// The Hy4 router: sigmoid gating with a selection bias.  Defined by the model, not by any implementation:
///   p_e = 1 / (1 + exp(-logit_e));   rank experts by p_e + bias_e (bias == nullptr: 0), larger first, an exact tie in
///   float32 going to the LOWER expert index;   the k best, best first, are ids[t*k + r];
///   weights[t*k + r] = p_{id_r} / max(sum_r p_{id_r}, 2^-14) * scale   (the UNBIASED p; scale 0 behaves as 1).
/// True for k == 16 and k <= n_expert <= 4096.
bool router_sigmoid_supported(int n_expert, int k);

/// `logits` [n_tok, n_expert] F32; outputs `ids` int32 [n_tok, k], `weights` F32 [n_tok, k]. One block a row: a row's
/// result does not depend on the other rows or the launch. No allocation, no synchronisation; invalid use throws
/// std::invalid_argument.
void router_sigmoid(const float* logits, const float* bias, std::int32_t* ids, float* weights, int n_expert, int k,
                    int n_tok, float scale, void* stream);

/// Scratch bytes required for `router_gemv_top16_fused` (stores L2-hot rank/prob buffers + self-resetting
/// atomic arrival counter; must be zero-initialized once at allocation time for CUDA Graph replay).
std::size_t router_fused_scratch_bytes(int n_expert, int max_tok);

/// Single-launch fused multi-token router (1 <= n_tok <= 8, k == 16, 16 <= n_expert <= 4096):
///   F32 GEMV (`w` [n_expert, n_in] read ONCE across all n_tok) + Sigmoid + Bias +
///   Warp-Bitonic Top-16 + Unbiased Normalization + optional vram_slot lookup (`slot_of[id] -> slots_out`).
/// 0-ULP bit-identical to `f32_matvec_k` + `router_sigmoid` + `map_slots_k`.
/// `logits_out` may be nullptr (optional debug copy); `slot_of`/`slots_out` may be nullptr.
void router_gemv_top16_fused(const float* w, const float* x, const float* bias, const std::int32_t* slot_of,
                             float* logits_out, std::int32_t* ids_out, float* weights_out, std::int32_t* slots_out,
                             void* scratch, int n_in, int n_expert, int n_tok, float scale, void* stream);

}  // namespace strata::hy4_flash::own
