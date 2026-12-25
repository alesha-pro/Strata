// Exact bound-and-recheck LM head screening for hy4flash_gguf.
// Clean-room MIT implementation. Produces 0-ULP bit-identical argmax and exact
// top-K logits against own::bf16_gemv_cols and own::mmvq (Q8_0 / Q6_K) while
// reading a compact screening representation of output.weight on the fast path.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace strata::hy4_flash::own {

enum class HeadScreenMode : int {
    Off   = 0,
    Q8Row = 1,   // per-row symmetric INT8 (1.00 B/elem, 2.00x smaller than BF16)
    Q6Blk = 2,   // per-32-block symmetric INT6 (0.8125 B/elem, 2.46x < BF16, 1.31x < Q8_0)
    Q4Blk = 4,   // per-32-block symmetric INT4 (0.5625 B/elem, 3.56x < BF16, 1.89x < Q8_0)
};

// Parse STRATA_HY4_FLASH_HEAD_SCREEN (0=off, 1=Q8Row, 2=Q6Blk, 4=Q4Blk).
HeadScreenMode head_screen_env_mode();

// Parse STRATA_HY4_FLASH_HEAD_SCREEN_TOPK (default 1 = exact greedy argmax).
int head_screen_env_topk();

// Parse STRATA_HY4_FLASH_HEAD_SCREEN_CAP (default 2048 candidates per token).
int head_screen_env_cap();

// Whether STRATA_HY4_FLASH_HEAD_SCREEN_STATS=1 is set.
bool head_screen_env_stats();

// Device-resident screening index and fixed-address workspace (CUDA Graph safe).
struct HeadScreenIndex {
    HeadScreenMode mode = HeadScreenMode::Off;
    int weight_type = 0;         // own::kTypeBF16, kTypeQ8_0, or kTypeQ6_K
    const void* weight_ptr = nullptr;
    int n_in = 0;                // hidden dim (multiple of 32; multiple of 256 for Q6_K)
    int n_out = 0;               // vocab size
    int max_tokens = 8;          // fixed workspace capacity for M in [1..max_tokens]
    int cand_cap = 2048;         // max candidates per token before exact fallback

    // Compact screening weights + strict per-row Cauchy-Schwarz error bounds.
    void* screen_data = nullptr; // packed q8 / q6 / q4 rows (16-byte aligned per row)
    size_t screen_bytes = 0;
    float* row_scale = nullptr;  // [n_out] (used by Q8Row)
    float* err_w = nullptr;      // [n_out] upper bound on ||w_i - w_hat_i||_2 + fp safety
    float* row_norm = nullptr;   // [n_out] upper bound on ||w_i||_2

    // Fixed-address device workspace for CUDA Graph capture across M=1..max_tokens.
    void* d_bf16_act_q8 = nullptr;  // [max_tokens] Rule-E Q8_1 staging buffer for BF16 dp4a screening
    float* d_x_norm = nullptr;      // [max_tokens] upper bound on ||x_hat||_2
    float* d_dx_norm = nullptr;     // [max_tokens] upper bound on ||x - x_hat||_2 (0 for Q8_0/Q6_K)
    float* d_thresh = nullptr;      // [max_tokens] max_j(lb_j) for K=1 or T_K for K>1
    int* d_thresh_bits = nullptr;   // [max_tokens] ordered-float atomic max accumulator
    int* d_cand_count = nullptr;    // [max_tokens] candidate counts (capped at cand_cap)
    int* d_overflow = nullptr;      // [max_tokens] 1 if candidate count > cand_cap or non-finite x
    int* d_cand_rows = nullptr;     // [max_tokens * cand_cap] candidate row indices
    uint32_t* d_hist = nullptr;     // [max_tokens * 65536] exact top-K histogram (only when K > 1)
    float* d_lb = nullptr;          // [max_tokens * n_out] screening lower bounds (only when K > 1)

    // Optional device-side telemetry counters (cumulative across steps).
    uint64_t* d_stat_calls = nullptr;
    uint64_t* d_stat_cands = nullptr;
    uint64_t* d_stat_fallbacks = nullptr;

    ~HeadScreenIndex();
    HeadScreenIndex() = default;
    HeadScreenIndex(const HeadScreenIndex&) = delete;
    HeadScreenIndex& operator=(const HeadScreenIndex&) = delete;
    HeadScreenIndex(HeadScreenIndex&& other) noexcept;
    HeadScreenIndex& operator=(HeadScreenIndex&& other) noexcept;

    void release();
    bool matches(HeadScreenMode m, int wtype, const void* wptr, int nin, int nout) const {
        return mode == m && weight_type == wtype && weight_ptr == wptr && n_in == nin && n_out == nout &&
               screen_data != nullptr;
    }
};

// Build a HeadScreenIndex directly on GPU from device-resident output.weight.
// Supports weight_type in {kTypeBF16, kTypeQ8_0, kTypeQ6_K}.
bool head_screen_build(HeadScreenIndex& idx, HeadScreenMode mode, int weight_type, const void* weight_dev,
                       int n_in, int n_out, int max_tokens, int cand_cap, bool alloc_topk_hist, void* stream,
                       std::string& error);

// Run exact bound-and-recheck LM head on M = n_tok columns (1 <= n_tok <= idx.max_tokens).
//   x_f32: [n_tok, n_in] FP32 hidden states (required for BF16; may be nullptr if act_q8 is provided for Q8_0/Q6_K).
//   act_q8: [n_tok] Rule-E quantized activations (required for Q8_0 / Q6_K; ignored for BF16 FP32 path).
//   logits_out: [n_tok, n_out] FP32 logits. Every top-K row (and all survivors) receives the exact 0-ULP
//               value matching own::bf16_gemv_cols / own::mmvq; pruned rows receive a finite upper bound
//               strictly below the K-th true logit, preserving exact argmax, exact top-K, and tie-breaking.
//   top_k: 1 for exact greedy argmax; > 1 for exact top-K (requires alloc_topk_hist=true at build time).
// Fully device-side, zero host sync, CUDA Graph capturable.
bool head_screen_run(const HeadScreenIndex& idx, const float* x_f32, const void* act_q8, float* logits_out,
                     int n_tok, int top_k, void* stream);

struct HeadScreenStats {
    uint64_t calls = 0;
    uint64_t candidates = 0;
    uint64_t fallbacks = 0;
};

// Read cumulative device telemetry (synchronizes stream).
HeadScreenStats head_screen_read_stats(const HeadScreenIndex& idx, void* stream);

}  // namespace strata::hy4_flash::own
