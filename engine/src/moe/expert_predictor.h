// SPDX-License-Identifier: MIT
// Dedicated neural expert predictor (ExpertNet) and async lookahead prefetch engine for Hy4.1-Flash MoE.
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace strata::moe {

static constexpr char     kExpertNetMagic[4]    = {'E', 'X', 'P', 'N'};
static constexpr uint32_t kExpertNetVersion     = 1;
static constexpr int      kExpertNetMaxTopK     = 32;
static constexpr int      kExpertNetMaxWindowT  = 8;
static constexpr int      kExpertNetMaxBlocks   = 64;
static constexpr int      kExpertNetHistoryK    = 16;

enum class PredictorVariant : uint32_t {
    CrossLayerMLP = 1,   // Variant A: hidden[L - delta] + routing history -> experts[L]
    SpecDecUnion  = 2,   // Variant B: K=1..8 draft tokens + early hidden -> union experts[1..41]
    Hybrid        = 3,   // Both Variant B (layer 0 window prior) and Variant A (per-layer refinement)
};

enum class PredictorDtype : uint32_t {
    Int8 = 0,            // Symmetric per-row INT8 with FP16 row scales (sm_86 dp4a)
    Fp16 = 1,            // IEEE FP16 weights
};

enum PredictorFlags : uint32_t {
    kFlagNone          = 0u,
    kFlagSharedEncoder = 1u << 0,  // Variant B shared encoder W_enc [enc_rank, hidden_dim]
    kFlagTokenHash     = 1u << 1,  // Variant B token ID hash table [buckets, enc_rank]
    kFlagHistoryEmb    = 1u << 2,  // Variant A sparse routing history embedding W_hist [n_experts, rank]
};

#pragma pack(push, 1)
struct ExpertNetHeader {
    char     magic[4];
    uint32_t version;
    uint32_t variant;
    uint32_t dtype;
    uint32_t n_blocks;
    uint32_t hidden_dim;
    uint32_t n_experts;
    uint32_t bottleneck_dim;
    uint32_t delta_layers;
    uint32_t hist_dim;
    uint32_t n_entries;
    uint32_t flags;
    uint32_t token_hash_buckets;
    uint32_t token_hash_dim;
    uint32_t enc_rank;
    uint32_t reserved;
};

struct ExpertNetSharedEncDesc {
    uint64_t w_enc_offset;
    uint64_t w_enc_scale_offset;
    uint64_t b_enc_offset;
    uint64_t w_tok_offset;
    uint64_t w_tok_scale_offset;
    uint64_t reserved[3];
};

struct ExpertNetLayerDesc {
    int32_t  src_block;          // Trigger block (-1 or 0 for Variant B)
    int32_t  dst_block;          // Predicted target MoE block (1..n_blocks-1)
    uint32_t mode;               // 1 = Variant A, 2 = Variant B head
    uint32_t rank;               // Bottleneck rank for this entry
    uint64_t w1_offset;          // [rank, hidden_dim]
    uint64_t w1_scale_offset;    // FP16[rank]
    uint64_t b1_offset;          // FP16[rank]
    uint64_t w2_offset;          // [n_experts, rank]
    uint64_t w2_scale_offset;    // FP16[n_experts]
    uint64_t b2_offset;          // FP16[n_experts]
    uint64_t whist_offset;       // Optional [n_experts, rank]
    uint64_t whist_scale_offset; // Optional FP16[n_experts]
};
#pragma pack(pop)

static_assert(sizeof(ExpertNetHeader) == 64, "ExpertNetHeader must be 64 bytes");
static_assert(sizeof(ExpertNetSharedEncDesc) == 64, "ExpertNetSharedEncDesc must be 64 bytes");
static_assert(sizeof(ExpertNetLayerDesc) == 80, "ExpertNetLayerDesc must be 80 bytes");

// Zero-copy pinned mailbox slot written by GPU prediction kernel and read by host prefetch thread.
struct alignas(64) ExpertNetMailboxSlot {
    volatile uint32_t epoch = 0;
    int32_t  dst_block = -1;
    int32_t  count = 0;
    uint32_t reserved = 0;
    int32_t  ids[kExpertNetMaxTopK] = {};
    float    probs[kExpertNetMaxTopK] = {};
};

struct PredictorConfig {
    std::string weights_path;
    int   top_k = 24;               // Number of experts predicted per target layer (<= 32)
    float prob_threshold = 0.15f;   // Minimum confidence probability to trigger async DMA prefetch
    int   max_prefetch_per_layer = 12;
    int   delta_override = 0;       // 0 = use header delta_layers
    bool  enable_prefetch = true;
    bool  use_cooperative = false;  // Optional single-launch cooperative kernel (non-graph path)
};

struct PredictorStats {
    uint64_t predictions_issued = 0;
    uint64_t candidates_evaluated = 0;
    uint64_t skipped_resident = 0;
    uint64_t skipped_low_conf = 0;
    uint64_t skipped_inflight = 0;
    uint64_t prefetch_enqueued = 0;
    uint64_t prefetch_bytes_h2d = 0;
    uint64_t prefetch_hits_ready = 0;     // Landed before target layer arrived (0 ms stall)
    uint64_t prefetch_hits_inflight = 0;  // Started early, short tail wait
    uint64_t prefetch_unused = 0;         // Prefetched but not chosen by real router
    uint64_t online_true_picks = 0;       // Total real router picks observed
    uint64_t online_predicted_hits = 0;   // Real picks found in predicted top-K
};

// Host-side callback interface connecting ExpertNet predictions to Strata's ExpertSlices / SmartExpertCache.
struct PrefetchTarget {
    // Returns true if (block, expert) is already resident in VRAM cache.
    std::function<bool(int block, int expert)> is_resident;
    // Requests async DMA prefetch of (block, expert) on the predictor's dedicated DMA stream.
    // Returns bytes queued (> 0) if enqueued, or 0 if declined (no free staging/victim slot).
    std::function<std::size_t(int block, int expert, float prob, void* dma_stream, void* done_event)> enqueue_dma;
    // Optional notification when a prefetched expert's DMA event completes.
    std::function<void(int block, int expert)> on_landed;
    // A cache with its own DMA lane can consume the ranked snapshot instead.
    std::function<void(int block, const ExpertNetMailboxSlot&)> advise;
};

// Resident GPU model for Variant A (Cross-Layer Low-Rank MLP) and Variant B (SpecDec Union).
class ExpertPredictor {
public:
    ExpertPredictor() = default;
    ~ExpertPredictor();

    ExpertPredictor(const ExpertPredictor&) = delete;
    ExpertPredictor& operator=(const ExpertPredictor&) = delete;

    // Load binary weights from disk onto current CUDA device.
    bool load(const std::string& path, const PredictorConfig& cfg, std::string& err);
    // Load binary weights from an in-memory buffer (useful for unit tests and synthetic benchmarks).
    bool load_from_memory(const uint8_t* data, std::size_t size, const PredictorConfig& cfg, std::string& err);
    void unload();

    bool loaded() const noexcept { return loaded_; }
    const ExpertNetHeader& header() const noexcept { return header_; }
    const PredictorConfig& config() const noexcept { return cfg_; }
    std::size_t vram_bytes() const noexcept { return vram_bytes_; }

    // Variant A: trigger lookahead prediction from layer `src_block` using its normed hidden state
    // `d_hidden` ([n_tok, hidden_dim] or [hidden_dim, n_tok] column-major; Strata uses column-major
    // where token t starts at t * hidden_dim, identical to row-major [n_tok, hidden_dim]) and
    // optional device routing history `d_hist_ids` ([kExpertNetHistoryK] ints from src_block).
    // Launches strictly asynchronously on `compute_stream` with zero host synchronization.
    // Returns the target block predicted (>= 0), or -1 if no Variant A entry maps `src_block`.
    int predict_cross_layer(int src_block,
                            const float* d_hidden,
                            int n_tok,
                            const int32_t* d_hist_ids,
                            void* compute_stream);

    // Variant B: trigger whole-window union prediction for all target layers in one shot using
    // early hidden states `d_early_hidden` ([n_tok, hidden_dim]) and optional `d_draft_tokens` ([n_tok]).
    // Launches strictly asynchronously on `compute_stream`.
    bool predict_specdec_window(const float* d_early_hidden,
                                const int32_t* d_draft_tokens,
                                int n_tok,
                                void* compute_stream);

    // Stage up to kExpertNetMaxWindowT host token IDs into the preallocated device buffer `d_tok_buf_`.
    const int32_t* upload_draft_tokens(const int32_t* h_tokens, int n_tok, void* compute_stream);

    // Read the most recent prediction written to the mapped mailbox for `dst_block`.
    // Non-blocking; returns true if `out_epoch` changed relative to `last_seen_epoch`.
    bool poll_prediction(int dst_block,
                         uint32_t last_seen_epoch,
                         uint32_t& out_epoch,
                         int& out_count,
                         int32_t* out_ids,
                         float* out_probs) const;

    // Direct access to device prediction output buffer for `dst_block` (for tests or device-side consumers).
    const ExpertNetMailboxSlot* mailbox_host(int dst_block) const;
    ExpertNetMailboxSlot* mailbox_device(int dst_block) const;

    // Start/stop background async prefetch worker that polls mapped mailboxes and issues
    // non-blocking cudaMemcpyAsync transfers on its own high-priority DMA stream.
    bool start_prefetch_worker(PrefetchTarget target, std::string& err);
    void stop_prefetch_worker();

    // Called by the engine when layer `dst_block` executes its real router (`true_ids[0..n_true-1]`).
    // Updates online recall and prefetch hit/ready/inflight telemetry, and waits only for any
    // in-flight prefetch of a truly needed expert.
    void observe_real_routing(int dst_block, const int32_t* true_ids, int n_true);

    // Query whether `(dst_block, expert)` has an active prefetch; if ready returns 2, if inflight
    // (and optionally waits for completion) returns 1, otherwise 0.
    int query_prefetch_status(int dst_block, int expert, bool wait_if_inflight);

    PredictorStats stats() const;
    std::string report() const;

    // Read configuration from environment variables (`STRATA_HY4_EXPERTNET_*`).
    static bool config_from_env(PredictorConfig& out);

private:
    struct DeviceLayer {
        int32_t  src_block = -1;
        int32_t  dst_block = -1;
        uint32_t mode = 0;
        uint32_t rank = 0;
        const void* w1 = nullptr;
        const void* w1_scale = nullptr;
        const void* b1 = nullptr;
        const void* w2 = nullptr;
        const void* w2_scale = nullptr;
        const void* b2 = nullptr;
        const void* whist = nullptr;
        const void* whist_scale = nullptr;
    };

    struct InflightEntry {
        int block = -1;
        int expert = -1;
        void* event = nullptr; // cudaEvent_t
        bool landed = false;
        bool consumed = false;
        bool hit_was_ready = false;
    };

    void prefetch_loop();
    void process_mailbox_slot(int dst_block, const ExpertNetMailboxSlot& snap);

    bool loaded_ = false;
    int device_id_ = 0;
    ExpertNetHeader header_{};
    PredictorConfig cfg_{};

    void* d_weights_ = nullptr;
    std::size_t vram_bytes_ = 0;

    // Device scratch for Variant A/B intermediate activations (preallocated, CUDA-Graph safe).
    int8_t* d_q8_in_ = nullptr;      // [kExpertNetMaxWindowT, hidden_dim]
    float*  d_in_scale_ = nullptr;   // [kExpertNetMaxWindowT]
    int8_t* d_q8_mid_ = nullptr;     // [kExpertNetMaxWindowT, max_rank]
    float*  d_mid_scale_ = nullptr;  // [kExpertNetMaxWindowT]
    float*  d_mid_f32_ = nullptr;    // [kExpertNetMaxWindowT, max_rank]
    int32_t* d_tok_buf_ = nullptr;   // [kExpertNetMaxWindowT]

    // Shared encoder device pointers (Variant B).
    const void* d_w_enc_ = nullptr;
    const void* d_w_enc_scale_ = nullptr;
    const void* d_b_enc_ = nullptr;
    const void* d_w_tok_ = nullptr;
    const void* d_w_tok_scale_ = nullptr;

    std::vector<DeviceLayer> layers_;
    int src_to_variant_a_[kExpertNetMaxBlocks]; // src_block -> index in layers_, or -1
    std::vector<int> variant_b_indices_;        // indices in layers_ for Variant B batch kernel
    DeviceLayer* d_variant_b_layers_ = nullptr; // device array of Variant B layer descriptors

    // Mapped pinned mailbox array [n_blocks].
    ExpertNetMailboxSlot* h_mailbox_ = nullptr;
    ExpertNetMailboxSlot* d_mailbox_ = nullptr;
    ExpertNetMailboxSlot* d_mailbox_dev_ = nullptr; // Pure VRAM mailbox (avoids PCIe stall in compute kernel)
    uint32_t* d_epochs_ = nullptr; // Device-side monotonic epoch counters [n_blocks] (CUDA-Graph safe)
    void* d_w2_packed_ = nullptr;  // Coalesced [rank/4, n_experts] int32 layout for fast sm_86 Stage 2

    // Async prefetch worker and dedicated DMA copy stream.
    PrefetchTarget target_{};
    void* prefetch_stream_ = nullptr; // cudaStream_t
    std::vector<void*> event_pool_;   // cudaEvent_t pool
    std::size_t event_cursor_ = 0;
    std::thread worker_;
    std::atomic<bool> stop_worker_{false};
    std::atomic<bool> worker_running_{false};
    mutable std::mutex inflight_mu_;
    std::vector<InflightEntry> inflight_;
    std::vector<uint32_t> seen_epochs_;

    // Telemetry counters.
    mutable std::mutex stats_mu_;
    PredictorStats stats_{};
};

// Lightweight binary trace recorder for capturing real Hy4.1-Flash training data
// (hidden_state_f16[3072], true_top16[16], block_id, token_id, pos, phase) during forward_prefill.
struct alignas(16) TraceRecordHeader {
    uint32_t magic;       // 0x54524331 ("TRC1")
    int32_t  block_id;
    int32_t  pos;
    int32_t  token_id;
    uint32_t phase;       // 0 = prefill, 1 = decode, 2 = verify
    uint32_t hidden_dim;  // 3072
    uint32_t top_k;       // 16
    uint32_t flags;       // bit 0: hidden is fp16 (uint16_t[hidden_dim])
};

class ExpertTraceDumper {
public:
    ExpertTraceDumper() = default;
    ~ExpertTraceDumper();

    bool open(const std::string& path, int max_tokens);
    void close();
    bool active() const noexcept { return fp_ != nullptr; }

    // Synchronously copies d_hidden (FP32[n_tok, hidden_dim]) and d_ids (INT32[n_tok, top_k])
    // from GPU and appends compact FP16 records to the binary trace file. Opt-in diagnostic only.
    void record_block(int block_id,
                      int base_pos,
                      const int32_t* host_tokens,
                      int n_tok,
                      uint32_t phase,
                      const float* d_hidden,
                      int hidden_dim,
                      const int32_t* d_ids,
                      int top_k,
                      void* stream);

    static ExpertTraceDumper* global_from_env();

private:
    std::mutex mu_;
    void* fp_ = nullptr; // std::FILE*
    int max_tokens_ = 20000;
    int recorded_positions_ = 0;
    int last_pos_counted_ = -1;
    std::vector<float> h_hidden_f32_;
    std::vector<uint16_t> h_hidden_f16_;
    std::vector<int32_t> h_ids_;
};

}  // namespace strata::moe
