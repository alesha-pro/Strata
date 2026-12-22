// engine/src/nemochonk/nc_engine.hpp - Native Strata multi-GPU + hybrid CPU/GPU engine for Mistral 5 NemoChonk-Nano-95B-A7B.
#pragma once

#include "nc_config.hpp"
#include "nc_cpu_mxfp4.hpp"
#include "nc_kernels.cuh"
#include "nc_safetensors.hpp"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace strata::nemochonk {

// Borrowed for the callback only. Target is a trunk MoE ordinal, not a
// checkpoint layer. Confidence is normalized sigmoid mass, not P(hit).
struct NcExpertHint {
    int target, ahead, row;
    int ids[10];
    float confidence[10];
};
using NcHintSink = void (*)(void*, const NcExpertHint&);

struct NcEngineOpts {
    std::string model_dir;
    std::string dense_quant = "bf16";
    std::string placement = "auto";
    bool tp_replicate_shared = true;
    std::string tp_wire = "fp32";
    int tp_mx_q8 = -1;          // -1 follows q8all or Q6, 0 BF16 or 1 Q8 for routed decode and verification.
    bool tp_wy = true;
    bool tp_pack = true;
    bool tp_pack_relu = false;
    bool tp_parallel = true;
    bool tp_local = true;
    bool tp_wide = true;
    bool tp_wide_verify = true;
    bool tp_measure_launch = false;
    bool tp_rsag = false;
    bool tp_pp_bf16 = false;     // Only the long prefill exchanges.
    int tp_stripes = 32;
    bool graphs = false;
    bool stable = false;
    bool split_fast = false;
    bool split_early_cpu = false;
    int hint_ahead = 1;
    NcHintSink hint_sink = nullptr;
    void* hint_context = nullptr;
    bool split_pipe = false;
    int stage_min = 0;      // 0 disables staging, otherwise minimum prefill batch
    int stage_batch = 48;   // experts per double-buffered staging slab
    int stage_warm = 0;     // maximum replacements per layer per staged chunk
    int cache_warm = 0;     // cumulative prompt heat, D2D limit per staged layer/chunk
    int cache_budget = 0;   // async admissions per Base or draft+verify step, 0 disables
    bool freeze_cache = false; // override all promotion paths, not prefill arithmetic
    bool no_host_pin = false;  // skip cudaHostRegister of the expert host arena (pageable H2D)
    bool exclusive_tiers = false; // VRAM residents keep no host copy; eviction writes victims back to RAM
    bool cpu_q8 = false;
    std::string expert_profile, route_trace;
    int fixed_slots = -1;
    int draft_slots = -1;   // override only the MTP MoE, not trunk placement
    int last_slots = -1;    // override trunk slots on the last split device
    float mtp_floor = 0;    // top-1 probability required to add a verification row
    bool reclaim_prefill = false;
    bool route_packet = false;
    bool split_segments = false;
    bool split_profile = false;
    std::vector<int> gpu_ids = {0};     // e.g. {0} for 1x3090, {0, 1} for 2x3090
    int peer_device = -1;               // >=0: asymmetric Peer Experts GPU (all dense/KV on gpu_ids[0], cold MoE tier on peer_device)
    int peer_direct_signal = -1;        // -1 = read STRATA_PEER_DIRECT_SIGNAL env (default 0), 0 = off, 1 = hardware PCIe mapped flag handoff
    int split_block = -1;               // -1 = auto balanced split across gpu_ids
    int max_ctx = 8192;                 // max KV context length
    int max_chunk = 256;                // max prefill chunk size
    double vram_reserve_gib = 1.25;     // safety VRAM headroom per GPU
    double vram_experts_cap_gib = -1.0; // <0 = use all remaining VRAM after dense+KV+scratch
    int cpu_threads = 0;                // 0 = auto
    int promote_thresh = 3;             // dynamic LRU promote threshold during decode (0 = off/static)
    bool shortcut_overlap = true;       // overlap CPU cold experts with GPU mixer + shared + hot experts
    bool load_mtp = false;              // load mtp_layers.0 + mtp_linear for speculative drafting
    int mtp_depth = 3;                  // split 1..3, TP4 1..5 draft steps
    std::string dump_taps_dir;          // optional directory to dump FP32 layer taps for parity checks
    std::string cvec_file;              // NCV1 projection after each wide residual write
    float cvec_scale = 1.0f;
    int cvec_first = 0, cvec_last = 1000000; // inclusive block indices
    bool quiet = false;
    bool prompt_cache = false;   // serve: a prompt that starts with tokens the engine has already read resumes at a checkpoint (--prompt-cache)
    int cache_step = 256;        // prompt cache: a recent checkpoint every N tokens read for good, on multiples of the chunk; the newest 16
    int cache_coarse = 2048;     // prompt cache: also one checkpoint per block of N tokens; up to 48 (a new conversation that shares a system prompt)
    int cpu_idle_sleep_us = 0;   // > 0: the CPU expert pool sleeps N us between polls once no work came for 20 ms (--cpu-idle-sleep)

    void resolve_freeze() {
        if (freeze_cache) cache_budget = cache_warm = stage_warm = promote_thresh = 0;
    }
};

struct NcStats {
    uint64_t total_expert_lookups = 0;
    uint64_t vram_expert_hits = 0;
    uint64_t peer_expert_hits = 0;
    uint64_t cpu_expert_misses = 0;
    uint64_t lru_promotions = 0;
    uint64_t cache_d2d = 0, cache_submits = 0, cache_commits = 0;
    uint64_t mtp_drafted = 0;
    uint64_t mtp_accepted = 0;
    uint64_t mtp_steps = 0;
    uint64_t cpu_groups = 0, draft_misses = 0, draft_lookups = 0, draft_calls = 0;
    uint64_t widths[4] = {}, reload_bytes = 0;
    double draft_ms = 0, verify_ms = 0, hot_ms = 0, wait_ms = 0, draft_wait_ms = 0;
    uint64_t four_windows = 0, four_misses = 0, four_groups = 0;
    double four_hot_ms = 0, four_verify_ms = 0;

    void reset() {
        *this = NcStats{};
    }
};

struct NcPlacementSummary {
    int num_gpus = 1;
    std::vector<int> gpu_ids;
    std::vector<int> block_start;      // per GPU
    std::vector<int> block_end;        // per GPU (exclusive)
    std::vector<double> dense_gib;     // per GPU
    std::vector<double> kv_state_gib;  // per GPU
    std::vector<double> expert_vram_gib;
    std::vector<int> vram_slots_per_moe;
    double expert_ram_gib = 0.0;
    int total_vram_experts = 0;
    int total_moe_experts = 0;
    int peer_device = -1;
    double peer_expert_vram_gib = 0.0;
    int peer_slots_per_moe = 0;
    int total_peer_experts = 0;
    bool peer_direct_signal = false;
    bool mtp_loaded = false;
};

// One checkpoint of the sequence state for the prompt cache: the position, the draft's own position and the trunk's
// last hidden state, and every GDP block's conv and SSM state. The KV caches are not copied: their first `pos`
// positions are still the ones this state was taken over.
struct NcSeqState {
    int pos = 0, mtp_pos = 0;
    std::vector<unsigned char> gdp, last_h;
};

class NcEngine {
public:
    NcEngine();
    ~NcEngine();

    NcEngine(const NcEngine&) = delete;
    NcEngine& operator=(const NcEngine&) = delete;

    bool load(const NcEngineOpts& opts, std::string& err);
    void unload();

    // Reset sequence state (KV caches, indexer K caches, GDP conv+ssm states, pos=0) and forget the prompt cache.
    void reset_state();

    // Prompt cache (--prompt-cache). `ids` is a prompt. Where it starts with tokens the engine has read since its
    // last reset, the newest checkpoint inside that common prefix is restored and its position is returned; the caller
    // then reads `ids` from there. 0: nothing to reuse, the engine was reset and the whole prompt is read.
    int resume(const std::vector<int>& ids, std::string& err);
    // Prompt cache: take a checkpoint now (the serve loop does it at the end of a reply).
    bool checkpoint(std::string& err);
    bool save_state(NcSeqState& out, std::string& err);
    bool load_state(const NcSeqState& in, std::string& err);

    // Process a batch of tokens (prefill chunk or single decode token).
    // Returns host pointer to FP32 logits for the LAST token in the batch (size vocab_size) if need_logits=true,
    // or runs fast GPU argmax and returns greedy token ID in out_greedy_id.
    bool forward_tokens(const int* token_ids, int T,
                        bool need_full_logits,
                        std::vector<float>* out_last_logits,
                        int* out_greedy_id,
                        std::string& err);

    // Optional MTP draft + target verification step (when load_mtp=true).
    // Given the last accepted token id and the trunk's final normalized hidden state (saved internally),
    // drafts up to `depth` tokens, verifies them in one trunk batch, rolls back state for rejected tokens,
    // and appends all accepted tokens (plus bonus token) to `out_tokens`.
    bool step_mtp_greedy(int last_token, int depth, std::vector<int>& out_tokens, std::string& err);
    bool set_mtp_floor(float floor);

    // Teacher-forced quality check. Run the actual draft+verify graph,
    // expose its first target distribution, and commit exactly one row.
    bool score_mtp(int token,int depth,std::vector<float>& logits,int& best,std::string& err);

    const NcConfig& config() const { return cfg_; }
    const NcPlacementSummary& placement() const { return placement_; }
    const NcStats& stats() const { return stats_; }
    void reset_stats() { stats_.reset(); }
    int cur_pos() const { return cur_pos_; }
    int max_ctx() const { return opts_.max_ctx; }

private:
    bool step_split(int token,int depth,std::vector<int>& out,std::string& err,
                    std::vector<float>* first_logits);
    // Prompt cache
    struct Checkpoint { int pos; NcSeqState state; };
    bool cache_on() const { return opts_.prompt_cache && opts_.cache_step > 0 && !tp_; }
    void track_fed(const int* tokens, int n);
    bool checkpoint_if_due(std::string& err);
    bool push_checkpoint(std::vector<Checkpoint>& list, size_t cap, std::string& err);
    void cache_forget();
    std::vector<int> fed_;                      // every token read for good since the last reset: fed_[i] is at position i
    std::vector<Checkpoint> ck_coarse_, ck_recent_;
    int ck_recent_pos_ = 0;                     // where the newest recent checkpoint was taken
    int ck_serial_ = 0;                         // NC_CACHE_DUMP: the file number of the next checkpoint
    struct Tp;
    std::unique_ptr<Tp> tp_;
    struct Cvec;
    bool load_local(const NcEngineOpts&,int,std::string&,const Cvec* shared_cvec=nullptr);
    struct Impl;
    std::unique_ptr<Impl> impl_;
    NcConfig cfg_;
    NcEngineOpts opts_;
    NcPlacementSummary placement_;
    NcStats stats_;
    int cur_pos_ = 0;
};

}  // namespace strata::nemochonk
