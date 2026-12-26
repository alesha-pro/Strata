// SPDX-License-Identifier: MIT
#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>
#include <stdexcept>

namespace strata::hy4_flash { struct KvCache; }

namespace strata::hy4_flash::peer {

// Called after stable expert placement, before any KV pointers are captured.
bool plan_cache(KvCache& cache, size_t workspace, size_t dense, std::string& err);

struct AttentionTile;
struct SequenceShape;
struct SequenceInput;
struct SequenceOutput;
struct IndexTile {
    const float *queries, *weights;
    const void* pools;
    const int32_t* positions;
    int32_t* selection;
    int format, live, rows, pool, top, cells;
    bool tail;
};

bool indexer_enabled(int rows);

struct MeshUnavailable : std::runtime_error {
    MeshUnavailable() : std::runtime_error("EP peer mesh failed the capability or data check") {}
};

struct Layer {
    int block;
    float clamp;
    int type[3];                  // gate, up, down
    size_t stride[3];
    const uint8_t* data[3];       // mapped GGUF; must outlive the team (CPU misses)
};

struct Stats {
    double routed_ms = 0;
    size_t rank_graphs = 0;
    int slots = 0;
    size_t bytes = 0, staged_bytes = 0, staged_experts = 0;
    size_t cpu_result_bytes = 0, promotions = 0, live_bytes = 0;
    size_t forecast_bytes = 0, forecast_picks = 0, forecast_uploads = 0;
    long gpu_picks = 0, cpu_picks = 0;
};

class Team {
    int ragged_rows_ = 0;
protected:
    struct IndexRange {
        int block = -1, base = 0, capacity = 0;
    } index_range;
    size_t projection_elems = 3072u*16384;
    uint64_t prefix_epoch = 1;
    int completed_prompt = -1;
    bool ragged_window(int rows) const { return rows == ragged_rows_; }
public:
    // Set during construction, before the first peer GEMM. DenseGemm
    // derives the row stripe size (and hence its GEMM shape) from this cap.
    void limit_projection(size_t elems) {
        if (elems && elems < projection_elems) projection_elems = elems;
    }
    void invalidate_prefix() { ++prefix_epoch; completed_prompt = -1; }
    // Only a successful final DFly prompt pass may hand its immutable
    // prefix to the very next verifier. Other sessions invalidate it.
    void complete_prompt(int end) { ++prefix_epoch; completed_prompt = end; }
    // Only the contiguous prefill caller knows the block and absolute base.
    // Bind them for this indexer call, including the no-selection case.
    class IndexPass {
        Team* team;
        IndexRange previous;
    public:
        IndexPass(Team* t, int block, int base, int capacity)
            : team(t), previous(t ? t->index_range : IndexRange{}) {
            if (t) t->index_range = {block,base,capacity};
        }
        ~IndexPass() { if (team) team->index_range = previous; }
        IndexPass(const IndexPass&) = delete;
        IndexPass& operator=(const IndexPass&) = delete;
    };
    // A layer's MoE callback receives a row count but carries no slot
    // metadata. Only an explicitly bound decode pass can opt into splitting.
    class RaggedPass {
        Team* team;
        int previous;
    public:
        RaggedPass(Team* t, int rows) : team(t && rows > 8 && rows <= 16 ? t : nullptr),
            previous(team ? team->ragged_rows_ : 0) {
            if (team) team->ragged_rows_ = rows;
        }
        ~RaggedPass() { if (team) team->ragged_rows_ = previous; }
        RaggedPass(const RaggedPass&) = delete;
        RaggedPass& operator=(const RaggedPass&) = delete;
    };
    // Set up once per model. No CUDA work on the default path.
    static std::unique_ptr<Team> create(int ranks, const std::vector<Layer>& layers, size_t primary_budget,
                                        std::array<size_t,4> dense_bytes = {}, int chunk = 2048,
                                        size_t primary_workspace = 0);
    virtual ~Team() = default;
    virtual void moe(int block, const float* x, const int32_t* ids, const float* weights,
                     float* latent, int rows, void* stream, const float* hidden = nullptr) = 0;
    // Output-row TP: exact same per-row dot product, no split of a quantization block.
    // TP=2 also accepts block -1, shared=false for the 3072 x 120832 vocabulary.
    virtual bool project(int block, bool shared, int type, const void* weight, const void* q8,
                         float* out, int in, int cols, int rows, void* stream) = 0;
    virtual bool project_prompt(int block, int type, const void* weight, const uint16_t* input,
                                float* output, int in, int cols, int rows, void* stream) = 0;
    // Called outside capture. An interrupted verification sequence must
    // reload its KV prefix, even at a previously captured position.
    virtual void verifier_prefix(bool active, int base, void* stream) = 0;
    virtual void attend(const AttentionTile& tile, void* stream) = 0;
    virtual bool plan_sequence(const SequenceShape& shape) = 0;
    virtual void project_sequence(const SequenceInput& input, void* stream) = 0;
    virtual void sequence(const AttentionTile& tile, const SequenceOutput& output, void* stream) = 0;
    virtual void index(const IndexTile& tile, void* stream) = 0;
    // Capture after the last join. Read status only after synchronizing the
    // replay stream. Standalone callers keep the full per-rank drain.
    virtual void capture_steps(void* stream) = 0;
    virtual void cancel_steps() noexcept = 0;
    virtual void capture_status(void* stream) = 0;
    virtual Stats finish(int replay_rows = 0, bool captured_status = false) = 0;
};

}  // namespace strata::hy4_flash::peer
