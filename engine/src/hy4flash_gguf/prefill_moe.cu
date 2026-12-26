// src/hy4flash_gguf/prefill_moe.cu - see include/strata/hy4flash_gguf/prefill_moe.hpp.
#include "strata/hy4flash_gguf/prefill_moe.hpp"

#include "pgemm/prompt_gemm.hpp"
#include "expert_major.hpp"
#include "prefill_profile.hpp"
#ifdef STRATA_HY41_SM86_MOE
#include "own/hy41_moe.hpp"
#endif
#include "strata/hy4flash_gguf/own_decode.hpp"
#include "own/host_alloc.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <cstring>
#include <numeric>

namespace MMQ = strata::hy4_flash::pgemm;

namespace strata::hy4_flash {
namespace {

constexpr int kBlock = 256;

}  // namespace

/// The chunk at which batching starts to pay. Below it an expert sees 16 * n_tok / n_expert tokens on
/// average, so the batched path reads the same weights the same number of times and pays the sort and the
/// staging on top; the scratch is also zero below it, so the two cannot disagree.
const int kMoeBatchMin = 8;

namespace {

unsigned grid_for(long long n) {
    const long long g = (n + kBlock - 1) / kBlock;
    return (unsigned) (g < 1 ? 1 : (g > 65535 ? 65535 : g));
}

// Sort routed rows by expert before grouped MMQ.

/// Count assigned rows by slot because a partial tier can remap expert IDs.
__device__ inline int moe_slot_of(const int32_t* slot_of, int expert, int n_expert) {
    if (slot_of == nullptr) return expert;
    if (expert < 0 || expert >= n_expert) return -1;
    return slot_of[expert];
}

__global__ void route_count_k(const int32_t* __restrict__ ids, int n_ent, int n_expert, int n_slot,
                              const int32_t* __restrict__ slot_of, int32_t* __restrict__ cnt) {
    const int e = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (e >= n_ent) return;
    const int s = moe_slot_of(slot_of, ids[e], n_expert);
    if (s >= 0 && s < n_slot) atomicAdd(&cnt[s], 1);
}

/// The prefix sum, the write cursors and the maximum, in one thread. `n_expert` is 512 here, so a parallel
/// scan would cost more in launch than it saves - and it must agree with the cursors exactly.
__global__ void route_scan_k(const int32_t* __restrict__ cnt, int n_slot, int32_t* __restrict__ bounds,
                             int32_t* __restrict__ cur, int32_t* __restrict__ max_rows) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    int pos = 0, mx = 0;
    for (int x = 0; x < n_slot; ++x) {
        bounds[x] = pos;
        cur[x] = pos;
        pos += cnt[x];
        mx = cnt[x] > mx ? cnt[x] : mx;
    }
    bounds[n_slot] = pos;
    max_rows[0] = mx;
    // Count only rows assigned to this tier.
    max_rows[1] = pos;
}

/// Entry e (= token e/k, pick e%k) takes the next row of its expert's range. `src[r]` is row r's TOKEN,
/// which `mmq::quantize` reads as its gather map; `inv[e]` is entry e's ROW, which the combine reads to
/// find that entry's product.
__global__ void route_scatter_k(const int32_t* __restrict__ ids, int n_ent, int k, int n_expert, int n_slot,
                                const int32_t* __restrict__ slot_of, int32_t* __restrict__ cur,
                                int32_t* __restrict__ src, int32_t* __restrict__ inv,
                                int32_t* __restrict__ row_entry) {
    const int e = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (e >= n_ent) return;
    // Skip invalid expert IDs and experts absent from this tier.
    const int s = moe_slot_of(slot_of, ids[e], n_expert);
    if (s < 0 || s >= n_slot) {
        inv[e] = -1;
        return;
    }
    const int r = atomicAdd(&cur[s], 1);
    src[r] = e / k;
    inv[e] = r;
    if (row_entry != nullptr) row_entry[r] = e;
}

// Counting sort over the small, dense expert domain. There is no need to order
// entries within an expert: the down product writes each original rank once.
__global__ void expert_entries_k(const int32_t* ids, int n, int32_t* cursor, int32_t* entries) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) entries[atomicAdd(cursor + ids[i], 1)] = i;
}

__global__ void gather_quant_k(const uint2* x, const int32_t* entries, int k, int words, uint2* out) {
    const int r = blockIdx.x;
    const uint2* src = x + (long long)(entries[r] / k) * words;
    for (int i = threadIdx.x; i < words; i += blockDim.x) out[(long long)r * words + i] = src[i];
}

/// Apply clamped SwiGLU to the separate gate and up projection buffers.
__global__ __launch_bounds__(kBlock) void swiglu_clamp_rows_k(const float* g,
                                                              const float* __restrict__ u,
                                                              float* h, long long n,
                                                              float limit) {
    for (long long i = blockIdx.x * (long long) blockDim.x + threadIdx.x; i < n;
         i += (long long) gridDim.x * blockDim.x) {
        float gi = g[i], ui = u[i];
        gi = gi < limit ? gi : limit;
        ui = ui < -limit ? -limit : (ui > limit ? limit : ui);
        h[i] = __fdividef(gi, 1.f + __expf(-gi)) * ui;
    }
}

/// Combine the expert outputs in routing-rank order.
__global__ __launch_bounds__(kBlock) void moe_scatter_parts_k(const float* __restrict__ d,
                                                              const int32_t* __restrict__ inv, int width,
                                                              int n_ent, float* __restrict__ parts) {
    const long long n = (long long) width * n_ent;
    for (long long i = blockIdx.x * (long long) blockDim.x + threadIdx.x; i < n;
         i += (long long) gridDim.x * blockDim.x) {
        const int c = (int) (i % width);
        const int e = (int) (i / width);
        const int32_t r = inv[e];
        if (r < 0) continue;
        parts[(long long) e * width + c] = d[(long long) r * width + c];
    }
}

// Scatter only rows produced by this batch. The destination remains the original (token, pick),
// so all batches are combined once in exactly the existing top-k order.
__global__ void moe_scatter_active_k(const float* d, const int32_t* row_entry,
                                      int width, int n_rows, float* parts) {
    const long long n = (long long) width * n_rows;
    for (long long i = blockIdx.x * (long long) blockDim.x + threadIdx.x; i < n;
         i += (long long) gridDim.x * blockDim.x) {
        const int row = (int) (i / width), col = (int) (i % width);
        parts[(long long) row_entry[row] * width + col] = d[i];
    }
}

__global__ __launch_bounds__(kBlock) void moe_combine_rows_k(const float* __restrict__ d,
                                                             const int32_t* __restrict__ inv,
                                                             const float* __restrict__ rw, int k, int width,
                                                             int n_tok, float* __restrict__ latent,
                                                             int accumulate) {
    const long long n = (long long) width * n_tok;
    for (long long i = blockIdx.x * (long long) blockDim.x + threadIdx.x; i < n;
         i += (long long) gridDim.x * blockDim.x) {
        const int c = (int) (i % width);
        const int t = (int) (i / width);
        const int32_t* iv = inv ? inv + (long long) t * k : nullptr;
        const float* w = rw + (long long) t * k;
        // Negative inverse-map entries have no product in the current batch.
        float sum = 0.f;
        bool first = true;
        for (int j = 0; j < k; ++j) {
            const int row = iv ? iv[j] : t * k + j;
            if (row < 0) continue;
            const float v = d[(long long) row * width + c];
            if (first) {
                sum = v * w[j];
                first = false;
            } else {
                sum = __fadd_rn(sum, __fmul_rn(v, w[j]));
            }
        }
        // Accumulate partial-tier batches by their original token and rank.
        if (accumulate) latent[i] += sum;
        else latent[i] = sum;
    }
}

/// One per thread. `MMQ::Context` is stateless today (it once held a fixup pool), and the pinned word is the only
/// thing the host reads back.
struct PlanStorage {
    void* dev = nullptr;
    void* host = nullptr;
    void* xq = nullptr;
    std::size_t bytes = 0, qbytes = 0;
    cudaEvent_t consumed = nullptr;
    bool live = false;
    ~PlanStorage() {
        if (live) cudaEventSynchronize(consumed);
        if (dev) cudaFree(dev);
        if (host) cudaFreeHost(host);
        if (xq) cudaFree(xq);
        if (consumed) cudaEventDestroy(consumed);
    }
};

struct MoeCtx {
    PlanStorage plan;
    std::unique_ptr<MMQ::Context> mctx;
    int32_t* pinned = nullptr;
    ~MoeCtx() {
        if (pinned != nullptr) cudaFreeHost(pinned);
    }
};

std::unique_ptr<MoeCtx>& ctx_slot() {
    static thread_local std::unique_ptr<MoeCtx> c;
    return c;
}

MoeCtx* moe_ctx() {
    std::unique_ptr<MoeCtx>& s = ctx_slot();
    if (s == nullptr) {
        s.reset(new MoeCtx());
        s->mctx = std::make_unique<MMQ::Context>();
        if (cudaHostAlloc((void**) &s->pinned, 64, strata::hy4_flash::own::host_alloc_flags(cudaHostAllocDefault)) != cudaSuccess) {
            s.reset();
            return nullptr;
        }
    }
    return s.get();
}

bool enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_HY4_FLASH_MOE_MMQ");
        return v == nullptr || *v != '0';
    }();
    return on;
}

/// Said once: `pgemm::supported` is false for a weight type the prompt GEMM has no kernel for (or a card below sm_61),
/// and a silent fall back to the per-token loop is an 8x slowdown with no visible cause.
void say_once(const char* why) {
    static bool said = false;
    if (said) return;
    said = true;
    std::fprintf(stderr, "hy4_flash: the prompt's routed experts stay on the per-token matvecs - %s\n", why);
}

std::size_t align16(std::size_t n) { return (n + 15) & ~(std::size_t) 15; }

/// Choose the MMQ tile width from the typical expert's row count.
std::int64_t tile_opt_rows(std::int64_t total_rows, int n_expert, std::int64_t max_rows) {
    // 0 = off (the tile follows `max_rows`, the old behaviour); 1 = the average expert's rows; a value
    // above 1 is used as the row count directly, which is what the sweep below was run with.
    static const int mode = [] {
        const char* v = std::getenv("STRATA_HY4_FLASH_MOE_TILE_OPT");
        return v != nullptr ? std::atoi(v) : -1;   // -1: the measured rule below
    }();
    if (mode == 0 || n_expert <= 0 || total_rows <= 0) return 0;
    std::int64_t want;
    if (mode > 1) {
        want = mode;
    } else if (mode == 1) {
        want = (total_rows + n_expert - 1) / n_expert;
    } else {
        // Round the tile estimate to a supported size in the range 32–128.
        want = (8 * total_rows + 3 * n_expert - 1) / (3 * n_expert);
        want = (want + 7) & ~(std::int64_t) 7;
        if (want < 32) want = 32;
        if (want > 128) want = 128;
    }
    if (want < 8) want = 8;
    return want < max_rows ? want : 0;
}

}  // namespace

bool moe_mmq_usable(int gate_type, int up_type, int down_type, int expert_dim, int expert_ff, int n_tok) {
    if (!enabled()) return false;
    // Below this there is nothing to batch: an expert sees 16 * n_tok / n_expert tokens on average, so at a
    // small chunk the batched path reads the same weights the same number of times and pays the sort and
    // the staging on top.
    if (n_tok <= kMoeBatchMin) return false;
    if (!MMQ::built()) { say_once("this build has no prompt GEMM kernels"); return false; }
    if (!MMQ::supported(gate_type) || !MMQ::supported(up_type) || !MMQ::supported(down_type)) {
        say_once("the prompt GEMM does not cover these expert types here");
        return false;
    }
    if (!MMQ::fits(gate_type, expert_ff) || !MMQ::fits(up_type, expert_ff) ||
        !MMQ::fits(down_type, expert_dim)) {
        say_once("no prompt-GEMM tile for these shapes fits this card's shared memory");
        return false;
    }
    return true;
}

std::size_t latent_moe_mmq_scratch_bytes(int expert_dim, int expert_ff, int n_expert, int k, int n_tok, int row_cap) {
    if (expert_dim <= 0 || expert_ff <= 0 || n_expert <= 0 || k <= 0 || n_tok <= 0) return 0;
    // Match the execution threshold when reserving scratch.
    if (n_tok <= kMoeBatchMin) return 0;
    const std::size_t ent = (std::size_t) n_tok * (std::size_t) k;
    const std::size_t work = row_cap > 0 ? std::min(ent, (std::size_t) row_cap) : ent;
    std::size_t b = 0;
    b += align16((std::size_t) n_expert * 4);        // cnt
    b += align16((std::size_t) n_expert * 4);        // cur
    b += align16((std::size_t) (n_expert + 1) * 4);  // bounds
    b += align16(16);                                // max_rows
    b += align16(ent * 4);                           // src: row -> token
    b += align16(ent * 4);                           // inv: entry -> row
    b += align16(ent * 4);                           // the active row -> (token, pick) map
    b += align16(ent * 4);                           // the identity row map MMQ writes through
    b += align16(MMQ::q8_bytes((std::int64_t) work, expert_dim));   // the activation rows
    b += align16(MMQ::q8_bytes((std::int64_t) work, expert_ff));    // the SwiGLU rows
    b += align16(work * (std::size_t) expert_ff * 4);   // the gate product, which the SwiGLU overwrites
    b += align16(work * (std::size_t) expert_ff * 4);   // the up product
    b += align16(work * (std::size_t) expert_dim * 4);  // the down product
    return b + 256;
}

int moe_group_rows(int k, int n_tok) {
    static const int cap = [] {
        const char* p = std::getenv("STRATA_HY4_FLASH_PREFILL_ROW_PLAN");
        const char* v = std::getenv("STRATA_HY4_FLASH_PREFILL_GROUP_ROWS");
        return p != nullptr && std::atoi(p) != 0 && v != nullptr ? std::max(0, std::atoi(v)) : 0;
    }();
    // At least a complete expert's rows fit; the router chooses each expert at most once per token.
    return cap > 0 && n_tok > kMoeBatchMin ? std::min(k * n_tok, std::max(cap, n_tok)) : 0;
}

std::vector<MoeBatchPlan> moe_prepare_batches(const std::vector<int32_t>& ids,
    const std::vector<MoeBatchSpec>& specs, int n_expert, int k, int n_tok,
    const float* routed_in, int gate_type, int expert_dim, void* stream) {
    const auto st = static_cast<cudaStream_t>(stream);
    const int ent = n_tok * k;
    if (n_tok <= 0 || k <= 0 || n_expert <= 0 || (int) ids.size() != ent)
        throw std::runtime_error("MoE plan: invalid routing shape");
    MoeCtx* mc = moe_ctx();
    if (!mc) throw std::runtime_error("MoE plan: no context");
    PlanStorage& store = mc->plan;
    if (store.live && cudaEventSynchronize(store.consumed) != cudaSuccess)
        throw std::runtime_error("MoE plan: previous consumer failed");
    store.live = false;
    if (!store.consumed && cudaEventCreateWithFlags(&store.consumed, cudaEventDisableTiming) != cudaSuccess)
        throw std::runtime_error("MoE plan: no completion event");
    std::vector<std::vector<int32_t>> by_expert((std::size_t) n_expert);
    for (int i = 0; i < ent; ++i) {
        if (ids[i] < 0 || ids[i] >= n_expert) throw std::runtime_error("MoE plan: expert ID out of range");
        by_expert[(std::size_t) ids[i]].push_back(i);
    }
    std::vector<int32_t> metadata, row_entry, row_src, inverse((std::size_t) ent, -1);
    std::vector<std::size_t> offsets, absolute_offsets, starts;
    std::vector<int32_t> global_to_local;
    std::vector<MoeBatchPlan> plans;
    for (const auto& spec : specs) {
        if (spec.n_slots <= 0 || (int) spec.slot_of.size() != n_expert)
            throw std::runtime_error("MoE plan: invalid slot map");
        std::vector<int32_t> expert_at((std::size_t) spec.n_slots, -1);
        for (int e = 0; e < n_expert; ++e) if (spec.slot_of[e] >= 0) {
            const int slot = spec.slot_of[e];
            if (slot >= spec.n_slots || expert_at[(std::size_t) slot] >= 0)
                throw std::runtime_error("MoE plan: invalid or duplicate slot");
            expert_at[(std::size_t) slot] = e;
        }
        while (metadata.size() % 4) metadata.push_back(0);
        offsets.push_back(metadata.size()); starts.push_back(row_entry.size());
        MoeBatchPlan plan; plan.n_slots = spec.n_slots;
        for (int slot = 0; slot < spec.n_slots; ++slot) {
            metadata.push_back(plan.n_rows);
            const int e = expert_at[(std::size_t) slot];
            if (e < 0) continue;
            const auto& entries = by_expert[(std::size_t) e];
            plan.max_rows = std::max(plan.max_rows, (int) entries.size());
            for (int entry : entries) {
                if (inverse[(std::size_t) entry] >= 0) throw std::runtime_error("MoE plan: duplicate route entry");
                inverse[(std::size_t) entry] = (int32_t) row_entry.size();
                row_entry.push_back(entry); row_src.push_back(entry / k);
                global_to_local.push_back(plan.n_rows); ++plan.n_rows;
            }
        }
        metadata.push_back(plan.n_rows);
        while (metadata.size() % 4) metadata.push_back(0);
        absolute_offsets.push_back(metadata.size());
        for (int slot = 0; slot <= spec.n_slots; ++slot)
            metadata.push_back(metadata[offsets.back() + (std::size_t) slot] + (int32_t) starts.back());
        plan.total_rows = ent; plans.push_back(plan);
    }
    struct ChildView { std::size_t bounds, absolute, row; };
    std::vector<std::vector<ChildView>> child_views(plans.size());
    const int capacity = moe_group_rows(k, n_tok);
    for (std::size_t pi = 0; pi < plans.size(); ++pi) {
        auto& plan = plans[pi]; plan.workspace_rows = capacity;
        if (capacity <= 0 || plan.n_rows <= capacity) continue;
        const std::size_t bo = offsets[pi];
        for (int first = 0; first < plan.n_slots;) {
            while (first < plan.n_slots && metadata[bo + first] == metadata[bo + first + 1]) ++first;
            if (first == plan.n_slots) break;
            const int row0 = metadata[bo + first];
            int end = first + 1;
            if (metadata[bo + end] - row0 > capacity)
                throw std::runtime_error("MoE group: a single expert exceeds row capacity");
            while (end < plan.n_slots && metadata[bo + end + 1] - row0 <= capacity) ++end;
            int last = end;
            while (last > first + 1 && metadata[bo + last] == metadata[bo + last - 1]) --last;
            MoeBatchPlan child;
            child.n_slots = plan.n_slots; child.n_rows = metadata[bo + last] - row0;
            child.weight_base = 0; child.workspace_rows = capacity; child.total_rows = ent;
            // Preserve the parent's MMQ launch geometry. Shrinking n_slots/max_rows changes stream-K
            // partitions and therefore FP32 accumulation order even when each expert is computed whole.
            child.max_rows = plan.max_rows;
            child.tile_rows_hint = tile_opt_rows(plan.n_rows, plan.n_slots, plan.max_rows);
            while (metadata.size() % 4) metadata.push_back(0);
            ChildView view{metadata.size(), 0, starts[pi] + (std::size_t) row0};
            for (int slot = 0; slot <= plan.n_slots; ++slot)
                metadata.push_back(std::clamp(metadata[bo + slot] - row0, 0, child.n_rows));
            while (metadata.size() % 4) metadata.push_back(0);
            view.absolute = metadata.size();
            for (int slot = 0; slot <= plan.n_slots; ++slot)
                metadata.push_back(std::clamp(metadata[bo + slot] - row0, 0, child.n_rows) +
                                   row0 + (int32_t) starts[pi]);
            for (int row = 0; row < child.n_rows; ++row) global_to_local[view.row + (std::size_t) row] = row;
            plan.children.push_back(child); child_views[pi].push_back(view);
            first = end;
        }
    }
    if ((int) row_entry.size() != ent || std::find(inverse.begin(), inverse.end(), -1) != inverse.end())
        throw std::runtime_error("MoE plan: routed entries not fully covered");
    while (metadata.size() % 4) metadata.push_back(0);
    const auto entry_offset = metadata.size(); metadata.insert(metadata.end(), row_entry.begin(), row_entry.end());
    const auto src_offset = metadata.size(); metadata.insert(metadata.end(), row_src.begin(), row_src.end());
    const auto inv_offset = metadata.size(); metadata.insert(metadata.end(), inverse.begin(), inverse.end());
    const auto quant_ids_offset = metadata.size();
    metadata.insert(metadata.end(), global_to_local.begin(), global_to_local.end());
    const auto ident_offset = metadata.size();
    for (int i = 0; i < ent; ++i) metadata.push_back(i);
    const std::size_t need = metadata.size() * sizeof(int32_t);
    if (need > store.bytes) {
        if (store.dev) cudaFree(store.dev);
        if (store.host) cudaFreeHost(store.host);
        store.dev = store.host = nullptr; store.bytes = 0;
        if (cudaMalloc(&store.dev, need) != cudaSuccess ||
            cudaHostAlloc(&store.host, need, strata::hy4_flash::own::host_alloc_flags(cudaHostAllocDefault)) != cudaSuccess)
            throw std::runtime_error("MoE plan: metadata allocation failed");
        store.bytes = need;
    }
    std::memcpy(store.host, metadata.data(), need);
    if (cudaMemcpyAsync(store.dev, store.host, need, cudaMemcpyHostToDevice, st) != cudaSuccess)
        throw std::runtime_error("MoE plan: metadata upload failed");
    // Always record a retirement point, including the exceptional path before MMQ is launched.
    if (cudaEventRecord(store.consumed, st) != cudaSuccess)
        throw std::runtime_error("MoE plan: metadata retirement failed");
    store.live = true;
    auto* data = static_cast<int32_t*>(store.dev);
    static const bool reuse = [] {
        const char* v = std::getenv("STRATA_HY4_FLASH_PREFILL_QUANT_REUSE");
        return v != nullptr && std::atoi(v) != 0;
    }();
    if (reuse) {
        const std::size_t qb = MMQ::q8_bytes(ent, expert_dim);
        if (qb > store.qbytes) {
            if (store.xq) cudaFree(store.xq);
            store.xq = nullptr; store.qbytes = 0;
            if (cudaMalloc(&store.xq, qb) != cudaSuccess) throw std::runtime_error("MoE plan: quant allocation failed");
            store.qbytes = qb;
        }
        MMQ::quantize_scatter(routed_in, data + inv_offset, data + src_offset, store.xq,
                             gate_type, expert_dim, expert_dim, n_tok, k, st);
    }
    for (std::size_t i = 0; i < plans.size(); ++i) {
        plans[i].bounds = data + offsets[i]; plans[i].entries = data + entry_offset + starts[i];
        plans[i].src = data + src_offset + starts[i]; plans[i].identity = data + ident_offset;
        plans[i].absolute_bounds = data + absolute_offsets[i];
        plans[i].quant_ids = data + quant_ids_offset;
        if (reuse) plans[i].xq = store.xq; // MMQ Q8 rows are K-block-major, not independently sliceable rows.
        for (std::size_t j = 0; j < plans[i].children.size(); ++j) {
            auto& child = plans[i].children[j]; const auto& view = child_views[i][j];
            child.bounds = data + view.bounds; child.absolute_bounds = data + view.absolute;
            child.entries = data + entry_offset + view.row; child.src = data + src_offset + view.row;
            child.identity = data + ident_offset; child.quant_ids = data + quant_ids_offset;
            if (reuse) child.xq = store.xq;
        }
    }
    return plans;
}

void moe_finish_batches(void* stream) {
    MoeCtx* mc = moe_ctx();
    if (mc == nullptr || cudaEventRecord(mc->plan.consumed, static_cast<cudaStream_t>(stream)) != cudaSuccess)
        throw std::runtime_error("MoE plan: cannot retire batch consumers");
    mc->plan.live = true;
}

bool latent_moe_experts_mmq(const float* routed_in, const ExpertGroup& grp, int resident_base,
                            int gate_type, int up_type, int down_type, int expert_dim, int expert_ff,
                            int n_expert, int k, int n_tok, const int32_t* ids, const float* rw,
                            float swiglu_clamp, float* latent, void* scratch, std::size_t scratch_bytes,
                            void* stream, const int32_t* slot_of, int n_slot, bool accumulate,
                            float* parts_out, const MoeBatchPlan* plan) {
    if (!moe_mmq_usable(gate_type, up_type, down_type, expert_dim, expert_ff, n_tok)) return false;
    // Use contiguous layer weights for full residency and indexed slots for a partial tier.
    if (plan != nullptr && !plan->children.empty()) {
        for (const auto& child : plan->children) {
            ExpertGroup group = grp;
            group.gate = static_cast<const char*>(group.gate) + (std::size_t) child.weight_base * group.gate_stride;
            group.up = static_cast<const char*>(group.up) + (std::size_t) child.weight_base * group.up_stride;
            group.down = static_cast<const char*>(group.down) + (std::size_t) child.weight_base * group.down_stride;
            if (!latent_moe_experts_mmq(routed_in, group, 0, gate_type, up_type, down_type,
                expert_dim, expert_ff, n_expert, k, n_tok, ids, rw, swiglu_clamp, latent,
                scratch, scratch_bytes, stream, slot_of, child.n_slots, accumulate, parts_out, &child)) return false;
        }
        return true;
    }
    const bool by_slot = slot_of != nullptr;
    if (routed_in == nullptr || ids == nullptr || rw == nullptr || latent == nullptr || scratch == nullptr ||
        stream == nullptr || resident_base < 0 || grp.gate == nullptr || grp.up == nullptr ||
        grp.down == nullptr)
        return false;
    const int n_idx = by_slot ? n_slot : n_expert;
    // The ring may hold fewer slots than there are experts. Every mapped slot in
    // the current batch must be within the launch bounds.
    if (n_idx <= 0) return false;
    const int row_cap = plan != nullptr ? plan->workspace_rows : 0;
    if (scratch_bytes < latent_moe_mmq_scratch_bytes(expert_dim, expert_ff, n_idx, k, n_tok, row_cap))
        return false;
    MoeCtx* mc = moe_ctx();
    if (mc == nullptr) return false;

    const auto st = static_cast<cudaStream_t>(stream);
    const std::size_t ent = (std::size_t) n_tok * (std::size_t) k;
    const std::size_t work = row_cap > 0 ? std::min(ent, (std::size_t) row_cap) : ent;
    char* p = static_cast<char*>(scratch);
    const auto take = [&p](std::size_t bytes) {
        void* at = p;
        p += align16(bytes);
        return at;
    };
    auto* cnt = (int32_t*) take((std::size_t) n_idx * 4);
    auto* cur = (int32_t*) take((std::size_t) n_idx * 4);
    auto* bounds = (int32_t*) take((std::size_t) (n_idx + 1) * 4);
    auto* d_max = (int32_t*) take(16);
    auto* src = (int32_t*) take(ent * 4);
    auto* inv = (int32_t*) take(ent * 4);
    auto* row_entry = (int32_t*) take(ent * 4);
    auto* ident = (int32_t*) take(ent * 4);
    void* xq = take(MMQ::q8_bytes((std::int64_t) work, expert_dim));
    void* hq = take(MMQ::q8_bytes((std::int64_t) work, expert_ff));
    auto* g_out = (float*) take(work * (std::size_t) expert_ff * 4);
    auto* u_out = (float*) take(work * (std::size_t) expert_ff * 4);
    // SwiGLU can overwrite gate because each row is consumed at the same index.
    float* h_out = g_out;
    auto* d_out = (float*) take(work * (std::size_t) expert_dim * 4);

    static const bool active_scatter = [] {
        const char* v = std::getenv("STRATA_HY4_FLASH_PREFILL_ROW_SCATTER");
        return v != nullptr && std::atoi(v) != 0;
    }();
    std::int64_t max_rows = 0, n_row = 0;
    if (plan != nullptr) {
        if (plan->n_slots != n_idx || parts_out == nullptr)
            throw std::runtime_error("MoE plan: batch extent mismatch");
        bounds = plan->bounds; src = plan->src; ident = plan->identity; row_entry = plan->entries;
        max_rows = plan->max_rows; n_row = plan->n_rows;
        if (plan->xq) xq = plan->xq;
    } else {
    // ---- sort the (token, pick) entries by expert, on the device
    if (cudaMemsetAsync(cnt, 0, (std::size_t) n_idx * 4, st) != cudaSuccess) return false;
    route_count_k<<<grid_for((long long) ent), kBlock, 0, st>>>(ids, (int) ent, n_expert, n_idx, slot_of, cnt);
    route_scan_k<<<1, 32, 0, st>>>(cnt, n_idx, bounds, cur, d_max);
    route_scatter_k<<<grid_for((long long) ent), kBlock, 0, st>>>(ids, (int) ent, k, n_expert, n_idx, slot_of,
                                                                 cur, src, inv, active_scatter ? row_entry : nullptr);
    MMQ::iota(ident, (std::int64_t) ent, st);

    // Read back the maximum rows per expert to size the MMQ grid.
    if (cudaMemcpyAsync(mc->pinned, d_max, 8, cudaMemcpyDeviceToHost, st) != cudaSuccess) return false;
    if (cudaStreamSynchronize(st) != cudaSuccess) return false;
    max_rows = (std::int64_t) mc->pinned[0];
    n_row = (std::int64_t) mc->pinned[1];
    if (max_rows <= 0 || n_row <= 0) return false;  // nothing landed: let the caller take the known-good path

    // ---- the activation rows, gathered by `src` as they are quantised


    }
    if (n_row <= 0 || max_rows <= 0 || (std::size_t) n_row > work) return false;
    if (plan == nullptr || plan->xq == nullptr)
        MMQ::quantize(routed_in, src, xq, gate_type, expert_dim, expert_dim, n_row, st);

    // ---- gate and up: two Products over the tier IN PLACE, one per plane. `resident_base` makes the
    // router's own expert id the plane offset (prefill_moe.hpp).
    const auto product = [&](const void* w, int type, std::int64_t rows, std::int64_t cols,
                             std::size_t stride, const void* x, float* dst) {
        MMQ::Product pr;
        pr.w = w;
        pr.type = type;
        pr.w_rows = rows;
        pr.w_cols = cols;
        pr.expert_bytes = stride;
        pr.n = n_idx;
        pr.xq = x;
        pr.bounds = bounds;
        pr.ids = ident;
        pr.total_rows = n_row;
        if (plan != nullptr && plan->xq != nullptr && x == plan->xq) {
            // Shared quantization uses the complete chunk's K-block-major row stride. Absolute bounds
            // select this group's rows, while ids write its gate/up outputs into local scratch rows.
            pr.bounds = plan->absolute_bounds;
            pr.ids = plan->quant_ids;
            pr.total_rows = plan->total_rows;
        }
        pr.max_rows = max_rows;
        // Size the grid for the busiest expert but choose tile width for typical occupancy.
        pr.opt_rows = plan != nullptr && plan->tile_rows_hint >= 0 ? plan->tile_rows_hint
                      : tile_opt_rows(n_row, n_idx, max_rows);
        pr.dst = dst;
        pr.ld_dst = rows;
        mc->mctx->run(pr, st);
    };
    // BY SLOT: the plane base is the pool's, not the block's - `slot_of` already returns a pool-local slot,
    // so adding `resident_base` again would shift every address by a block.
    const std::size_t base_g = by_slot ? 0 : (std::size_t) resident_base * grp.gate_stride;
    const std::size_t base_u = by_slot ? 0 : (std::size_t) resident_base * grp.up_stride;
    const std::size_t base_d = by_slot ? 0 : (std::size_t) resident_base * grp.down_stride;
    product(static_cast<const char*>(grp.gate) + base_g, gate_type,
            expert_ff, expert_dim, grp.gate_stride, xq, g_out);
    product(static_cast<const char*>(grp.up) + base_u, up_type,
            expert_ff, expert_dim, grp.up_stride, xq, u_out);

    // Run SwiGLU and the down projection only for rows present in this batch.
    swiglu_clamp_rows_k<<<grid_for((long long) (n_row * (std::size_t) expert_ff)), kBlock, 0, st>>>(
        g_out, u_out, h_out, (long long) (n_row * (std::size_t) expert_ff), swiglu_clamp);
    MMQ::quantize(h_out, nullptr, hq, down_type, expert_ff, expert_ff, n_row, st);
    product(static_cast<const char*>(grp.down) + base_d, down_type,
            expert_dim, expert_ff, grp.down_stride, hq, d_out);

    // ---- back to token order. `parts_out` means the caller will run the original combine itself once
    // every batch has scattered; see `moe_scatter_parts_k` on why that is not optional.
    if (parts_out != nullptr) {
        if (active_scatter || plan != nullptr)
            moe_scatter_active_k<<<grid_for((long long) expert_dim * n_row), kBlock, 0, st>>>(
                d_out, row_entry, expert_dim, (int) n_row, parts_out);
        else
            moe_scatter_parts_k<<<grid_for((long long) expert_dim * (std::size_t) ent), kBlock, 0, st>>>(
                d_out, inv, expert_dim, (int) ent, parts_out);
    } else {
        moe_combine_rows_k<<<grid_for((long long) expert_dim * n_tok), kBlock, 0, st>>>(
            d_out, inv, rw, k, expert_dim, n_tok, latent, accumulate ? 1 : 0);
    }

    if (plan != nullptr) moe_finish_batches(stream);
    return cudaGetLastError() == cudaSuccess;
}

bool ExpertMajor::fp16() const {
#ifdef STRATA_HY41_SM86_MOE
    return dim == sm86::D && ff == sm86::D && experts == sm86::E && k == sm86::K;
#else
    return false;
#endif
}

bool ExpertMajor::tile_supported(int n) const {
#ifdef STRATA_HY41_SM86_MOE
    if (fp16()) return n >= sm86::FirstMma;
#endif
    return n > kMoeBatchMin;
}

bool ExpertMajor::supports(int gu, int u, int dn) const {
#ifdef STRATA_HY41_SM86_MOE
    if (fp16()) return gu == u && sm86::bytes(gu) && sm86::bytes(dn);
#endif
    return moe_mmq_usable(gu, u, dn, dim, ff, tokens);
}

std::size_t ExpertMajor::layout(void* arena) {
    if (tokens <= 0 || tokens > 65536 || tile <= 0 || tile > tokens || hidden <= 0 || hc <= 0 ||
        dim <= 0 || ff <= 0 || experts <= 0 || experts > 512 || k <= 0 || k > 16 || k > experts)
        throw std::invalid_argument("expert-major: unsupported shape");
    const int n = tokens * k;
    // Bound GEMM scratch even when every token chooses the same expert. Splitting
    // that expert's rows must not release the bank or schedule another upload.
    row_cap = std::min(32768, n);
    std::size_t bytes = 0;
    auto take = [&](std::size_t size) -> void* {
        void* p = arena ? static_cast<char*>(arena) + bytes : nullptr;
        bytes += (size + 255) & ~std::size_t(255);
        return p;
    };
    state = (float*)take(4ull * tokens * hidden * hc);
    post = (float*)take(4ull * tokens * hc);
    shared = (float*)take(4ull * tokens * hidden);
    input = take(peer_stage ? 4ull * tokens * dim :
                 fp16() ? 2ull * tokens * dim : MMQ::q8_bytes(tokens, dim));
    ids = (int32_t*)take(4ull * n);
    weights = (float*)take(4ull * n);
    if (peer_stage) {
        parts = (float*)take(peer_stage);
        latent = (float*)take(4ull * tokens * dim);
        output = (float*)take(4ull * tile * hidden);
        next = (float*)take(4ull * tile * hidden * hc);
        quant = take(MMQ::q8_bytes(tile, dim));
        return bytes;
    }
    counts = (int32_t*)take(4ull * experts);
    starts = (int32_t*)take(4ull * experts);
    entries = (int32_t*)take(4ull * n);
    // A slice can cut one expert. The native path needs one descriptor
    // per 64 rows rounded up separately for each non-empty slot/slice.
    const std::size_t ranges = experts + n / row_cap;
    bounds = (int32_t*)take(4ull * (fp16() ? 3 * (ranges + n/64) : 65 * ranges));
    // Preserve full precision until every picked rank is available. Reducing
    // separately per DMA batch would change the order of floating-point adds.
    parts = (float*)take(4ull * n * dim);
    latent = (float*)take(4ull * tokens * dim);
    // Projection and HC scratch are dead during grouped GEMMs; reuse the region.
    const auto mark = bytes;
    output = (float*)take(4ull * tile * hidden);
    next = (float*)take(4ull * tile * hidden * hc);
    quant = take(MMQ::q8_bytes(tile, dim));
    const auto finish_bytes = bytes;
    bytes = mark;
    if (fp16()) {
        hq = take(2ull * row_cap * ff);
    } else {
        xq = take(MMQ::q8_bytes(row_cap, dim));
        hq = take(MMQ::q8_bytes(row_cap, ff));
        gate = (float*)take(4ull * row_cap * ff);
        up = (float*)take(4ull * row_cap * ff);
    }
    return std::max(finish_bytes, bytes);
}

LatentMoeTile ExpertMajor::view(int at) const {
    const auto offset = peer_stage ? 4ull * at * dim :
                        fp16() ? 2ull * at * dim : MMQ::q8_bytes(at, dim);
    return {ids + at * k, weights + at * k, static_cast<char*>(input) + offset,
            shared + (std::size_t)at * hidden};
}

double ExpertMajor::copy_overlap_ms() const {
    if (!profile || profile->h2d.marks.empty()) return 0;
    // Both consumers use the same trunk stream, so the attention and
    // GEMM intervals do not intersect. Use one device clock for all three
    // series. No per-bank synchronization or host timestamps.
    const auto& dma = profile->h2d.marks;
    auto time = [&](cudaEvent_t e) {
        float ms;
        if (cudaEventElapsedTime(&ms, dma.front(), e) != cudaSuccess)
            throw std::runtime_error("expert-major: cannot read overlap timestamp");
        return double(ms);
    };
    auto intersect = [&](const PrefillProfile::Series& series) {
        const auto& c = series.marks;
        if (c.empty()) return 0.;
        if (c.size()%2 || cudaEventSynchronize(c.back()) != cudaSuccess)
            throw std::runtime_error("expert-major: incomplete compute intervals");
        double sum = 0;
        for (size_t i=0, j=0; i<dma.size() && j<c.size();) {
            const double end = time(dma[i+1]), other = time(c[j+1]);
            sum += std::max(0., std::min(end, other) - std::max(time(dma[i]), time(c[j])));
            if (end <= other) i+=2;
            else j+=2;
        }
        return sum;
    };
    // The caller has already closed and timed the H2D series.
    return intersect(profile->experts) + intersect(profile->attention);
}

std::vector<int32_t> ExpertMajor::histogram(int rows,void* stream) {
    const auto st = static_cast<cudaStream_t>(stream);
    const int n=rows*k;
    if (!st || !counts || rows<=0 || rows>tokens) throw std::runtime_error("expert-major: invalid routing prefix");
    auto check = [](cudaError_t rc) {
        if (rc != cudaSuccess) throw std::runtime_error(std::string("expert-major: ") + cudaGetErrorString(rc));
    };
    std::vector<int32_t> hist(experts);
    check(cudaMemsetAsync(counts, 0, 4ull * experts, st));
    route_count_k<<<grid_for(n), kBlock, 0, st>>>(ids, n, experts, experts, nullptr, counts);
    check(cudaMemcpyAsync(hist.data(), counts, 4ull * experts, cudaMemcpyDeviceToHost, st));
    check(cudaStreamSynchronize(st));
    if (std::accumulate(hist.begin(), hist.end(), 0) != n)
        throw std::runtime_error("expert-major: router id out of range");
    return hist;
}

std::vector<int32_t> ExpertMajor::run(const LatentMoeWeights& w, const int32_t* host_slot,
                                      float clamp, bool full_tier, void* stream) {
    const auto st = static_cast<cudaStream_t>(stream);
    const int width = w.stage_batch_max, n = tokens * k;
    if (!state || !host_slot || !st || !w.stage_resident || width <= 0 || width > 64 ||
        !supports(w.gate_exps_type, w.up_exps_type, w.down_exps_type))
        throw std::runtime_error("expert-major: invalid workspace or missing grouped kernel");
    auto check = [](cudaError_t rc) {
        if (rc != cudaSuccess) throw std::runtime_error(std::string("expert-major: ") + cudaGetErrorString(rc));
    };
    auto hist=histogram(tokens,stream);
    std::vector<int32_t> cursor(experts),cold,hot;
    // A preloaded prefix may no longer match after asynchronous cache
    // restoration. Reuse it only if every key still needs this exact DMA.
    if ((int(early_ids.size())==width || int(early_ids.size())==2*width) && std::all_of(early_ids.begin(),early_ids.end(),
        [&](int e){return hist[e] && host_slot[e]<0;})) {
        cold=early_ids;
        for (int e:cold) cursor[e]=-1;
    }
    early_ids.clear();
    for (int e = 0; e < experts; ++e) if (hist[e]) {
        if (host_slot[e] >= w.stage_resident_slots) throw std::runtime_error("expert-major: invalid tier slot");
        if (cursor[e]<0) continue;
        (host_slot[e] < 0 ? cold : hot).push_back(e);
    }
    // Route before touching the host planes, then overlap bank zero with
    // the CPU sort, tile planning, device scatter and resident products.
    if (!cold.empty()) {
        if (full_tier || !w.stage_plan || !w.stage_experts || !w.stage_release)
            throw std::runtime_error("expert-major: missing DMA pipeline");
        w.stage_plan(w.stage_block, cold.data(), (int)cold.size(), stream, w.stage_user);
    }
    std::sort(hot.begin(), hot.end(), [&](int a, int b) { return host_slot[a] < host_slot[b]; });
    // Keep cold runs in file order for DMA. Only promote the most frequently
    // used keys in this layer's share of the available tier.
    promote.clear();
    if (promotion_limit >= 0) {
        auto ranked = cold;
        const auto keep = std::min(ranked.size(), (std::size_t)promotion_limit);
        std::partial_sort(ranked.begin(), ranked.begin() + keep, ranked.end(), [&](int a, int b) {
            return hist[a] != hist[b] ? hist[a] > hist[b] : a < b;
        });
        promote.assign(experts, 0);
        for (std::size_t j = 0; j < keep; ++j) promote[ranked[j]] = 1;
    }
    // Snapshot the mapping before admissions can turn misses into hits.
    struct Batch { int base, first, size, from, rows, slots; };
    struct Slice { int from, rows, max_rows, offset, tiles = 0; };
    std::vector<Batch> batches;
    std::vector<Slice> slices;
    std::vector<int32_t> meta;
    int total = 0;
    for (bool resident : {true, false}) {
        const auto& order = resident ? hot : cold;
        for (int at = 0; at < (int)order.size();) {
            const int first = at, base = resident ? host_slot[order[at]] : 0;
            int prefix[65] = {}, slots = 0;
            while (at < (int)order.size()) {
                const int e = order[at], s = resident ? host_slot[e] - base : at - first;
                if (s >= width) break;
                if (s < slots) throw std::runtime_error("expert-major: duplicate tier slot");
                while (slots < s) { prefix[slots + 1] = prefix[slots]; ++slots; }
                cursor[e] = total + prefix[s];
                prefix[s+1] = prefix[s] + hist[e];
                ++slots;
                ++at;
            }
            batches.push_back({resident ? base : -1, first, at - first, total, prefix[slots], slots});
            for (int lo = 0; lo < prefix[slots]; lo += row_cap) {
                const int rows = std::min(row_cap, prefix[slots] - lo);
                Slice slice{total + lo, rows, 0, (int)meta.size()};
                int prev = 0;
                for (int j = 0; j <= slots; ++j) {
                    const int x = std::clamp(prefix[j] - lo, 0, rows);
                    if (fp16()) {
                        for (int p = prev; p < x; p += 64) {
                            meta.insert(meta.end(), {j-1, p, std::min(64, x-p)});
                            ++slice.tiles;
                        }
                    } else {
                        slice.max_rows = std::max(slice.max_rows, x - prev);
                        meta.push_back(x);
                    }
                    prev = x;
                }
                slices.push_back(slice);
            }
            total += prefix[slots];
        }
    }
    const std::size_t ranges = experts + n / row_cap;
    if (total != n || meta.size() > (fp16() ? 3 * (ranges + n/64) : 65 * ranges))
        throw std::runtime_error("expert-major: incomplete or oversized plan");
    check(cudaMemcpyAsync(starts, cursor.data(), 4ull * experts, cudaMemcpyHostToDevice, st));
    check(cudaMemcpyAsync(bounds, meta.data(), 4ull * meta.size(), cudaMemcpyHostToDevice, st));
    expert_entries_k<<<grid_for(n), kBlock, 0, st>>>(ids, n, starts, entries);
    MMQ::Context ctx;
    std::size_t si = 0;
    for (const Batch& b : batches) {
        ExpertGroup group = *w.stage_resident;
        if (b.base < 0) {
            const int32_t* unused = nullptr;
            if (!w.stage_experts(w.stage_block, cold.data() + b.first, b.size, &group, &unused, stream, w.stage_user))
                throw std::runtime_error("expert-major: DMA staging failed");
        }
        const auto offset = (std::size_t)std::max(0, b.base);
        if (profile) profile->experts.mark(st);
        for (; si < slices.size() && slices[si].from < b.from + b.rows; ++si) {
            const auto& s = slices[si];
            auto* map = entries + s.from;
#ifdef STRATA_HY41_SM86_MOE
            if (fp16()) {
                static_assert(sizeof(sm86::Tile) == 3 * sizeof(int32_t));
                ExpertGroup planes = group;
                planes.gate = static_cast<const char*>(group.gate) + offset * group.gate_stride;
                planes.up = static_cast<const char*>(group.up) + offset * group.up_stride;
                planes.down = static_cast<const char*>(group.down) + offset * group.down_stride;
                sm86::run_sorted(planes, w.gate_exps_type, w.down_exps_type, input, map,
                    reinterpret_cast<sm86::Tile*>(bounds + s.offset), s.tiles, hq, parts, clamp, st);
                check(cudaGetLastError());
                continue;
            }
#endif
            gather_quant_k<<<s.rows, 128, 0, st>>>((const uint2*)input, map, k,
                (int)(MMQ::q8_bytes(1, dim) / sizeof(uint2)), (uint2*)xq);
            auto product = [&](const void* plane, std::size_t stride, int type, int m, int cols,
                               const void* x, float* out, const int32_t* scatter) {
                MMQ::Product p;
                p.w = static_cast<const char*>(plane) + offset * stride;
                p.expert_bytes = stride; p.type = type; p.w_rows = m; p.w_cols = cols;
                p.n = b.slots; p.xq = x; p.bounds = bounds + s.offset; p.ids = scatter;
                p.total_rows = s.rows; p.max_rows = s.max_rows; p.dst = out; p.ld_dst = m;
                if (!ctx.can_run(p)) throw std::runtime_error("expert-major: grouped product refused");
                ctx.run(p, st);
            };
            product(group.gate, group.gate_stride, w.gate_exps_type, ff, dim, xq, gate, nullptr);
            product(group.up, group.up_stride, w.up_exps_type, ff, dim, xq, up, nullptr);
            const long long elems = (long long)s.rows * ff;
            swiglu_clamp_rows_k<<<grid_for(elems), kBlock, 0, st>>>(gate, up, gate, elems, clamp);
            MMQ::quantize(gate, nullptr, hq, w.down_exps_type, ff, ff, s.rows, st);
            product(group.down, group.down_stride, w.down_exps_type, dim, ff, hq, parts, map);
            check(cudaGetLastError());
        }
        if (profile) profile->experts.mark(st);
        if (b.base < 0) w.stage_release(stream, w.stage_user);
    }
    // Match the chosen ordinary chunk path: complete MMQ has separate multiply/add;
    // staged MMQ uses the rank-ordered FMA combine from decode_misc.cu.
    if (full_tier && !fp16())
        moe_combine_rows_k<<<grid_for((long long)tokens * dim), kBlock, 0, st>>>(
            parts, nullptr, weights, k, dim, tokens, latent, 0);
    else
        own::moe_combine_multi(parts, weights, nullptr, latent, dim, k, tokens, st);
    check(cudaGetLastError());
    return hist;
}

// ---- the attention's per-head projections

namespace {

/// `bounds[g] = g * n_tok`, the group ranges of a batch where every group has the same row count.
__global__ void fill_bounds_k(int32_t* __restrict__ bounds, int n, int n_tok) {
    const int g = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (g < n) bounds[g] = g * n_tok;
}

}  // namespace

namespace {

/// STRATA_HY4_FLASH_GROUPED_MMQ: the per-head batched product, separately from the experts', so the two can be
/// A/B'd apart. They are different shapes and nothing says they have to win or lose together.
bool grouped_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_HY4_FLASH_GROUPED_MMQ");
        return v == nullptr || *v != '0';
    }();
    return on;
}

}  // namespace

bool grouped_mmq_usable(int ggml_type, int n_out, int n_tok) {
    if (!grouped_enabled() || n_tok <= kMoeBatchMin) return false;
    if (!MMQ::built()) { say_once("the per-head products: this build has no prompt GEMM"); return false; }
    if (!MMQ::supported(ggml_type)) {
        static int said = 0;
        if (said++ == 0)
            std::fprintf(stderr, "hy4_flash: the per-head products stay on the matvecs - the prompt GEMM does not cover "
                                 "ggml type %d here\n", ggml_type);
        return false;
    }
    if (!MMQ::fits(ggml_type, n_out)) {
        static int said2 = 0;
        if (said2++ == 0)
            std::fprintf(stderr, "hy4_flash: the per-head products stay on the matvecs - no prompt-GEMM tile for "
                                 "type %d x %d rows fits this card\n", ggml_type, n_out);
        return false;
    }
    return true;
}

std::size_t grouped_mmq_scratch_bytes(int ggml_type, int n_in, int n_group, int n_tok) {
    if (n_in <= 0 || n_group <= 0 || n_tok <= 0) return 0;
    // `n_out` is not known here, so the sizing checks what IS - the switch, the token count, the build and
    // the type - and a shape whose tile does not fit is refused at the launch, which then costs only the
    // scratch. Sizing on `grouped_mmq_usable` would need n_out and would make the two disagree.
    if (!grouped_enabled() || n_tok <= kMoeBatchMin || !MMQ::built()) return 0;
    if (!MMQ::supported(ggml_type)) {
        // Report an unsupported projection when routing diagnostics are enabled.
        static int said = 0;
        if (said++ == 0)
            std::fprintf(stderr, "hy4_flash: a per-head product stays on the matvecs - the prompt GEMM has no kernel "
                                 "for ggml type %d in this build (only Q4_K, Q6_K and Q8_0 have prompt kernels)\n",
                         ggml_type);
        return 0;
    }
    const std::size_t rows = (std::size_t) n_group * (std::size_t) n_tok;
    std::size_t b = 0;
    b += align16((std::size_t) (n_group + 1) * 4);   // bounds
    b += align16(rows * 4);                          // the identity row map
    b += align16(MMQ::q8_bytes((std::int64_t) rows, n_in));
    return b + 128;
}

bool grouped_product_mmq(const void* w, int ggml_type, std::size_t head_stride, const float* x, int n_in,
                         int n_out, int n_group, int n_tok, float* y, void* scratch,
                         std::size_t scratch_bytes, void* stream) {
    if (!grouped_mmq_usable(ggml_type, n_out, n_tok)) return false;
    if (w == nullptr || x == nullptr || y == nullptr || scratch == nullptr || stream == nullptr) return false;
    const std::size_t need = grouped_mmq_scratch_bytes(ggml_type, n_in, n_group, n_tok);
    if (need == 0 || scratch_bytes < need) return false;
    MoeCtx* mc = moe_ctx();
    if (mc == nullptr) return false;

    const auto st = static_cast<cudaStream_t>(stream);
    const std::size_t rows = (std::size_t) n_group * (std::size_t) n_tok;
    char* p = static_cast<char*>(scratch);
    const auto take = [&p](std::size_t bytes) {
        void* at = p;
        p += align16(bytes);
        return at;
    };
    auto* bounds = (int32_t*) take((std::size_t) (n_group + 1) * 4);
    auto* ident = (int32_t*) take(rows * 4);
    void* xq = take(MMQ::q8_bytes((std::int64_t) rows, n_in));

    fill_bounds_k<<<grid_for(n_group + 1), kBlock, 0, st>>>(bounds, n_group + 1, n_tok);
    MMQ::iota(ident, (std::int64_t) rows, st);
    // The activation is ALREADY the rows MMQ wants: `[n_in, n_tok, n_group]` head-major means row
    // (g, t) sits at `x + (g * n_tok + t) * n_in`, so no gather map and no reordering.
    MMQ::quantize(x, nullptr, xq, ggml_type, n_in, n_in, (std::int64_t) rows, st);

    MMQ::Product pr;
    pr.w = w;
    pr.type = ggml_type;
    pr.w_rows = n_out;
    pr.w_cols = n_in;
    pr.expert_bytes = head_stride;
    pr.n = n_group;
    pr.xq = xq;
    pr.bounds = bounds;
    pr.ids = ident;
    pr.total_rows = (std::int64_t) rows;
    pr.max_rows = n_tok;   // every group has the same count, so this is exact and needs no readback
    pr.dst = y;
    pr.ld_dst = n_out;
    mc->mctx->run(pr, st);
    return cudaGetLastError() == cudaSuccess;
}

void prefill_moe_release() { ctx_slot().reset(); }

}  // namespace strata::hy4_flash
