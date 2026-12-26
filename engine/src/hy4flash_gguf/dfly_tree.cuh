// Included in dfly.cu's private namespace.
#include "gpu_pick.cuh"

struct TreeProposal {
    DflyAlternative alt;
    int32_t id;
    float confidence;
};

// The graph owns no capture-row pointer. Refresh this descriptor on each
// replay, including the first proposal after parking or rollback.
struct DraftSource {
    int base;
    const float* hidden;
    const int32_t* sel[5];
};

struct DraftHost {
    DraftSource source;
    TreeProposal proposal[7];
    TreeCommit verdict;
    int stop[32];
};

struct TreeScratch {
    DraftSource source;
    DflyTree tree;
    TreeProposal proposal[7];
    PickPart parts[8 * 64];
    int pred[8], stop[32];
    TreeCommit verdict;
};

__global__ void prepare_draft_k(const DraftSource* src, int* pos, int* pq, int heads, int rows,
                                float* hidden, int n, int* sel, int count, int stride) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < rows) {
        pos[i] = src->base + i;
        pq[i] = src->base + i + 1;
    }
    if (i < rows * heads) pq[rows + i] = i / rows;
    if (i < n) hidden[i] = src->hidden[i];
    if (i < 5 * count) {
        const int layer = i / count, j = i % count;
        sel[layer * stride + j] = src->sel[layer][j];
    }
}

__global__ void linear_packet_k(const int* ids, const float* confidence, const uint32_t* flags,
                                int blocks, TreeProposal* out) {
    const int j = blockIdx.x;
    const bool bad = __any_sync(0xffffffff, threadIdx.x < blocks && flags[j * blocks + threadIdx.x]);
    if (!threadIdx.x) out[j] = {{}, bad ? -1 : ids[j], confidence[j]};
}

__global__ void alternatives_k(const float* logits, const int* best, int vocab, const float* confidence,
                               const uint32_t* flags, int blocks, TreeProposal* out) {
    __shared__ float sums[256], values[256];
    __shared__ int ids[256];
    const int j = blockIdx.x, lane = threadIdx.x;
    const int id = best[j];
    if (id < 0 || id >= vocab) {
        if (!lane) out[j] = {{-1, 0.f, 0.f}, -1, 0.f};
        return;
    }
    const float* row = logits + j * vocab;
    const float peak = row[id];
    float sum = 0, alt = -INFINITY;
    int second = vocab;
    for (int i = lane; i < vocab; i += 256) {
        const float v = row[i];
        sum += __expf(v - peak);
        if (i != id && v > alt) { alt = v; second = i; }
    }
    sums[lane] = sum;
    values[lane] = alt;
    ids[lane] = second;
    for (int d = 128; d; d >>= 1) {
        __syncthreads();
        if (lane < d) {
            sums[lane] += sums[lane + d];
            const float v = values[lane + d];
            if (v > values[lane] || (v == values[lane] && ids[lane + d] < ids[lane])) {
                values[lane] = v;
                ids[lane] = ids[lane + d];
            }
        }
    }
    if (!lane) {
        bool valid = true;
        for (int i = 0; i < blocks; ++i) valid &= flags[j * blocks + i] == 0;
        out[j].id = valid ? id : -1;
        out[j].confidence = confidence[j];
        out[j].alt.second = ids[0];
        out[j].alt.p1 = 1.f / sums[0];
        out[j].alt.p2 = __expf(values[0] - peak) / sums[0];
    }
}

__global__ void tree_walk_k(TreeScratch* s, int stops) {
    s->verdict = walk_dfly_tree(s->tree, s->pred, s->stop, stops);
}

// One thread owns the same word in every row, including across wrap.
// Source rows are strictly increasing and never below their destination.
struct TreeKvPlan {
    struct Block {
        uint32_t *lat, *pe, *host_lat, *host_pe, *prefix_lat, *prefix_pe;
        int mask;
    } b[64];
    int lat_words, pe_words, prefix;
};
static_assert(sizeof(TreeKvPlan) < 4000);

__device__ void move_kv(uint32_t* data, uint32_t* host, uint32_t* prefix, int n, int mask,
                        int prefix_len, int dst, int src) {
    const int from = mask ? src & mask : src;
    const int to = mask ? dst & mask : dst;
    for (int j = threadIdx.x; j < n; j += blockDim.x) {
        const uint32_t word = data[from * n + j];
        data[to * n + j] = word;
        if (host) host[dst * n + j] = word;
        if (prefix && dst < prefix_len) prefix[dst * n + j] = word;
    }
}

__global__ void tree_kv_k(const TreeScratch* s, TreeKvPlan plan) {
    const TreeCommit v = s->verdict;
    if (v.stop < 0) return;
    const auto& b = plan.b[blockIdx.x];
    const int base = s->tree.pos[0];
    for (int d = 1; d <= v.accepted; ++d) {
        const int src = kernels::tree_row(v.path, d);
        if (src == d) continue;
        move_kv(b.lat, b.host_lat, b.prefix_lat, plan.lat_words, b.mask, plan.prefix, base+d, base+src);
        move_kv(b.pe, b.host_pe, b.prefix_pe, plan.pe_words, b.mask, plan.prefix, base+d, base+src);
    }
}

struct TreeIndexPlan {
    struct Layer { uint32_t* pooled; float *window, *carry, *verify; } layer[64];
    int32_t *counters, *sel[64];
    float* hidden;
    int kp, words, vg_width, layers, hidden_width, n_sel;
};

template <class T>
__device__ void compact_rows(T* p, int width, TreeCommit v) {
    for (int j = threadIdx.x; j < width; j += blockDim.x)
        for (int d = 1; d <= v.accepted; ++d)
            p[d * width + j] = p[kernels::tree_row(v.path, d) * width + j];
}

__global__ void tree_index_k(const TreeScratch* s, TreeIndexPlan plan) {
    const TreeCommit v = s->verdict;
    if (v.stop < 0) return;
    const int l = blockIdx.x, kp = plan.kp, base = s->tree.pos[0], end = base + 1 + v.accepted;
    if (l == plan.layers) {
        compact_rows(plan.hidden, plan.hidden_width, v);
        if (!threadIdx.x) {
            plan.counters[0] = end % kp;
            plan.counters[1] = end / kp;
        }
        return;
    }
    if (l > plan.layers) {
        compact_rows(plan.sel[l - plan.layers - 1], plan.n_sel, v);
        return;
    }
    const auto& p = plan.layer[l];
    const int carry = base % kp, rows = carry + v.accepted + 1;
    uint32_t* pools = p.pooled + base / kp * plan.words;
    for (int j = threadIdx.x; j < plan.words; j += blockDim.x)
        for (int g = 0; g < rows / kp; ++g) {
            const int src = kernels::tree_row(v.path, (g + 1) * kp - 1 - carry);
            pools[g * plan.words + j] = pools[src * plan.words + j];
        }
    const int w = plan.vg_width;
    compact_rows(p.window + carry * w, w, v);
    for (int j = threadIdx.x; j < w; j += blockDim.x) {
        if (p.verify)
            for (int d = 0; d < rows; ++d) p.verify[d * w + j] = p.window[d * w + j];
        for (int d = 0; d < end % kp; ++d)
            p.carry[d * w + j] = p.window[(rows - end % kp + d) * w + j];
    }
}
