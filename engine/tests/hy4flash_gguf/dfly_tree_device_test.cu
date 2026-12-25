// Exercise the same verdict and compaction kernels used by the serving loop.
#include "strata/hy4flash_gguf/dfly_tree.hpp"
#include "strata/kernels/tree_rows.cuh"
#include "strata/hy4flash_gguf/indexer.hpp"
#include <cuda_runtime.h>
#include <climits>
#include <cstring>
#include <memory>
#include <cuda_fp16.h>
#include "strata/kernels/mla_latent_attn.hpp"
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace strata::hy4_flash {
namespace {
#include "dfly_tree.cuh"

#define REQUIRE(ok) do { if (!(ok)) { std::fprintf(stderr, "failed at %d: %s\n", __LINE__, #ok); std::exit(1); } } while (0)
#define CUDA(call) REQUIRE((call) == cudaSuccess)

constexpr int words = 136, dim = 256, ring = 16, vocab = 101;
struct Fixture {
    TreeScratch scratch;
    float logits[8][vocab];
    uint32_t flags[8];
    float conf[8];
    uint32_t recent[ring][words], host[32][words], prefix[32][words], pe[ring][32];
    uint32_t pooled[16][34];
    int32_t counters[2], sel[8][8], visible[8][8];
    float hidden[8][dim], window[12][dim], carry[4][dim], saved[12][dim];
};

__global__ void map_slots(Fixture* f) {
    const auto& t = f->scratch.tree;
    const int i = threadIdx.x, d = threadIdx.y;
    f->visible[i][d] = kernels::tree_slot(t.mask, t.pos, i, t.pos[0] + d);
}

void test(cudaStream_t stream, int width) {
    Fixture* device = nullptr;
    CUDA(cudaMalloc(&device, sizeof(Fixture)));
    TreeScratch* s = &device->scratch;
    TreeKvPlan kv{};
    kv.b[0] = {device->recent[0], device->pe[0], device->host[0], nullptr, device->prefix[0], nullptr, ring - 1};
    kv.lat_words = words;
    kv.pe_words = 32;
    kv.prefix = 17;
    TreeIndexPlan ip{};
    ip.layer[0] = {device->pooled[0], device->window[0], device->carry[0], device->saved[0]};
    ip.counters = device->counters;
    ip.sel[0] = device->sel[0];
    ip.hidden = device->hidden[0];
    ip.kp = 4;
    ip.layers = 1;
    ip.words = 34;
    ip.hidden_width = ip.vg_width = dim;
    ip.n_sel = 8;

    cudaGraph_t graph;
    cudaGraphExec_t exec;
    CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    map_slots<<<1, dim3(8,8), 0, stream>>>(device);
    device_pick_rows(device->logits[0], vocab, width, s->parts, s->pred, stream, 100);
    // Treat the winning ID as top-1 and check the proposal side packet separately.
    alternatives_k<<<std::min(width, 7), 256, 0, stream>>>(device->logits[0], s->pred, vocab,
                                                           device->conf, device->flags, 1, s->proposal);
    tree_walk_k<<<1,1,0,stream>>>(s, 1);
    tree_kv_k<<<1,256,0,stream>>>(s, kv);
    tree_index_k<<<3,256,0,stream>>>(s, ip);
    CUDA(cudaStreamEndCapture(stream, &graph));
    CUDA(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    CUDA(cudaGraphDestroy(graph));

    int runs = 0;
    for (int shape = 0; shape < 4; ++shape)
    for (int base = 12; base < 16; ++base)
    for (int last = 0; last < width; ++last) {
        Fixture f{};
        auto& t = f.scratch.tree;
        t.root(1, base);
        f.scratch.stop[0] = 91;
        for (int i = 1; i < width; ++i) {
            const int p = shape == 0 ? i - 1 : shape == 1 ? (i - 1) / 2 :
                          shape == 2 ? std::max(0, i - 2) : 0;
            REQUIRE(t.append(p, i + 1) == i);
        }
        for (int i = 0; i < width; ++i) {
            f.logits[i][100] = 50;  // excluded by target, present for proposal
            f.conf[i] = .125f * i;
            f.flags[i] = i % 3 == 2;
            f.logits[i][91] = f.logits[i][92] = 5;  // the lowest tied ID stops
            const int slot = (base + i) % ring;
            for (int j = 0; j < words; ++j)
                f.recent[slot][j] = f.host[base+i][j] = f.prefix[base+i][j] = 1000 * i + j;
            for (int j = 0; j < 32; ++j) f.pe[slot][j] = 500 * i + j;
            for (int j = 0; j < 34; ++j) f.pooled[base/4+i][j] = 50 * i + j;
            for (int j = 0; j < dim; ++j)
                f.hidden[i][j] = f.window[base%4+i][j] = 300 * i + j;
            for (int j = 0; j < 8; ++j) f.sel[i][j] = 20 * i + j;
        }
        for (int i = last; i; i = t.parent[i])
            f.logits[t.parent[i]][t.token[i]] = 10;
        for (int d = 0; d < base % 4; ++d)
            for (int j = 0; j < dim; ++j) f.window[d][j] = -1 - d;
        CUDA(cudaMemcpyAsync(device, &f, sizeof(f), cudaMemcpyHostToDevice, stream));
        CUDA(cudaGraphLaunch(exec, stream));
        Fixture got;
        CUDA(cudaMemcpyAsync(&got, device, sizeof(got), cudaMemcpyDeviceToHost, stream));
        CUDA(cudaStreamSynchronize(stream));
        ++runs;
        for (int i = 0; i < std::min(width, 7); ++i) {
            const auto& p = got.scratch.proposal[i];
            REQUIRE(p.id == (f.flags[i] ? -1 : got.scratch.pred[i]));
            REQUIRE(p.confidence == f.conf[i] && p.alt.second == 100 && p.alt.p2 > .99f);
        }
        auto v = got.scratch.verdict;
        REQUIRE(v.path == t.mask[last] && v.accepted == t.depth(last) && v.bonus == 91 && v.stop == 1);
        const int end = base + v.accepted + 1;
        REQUIRE(got.counters[0] == end % 4 && got.counters[1] == end / 4);
        for (int i = 0; i < width; ++i)
            for (int d = 0; d < 8; ++d)
                REQUIRE(got.visible[i][d] == (d > t.depth(i) ? -1 : base + t.ancestor(i,d)));
        for (int d = 0; d <= v.accepted; ++d) {
            const int src = t.ancestor(last, d);
            const int slot = (base+d)%ring, from = (base+src)%ring;
            for (int j = 0; j < words; ++j) {
                REQUIRE(got.recent[slot][j] == f.recent[from][j]);
                REQUIRE(got.host[base+d][j] == f.host[base+src][j]);
                if (base+d < kv.prefix) REQUIRE(got.prefix[base+d][j] == f.prefix[base+src][j]);
            }
            for (int j = 0; j < 32; ++j) REQUIRE(got.pe[slot][j] == f.pe[from][j]);
            if ((base+d+1)%4 == 0)
                for (int j = 0; j < 34; ++j) REQUIRE(got.pooled[(base+d)/4][j] == f.pooled[base/4+src][j]);
            for (int j = 0; j < 8; ++j) REQUIRE(got.sel[d][j] == f.sel[src][j]);
            for (int j = 0; j < dim; ++j) {
                REQUIRE(got.hidden[d][j] == f.hidden[src][j]);
                REQUIRE(got.saved[base%4+d][j] == f.window[base%4+src][j]);
            }
        }
        for (int d = 0; d < end % 4; ++d)
            for (int j = 0; j < dim; ++j)
                REQUIRE(got.carry[d][j] == got.saved[(end/4 - base/4)*4+d][j]);
    }
    CUDA(cudaGraphExecDestroy(exec));
    CUDA(cudaFree(device));
    std::printf("PASS T=%d captures=1 launches=%d\n", width, runs);
}
// Compare every row against an independently materialised T=1 history.
// The SWA ring wraps at the root. The indexed case uses logical positions.
void attention_test(cudaStream_t stream, bool sliding) {
    using namespace kernels;
    constexpr int heads = 16, R = 512, P = 64, tokens = 8, base = 15, cap = 32;
    const int mask = sliding ? 15 : 0;
    struct Buffers {
        DflyTree t;
        alignas(16) float qa[heads * tokens * R], qr[heads * tokens * P];
        __half lat[cap][R], pe[cap][P], linear[cap][R];
        int sel[tokens][cap], pos[cap];
        float out[tokens][heads * R], ref[heads * R];
    };
    Buffers* b;
    CUDA(cudaMalloc(&b, sizeof(*b)));
    auto h = std::make_unique<Buffers>();
    h->t.root(0, base);
    for (int i = 1; i < tokens; ++i) h->t.append((i-1)/2, i);
    for (int i = 0; i < cap; ++i) {
        h->pos[i] = i;
        for (int j = 0; j < R; ++j) h->lat[i][j] = __float2half(float(i * 2 + j % 3));
        for (int j = 0; j < tokens; ++j)
            h->sel[j][i] = i <= h->t.pos[j] && (i >= base || i % 3 == 0) ? i : -1;
    }
    CUDA(cudaMemcpyAsync(b, h.get(), sizeof(*b), cudaMemcpyHostToDevice, stream));
    MlaLatentArgs a{};
    a.n_head = heads; a.n_tok = tokens; a.R = R; a.P = P; a.scale = .0625f;
    a.q_abs = b->qa; a.qa_tok = R; a.qa_head = tokens * R;
    a.q_rope = b->qr; a.qr_tok = heads * P; a.qr_head = P;
    a.type = MlaCacheType::kF16; a.lat = b->lat; a.lat_stride = R;
    a.pe = b->pe; a.pe_stride = P;
    a.n_kv = base + tokens; a.max_kv = cap;
    a.q_pos = b->t.pos; a.tree_mask = b->t.mask;
    a.n_kv_cap_by_qpos = true;
    a.window = sliding ? 8 : 0; a.ring_mask = mask;
    a.kv_pos_linear = sliding;
    a.kv_pos = b->pos;
    a.sel = sliding ? nullptr : b->sel[0];
    a.n_sel = sliding ? 0 : cap; a.sel_tok = cap;
    a.precision = MlaPrecision::kTcFast;
    a.n_split = 1;
    a.out = b->out[0]; a.out_tok = heads * R; a.out_head = R;
    MlaLatentPlan plan{};
    CUDA(mla_latent_plan(a, &plan));
    REQUIRE(plan.tensor_core);
    a.workspace_bytes = std::max<size_t>(64, plan.workspace_bytes);
    CUDA(cudaMalloc(&a.workspace, a.workspace_bytes));
    CUDA(mla_latent_attn(a, stream));
    CUDA(cudaMemcpyAsync(h->out, b->out, sizeof(h->out), cudaMemcpyDeviceToHost, stream));
    CUDA(cudaStreamSynchronize(stream));
    a.n_tok = 1; a.tree_mask = nullptr; a.qa_head = R; a.out = b->ref;
    a.lat = b->linear;
    for (int i = 0; i < tokens; ++i) {
        std::memcpy(h->linear, h->lat, sizeof(h->lat));
        for (int d = 0; d <= h->t.depth(i); ++d) {
            const int dst = base + d, src = base + h->t.ancestor(i, d);
            std::memcpy(h->linear[mask ? dst & mask : dst], h->lat[mask ? src & mask : src], R * 2);
        }
        CUDA(cudaMemcpyAsync(b->linear, h->linear, sizeof(h->linear), cudaMemcpyHostToDevice, stream));
        a.q_pos = b->t.pos + i; a.n_kv = h->t.pos[i] + 1;
        if (!sliding) a.sel = b->sel[i];
        CUDA(mla_latent_attn(a, stream));
        CUDA(cudaMemcpyAsync(h->ref, b->ref, sizeof(h->ref), cudaMemcpyDeviceToHost, stream));
        CUDA(cudaStreamSynchronize(stream));
        REQUIRE(h->ref[0] > 0 && !std::memcmp(h->out[i], h->ref, sizeof(h->ref)));
    }
    CUDA(cudaFree(a.workspace));
    CUDA(cudaFree(b));
    std::printf("PASS %s T=8 versus independent T=1 paths\n", sliding ? "SWA" : "indexed MLA");
}
// A physical row may close a different group from the row at the same
// offset on the main path. Compare both the packed keys and selected token
// positions to serial, independent paths at the end of the 256K cache.
void indexer_test(cudaStream_t stream) {
    constexpr int kd = 128, heads = 16, kp = 4, count = 2048, context = 262144;
    struct Inputs {
        DflyTree tree;
        alignas(16) float x[8][kd], projection[heads][kd][kd], norm[kd], ape[kp][kd], initial[kp][2*kd];
        int sel[8][count], serial[8][count], counters[2];
    };
    auto h = std::make_unique<Inputs>();
    Inputs* b;
    CUDA(cudaMalloc(&b, sizeof(Inputs)));
    for (int j = 0; j < kd; ++j) {
        h->norm[j] = 1.f;
        for (int q = 0; q < heads; ++q) h->projection[q][j][j] = 1.f;
        for (int i = 0; i < 8; ++i) h->x[i][j] = float((j*13 + i*17) % 47 + 1) / 32;
        for (int i = 0; i < kp; ++i) {
            h->ape[i][j] = float(i - 1) / 16;
            h->initial[i][j] = float((j*7 + i*11) % 19 + 1) / 16;
        }
    }
    IndexerCache tree, linear;
    std::string error;
    for (auto* cache : {&tree, &linear}) {
        REQUIRE(indexer_cache_init(*cache, {1}, kd, kp, context, kIdxF16, error));
        CUDA(cudaMemsetAsync(cache->pooled[0], 0, cache->max_pool * kd * sizeof(uint16_t), stream));
    }
    IndexerWeights w{};
    w.attn_k = w.attn_q_b = w.proj = w.value = w.gate = b->projection;
    w.k_norm = w.compressor_norm = b->norm;
    w.ape = b->ape[0];
    void* work;
    CUDA(cudaMalloc(&work, indexer_scratch_bytes(heads, kd, kp, 8, tree.max_pool, count)));
    auto reset = [&](IndexerCache& c) {
        CUDA(cudaMemcpyAsync(c.counters, b->counters, sizeof(b->counters), cudaMemcpyDeviceToDevice, stream));
        CUDA(cudaMemcpyAsync(c.vg[0], b->initial, sizeof(b->initial), cudaMemcpyDeviceToDevice, stream));
    };
    auto select = [&](IndexerCache& c, int start, int row, int n, int* out, const uint8_t* mask) {
        auto p = indexer_plan(count, kp, true, start, n);
        REQUIRE(p.engaged && p.n_sel == count);
        auto* x = b->x[row]; // All projections use the F32 input.
        indexer_select(c, 0, w, p, x, x, x, x, nullptr, kd, kd, heads, 64, n, start,
                       b->tree.pos + row, 10000.f, 1e-6f, out, work, stream, {}, nullptr, mask);
    };
    cudaGraph_t graph;
    cudaGraphExec_t exec = nullptr;
    int closed = 0, recalls = 0;
    for (int shape = 0; shape < 2; ++shape) {
        for (int carry = 0; carry < kp; ++carry) {
            const int base = context - 12 + carry;
            h->counters[0] = carry;
            h->counters[1] = base / kp;
            auto& t = h->tree;
            t.root(0, base);
            for (int i = 1; i < 8; ++i) REQUIRE(t.append(shape ? std::max(0, i - 2) : i - 1, i) == i);
            CUDA(cudaMemcpyAsync(b, h.get(), sizeof(Inputs), cudaMemcpyHostToDevice, stream));
            reset(tree);
            if (!exec) {
                select(tree, base, 0, 8, b->sel[0], b->tree.mask);
                CUDA(cudaStreamSynchronize(stream));
                CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
                select(tree, base, 0, 8, b->sel[0], b->tree.mask);
                CUDA(cudaStreamEndCapture(stream, &graph));
                CUDA(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
                CUDA(cudaGraphDestroy(graph));
            }
            CUDA(cudaGraphLaunch(exec, stream));
            uint16_t keys[8][kd]{}, gold[8][kd]{};
            CUDA(cudaMemcpyAsync(keys, (uint16_t*)tree.pooled[0] + (base/kp)*kd, sizeof(keys),
                                 cudaMemcpyDeviceToHost, stream));
            for (int i = 0; i < 8; ++i) {
                reset(linear);
                for (int d = 0; d <= t.depth(i); ++d) {
                    select(linear, base+d, t.ancestor(i, d), 1, b->serial[i], nullptr);
                    indexer_advance(linear, 1, stream);
                }
                if ((t.pos[i] + 1) % kp == 0)
                    CUDA(cudaMemcpyAsync(gold[i], (uint16_t*)linear.pooled[0] + (t.pos[i]/kp)*kd,
                                         sizeof(gold[i]), cudaMemcpyDeviceToHost, stream));
            }
            CUDA(cudaMemcpyAsync(h->sel, b->sel, sizeof(h->sel), cudaMemcpyDeviceToHost, stream));
            CUDA(cudaMemcpyAsync(h->serial, b->serial, sizeof(h->serial), cudaMemcpyDeviceToHost, stream));
            CUDA(cudaStreamSynchronize(stream));
            for (int i = 0; i < 8; ++i) {
                if ((t.pos[i] + 1) % kp == 0) {
                    REQUIRE(!std::memcmp(keys[i], gold[i], sizeof(keys[i])));
                    ++closed;
                }
                REQUIRE(!std::memcmp(h->sel[i], h->serial[i], sizeof(h->sel[i])));
                for (int id : h->sel[i]) recalls += id >= (base/kp)*kp && id < (t.pos[i]/kp)*kp;
            }
        }
    }
    REQUIRE(closed && recalls);
    CUDA(cudaGraphExecDestroy(exec));
    CUDA(cudaFree(work));
    CUDA(cudaFree(b));
    std::printf("PASS 256K DSA 64 queries, %d closing keys, %d recalled cells, 1 capture\n", closed, recalls);
}
}  // namespace
}  // namespace strata::hy4_flash

int main() {
    cudaStream_t stream;
    CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    for (int w : {1, 2, 4, 8}) strata::hy4_flash::test(stream, w);
    strata::hy4_flash::attention_test(stream, true);
    strata::hy4_flash::attention_test(stream, false);
    strata::hy4_flash::indexer_test(stream);
    CUDA(cudaStreamDestroy(stream));
}
