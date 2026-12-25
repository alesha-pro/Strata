// Exercise the real five-layer drafter without loading any trunk experts.
// E/O come from the target. Hidden states, KV and sparse selections are synthetic.
#include "strata/artifact/gguf_reader.hpp"
#include "strata/hy4flash_gguf/dfly_loop.hpp"
#include "strata/hy4flash_gguf/conversation_cache.hpp"
#include "strata/hy4flash_gguf/serve.hpp"
#include "strata/hy4flash_gguf/forward.hpp"
#include "strata/hy4flash_gguf/geometry.hpp"
#include "strata/hy4flash_gguf/indexer.hpp"
#include "strata/hy4flash_gguf/kv_cache.hpp"
#include "strata/hy4flash_gguf/mat.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

using namespace strata::hy4_flash;

namespace {
DflyTargetWeights fixture;
void require(bool ok, const std::string& why) {
    if (!ok) throw std::runtime_error(why);
}
void gpu(cudaError_t rc) { require(rc == cudaSuccess, cudaGetErrorString(rc)); }

struct Weight {
    void* data = nullptr;
    ~Weight() { if (data) cudaFree(data); }
    void read(const strata::GgufFile& f, const char* key, int& type, std::vector<int64_t>& shape) {
        const auto* t = f.find(key);
        require(t != nullptr, key);
        const auto size = tensor_payload_bytes(*t);
        const auto payload = f.file_size() - f.data_start();
        require(size && t->offset <= payload && size <= payload - t->offset, key);
        shape.assign(t->shape.begin(), t->shape.end());
        type = t->type;
        gpu(cudaMalloc(&data, size));
        gpu(cudaMemcpy(data, f.tensor_data(*t), size, cudaMemcpyHostToDevice));
    }
};

// Rewind through every possible incomplete index pool near the 256K edge.
void check_carry() {
    IndexerCache idx;
    std::string err;
    constexpr int dim = 128, row = 2 * dim, end = 262143, start = (end - 8) / 4 * 4;
    require(indexer_cache_init(idx, {1, 1}, dim, 4, 262144, err), err);
    std::vector<float> rows((end - start) * row);
    std::vector<void*> windows(2);
    for (int layer = 0; layer < 2; ++layer) {
        for (int i = 0; i < (int) rows.size(); ++i) rows[i] = float(i + 10000 * layer);
        gpu(cudaMalloc(&windows[layer], rows.size() * sizeof(float)));
        gpu(cudaMemcpy(windows[layer], rows.data(), rows.size() * sizeof(float), cudaMemcpyHostToDevice));
    }
    for (int pos = end - 8; pos <= end; ++pos) {
        idx.valid_pos = end;
        require(indexer_restore_window(idx, windows, start, end, pos, err), err);
        int pair[2]{};
        gpu(cudaMemcpy(pair, idx.counters, sizeof(pair), cudaMemcpyDeviceToHost));
        require(idx.valid_pos == pos && idx.carry == pos % 4 && idx.n_pool == pos / 4 &&
                pair[0] == idx.carry && pair[1] == idx.n_pool, "carry counters");
        for (int layer = 0; layer < 2; ++layer) {
            gpu(cudaMemcpy(rows.data(), idx.vg[layer], idx.carry * row * sizeof(float), cudaMemcpyDeviceToHost));
            for (int i = 0; i < idx.carry * row; ++i)
                require(rows[i] == float(10000 * layer + (pos - idx.carry - start) * row + i), "carry row");
        }
    }
    for (void* p : windows) gpu(cudaFree(p));
    std::puts("PASS DSA carry and counters for retained input lengths 0..8");
}
}  // namespace

// The test build redirects the drafter's target accessor here. No engine
// entry point can bypass the production residency checks.
namespace strata::hy4_flash {
bool dfly_fixture_weights(const DenseResidency&, DflyTargetWeights& out, std::string&) {
    out = fixture;
    return true;
}
}

// Deterministic target for the request loop. Store a token marker per KV row,
// pooled key and pending index row. Re-read all live markers after each rewind.
namespace {
IndexerCache* current_idx;
int next_id(int token) { return (token + 1) % 1024; }
}

namespace strata::hy4_flash {
bool dfly_fixture_complete(const DenseResidency&) { return true; }
IndexerCache* dfly_fixture_indexer(DenseResidency&) { return current_idx; }

static int marker_block(const KvCache& cache) {
    if (!cache.swa_ring_cap) return 0;
    for (int b = 0; b < cache.n_blocks; ++b)
        if (cache.is_swa_ring(b)) return b;
    throw std::runtime_error("missing sliding attention block");
}

bool dfly_fixture_forward(const std::string&, const Geometry& g, const std::string&,
                          const std::vector<int32_t>& input, std::vector<float>& logits,
                          std::string& err, const ForwardOptions& opt) {
    auto& cache = *opt.cache;
    auto& idx = *current_idx;
    auto& cap = *opt.dfly;
    const int base = cache.len, end = base + (int) input.size(), dim = idx.key_dim;
    const auto& history = *opt.history;
    require(base == idx.valid_pos && idx.carry == base % 4 && idx.n_pool == base / 4, "position mismatch");
    std::vector<int> ids(history.begin(), history.begin() + base);
    ids.insert(ids.end(), input.begin(), input.end());
    std::vector<int> markers(end);
    const int b = marker_block(cache);
    const int ring = cache.swa_ring_cap, cap_rows = cache.cap_of(b);
    const int live = ring ? std::max(0, base - cache.swa_window) : 0;
    for (auto region : {std::make_pair(cache.kv_cmpr[b], kv_cache_lat_row_bytes(cache.kv_lora, kKvQ8)),
                        std::make_pair(cache.k_pe[b], kv_cache_pe_row_bytes(cache.n_rot, kKvQ8))}) {
        for (int at = live; at < end;) {
            const int slot = at % cap_rows;
            auto* data = static_cast<char*>(region.first) + slot * region.second;
            const int rows = std::min((at < base ? base : end) - at, cap_rows - slot);
            if (at < base)
                gpu(cudaMemcpy2D(markers.data() + at, 4, data, region.second, 4, rows, cudaMemcpyDeviceToHost));
            else
                gpu(cudaMemcpy2D(data, region.second, ids.data() + at, 4, 4, rows, cudaMemcpyHostToDevice));
            at += rows;
        }
        require(std::equal(markers.begin() + live, markers.begin() + base, ids.begin() + live), "stale KV or RoPE");
    }
    const int start = base - base % 4;
    cap.has_window = opt.exact_columns;
    cap.n_rows = cap.has_window ? (int) input.size() : 1;
    cap.pos_begin = end - cap.n_rows;
    cap.win_start = start;
    cap.win_rows = end - start;
    cap.valid = true;
    ++cap.generation;
    gpu(cudaMemset(cap.hidden, 0, cap.n_rows * g.hidden_dim * sizeof(float)));
    cap.engaged = base >= 2048;
    if (cap.engaged) {
        cap.n_sel = 2048;
        std::vector<int32_t> sel(2048 * cap.n_rows);
        for (int i = 0; i < (int) sel.size(); ++i) sel[i] = i % 2048;
        for (auto* p : cap.sel) gpu(cudaMemcpy(p, sel.data(), sel.size() * 4, cudaMemcpyHostToDevice));
    }
    const auto pool_row = indexer_pool_row_bytes(dim, idx.format);
    for (int l = 0; l < idx.n_layers; ++l) {
        gpu(cudaMemcpy2D(markers.data(), 4, idx.pooled[l], pool_row, 4, idx.n_pool, cudaMemcpyDeviceToHost));
        for (int i = 0; i < idx.n_pool; ++i) require(markers[i] == ids[4 * i], "stale pooled key");
        gpu(cudaMemcpy2D(markers.data(), 4, idx.vg[l], 2 * dim * 4, 4, idx.carry, cudaMemcpyDeviceToHost));
        for (int i = 0; i < idx.carry; ++i) require(markers[i] == ids[start + i], "stale carry");
        gpu(cudaMemcpy2D(idx.pooled[l], pool_row, ids.data(), 16, 4, end / 4, cudaMemcpyHostToDevice));
        gpu(cudaMemcpy2D(idx.vg[l], 2 * dim * 4, ids.data() + end - end % 4, 4, 4, end % 4, cudaMemcpyHostToDevice));
        if (cap.has_window)
            gpu(cudaMemcpy2D(cap.vg[l], 2 * dim * 4, ids.data() + start, 4, 4, end - start, cudaMemcpyHostToDevice));
    }
    idx.valid_pos = cache.len = end;
    idx.carry = end % 4;
    idx.n_pool = end / 4;
    const int counters[] = {idx.carry, idx.n_pool};
    gpu(cudaMemcpy(idx.counters, counters, sizeof(counters), cudaMemcpyHostToDevice));
    logits.assign(cap.n_rows * g.vocab_size, 0);
    for (int j = 0; j < cap.n_rows; ++j)
        logits[j * g.vocab_size + next_id(ids[cap.pos_begin + j])] = 10;
    err.clear();
    return true;
}
}  // namespace strata::hy4_flash

static void two_turn(const Geometry& g, const char* dp, DenseResidency& dense, KvCache& cache) {
    ForwardOptions fo;
    fo.dense = &dense;
    fo.cache = &cache;
    ServeState ss;
    ss.g = &g;
    ss.cache = &cache;
    ss.fo = &fo;
    DflyRuntime rt;
    std::string err;
    require(dfly_runtime_init(rt, g, err), err);
    IndexerCache idx;
    current_idx = &idx;
    const int prefix = cache.swa_ring_cap ? cache.swa_ring_cap - 20 : 0;
    const int b = marker_block(cache);
    require(indexer_cache_init(idx, std::vector<int32_t>(rt.win.n_idx_layers, 1), g.idx_key_dim, 4, 8192, err), err);
    const auto pool_row = indexer_pool_row_bytes(idx.key_dim, idx.format);
    setenv("STRATA_HY4_FLASH_SUFFIX", "1", 1);
    setenv("STRATA_HY4_FLASH_DFLY_PROPOSAL_GRAPH", "1", 1);
    struct Observer : IExpertPredictor, EngramProvider {
        int calls = 0;
        KvCache* active = nullptr;
        bool gather(const EngramBatch&, std::string&) override { return false; }
        void lookahead(const RouteTap&) override {}
        void prefetch(const DraftLookahead& b) override {
            require(b.history.size() == (size_t) active->len + 1 && b.history.back() == b.inputs.front(),
                    "lookahead alignment");
            ++calls;
        }
    } predictor, engram;
    predictor.active = engram.active = &cache;
    Hooks hooks;
    hooks.predictor = &predictor;
    hooks.engram = &engram;
    fo.hooks = &hooks;
    for (int reject = 0; reject <= 7; ++reject) {
        ConversationCache sessions(256, 1);
        cache.len = idx.valid_pos = prefix;
        idx.n_pool = prefix / 4;
        idx.carry = 0;
        std::vector<int32_t> conversation(prefix, 0);
        auto clear = [&](int byte) {
            gpu(cudaMemset(cache.kv_cmpr[b], byte, cache.cap_of(b) * kv_cache_lat_row_bytes(cache.kv_lora, kKvQ8)));
            gpu(cudaMemset(cache.k_pe[b], byte, cache.cap_of(b) * kv_cache_pe_row_bytes(cache.n_rot, kKvQ8)));
            for (auto p : idx.pooled) gpu(cudaMemset(p, byte, (prefix / 4 + 7) * pool_row));
        };
        clear(0);
        for (int turn : {0, 1}) {
            const int anchor = 100 + 300 * turn;
            for (int i = -4; i <= 7; ++i) conversation.push_back(anchor + i + (i == reject + 1 ? 21 : 0));
            for (int i = -4; i < 0; ++i) conversation.push_back(anchor + i);
            if (turn) {
                const auto reused = sessions.resume(ss, nullptr, {}, conversation, true);
                require(reused == prefix + 28 && cache.len == reused, "session restore length");
            }
            DflyRequest req;
            req.prompt = &conversation;
            req.k_max = 7;
            req.max_new = 14;
            req.draft_path = dp;
            req.tail_last_row_only = true;
            req.sampler.temperature = 0;
            std::vector<int32_t> out;
            DflyStats stats;
            const auto result = dfly_generate("", g, "", fo, dense, cache, rt, req, out, stats, err);
            require(result == DflyFinish::length, err);
            require(stats.copied_rounds && stats.kr[{7, reject}] && !stats.fallbacks, "missing rejection position");
            require(out.size() == 14, "short output");
            int token = conversation.back();
            for (int id : out) {
                token = next_id(token);
                require(id == token, "greedy mismatch");
            }
            conversation.insert(conversation.end(), out.begin(), out.end());
            if (!turn) {
                require(sessions.resume(ss, nullptr, conversation, {1, 2, 3, 4}, true) == 0, "park turn one");
                clear(0xff);
                cache.len = 0;
            }
        }
    }
    require(predictor.calls > 16 && predictor.calls == engram.calls, "missing lookahead on neural fallback");
    if (prefix) {
        // Rejected rows at [4105,4112) overwrite the head of the ring.
        // 528 is still safe, 524 is not, even after a previous partial rewind.
        ConversationCache live_only(0, 0);
        std::vector<int32_t> ids(4105, 1);
        cache.len = 4105;
        int layer = 0;
        while (layer < cache.n_blocks && !cache.is_dsa_tiered(layer)) ++layer;
        require(layer < cache.n_blocks, "missing tiered DSA block");
        *static_cast<unsigned char*>(cache.host_kv_cmpr[layer]) = 0x73;
        gpu(cudaMemset(cache.kv_cmpr[layer], 0xc1, 1));
        const int retained = live_only.resume(ss, nullptr, ids, std::vector<int32_t>(529, 1), true);
        require(retained == 528, "lost safe ring prefix");
        unsigned char marker = 0;
        gpu(cudaMemcpy(&marker, cache.kv_cmpr[layer], 1, cudaMemcpyDeviceToHost));
        require(marker == 0x73, "stale DSA hot ring on live rewind");
        cache.len = retained;
        require(!live_only.resume(ss, nullptr, ids, std::vector<int32_t>(525, 1), true),
                "unsafe repeated SWA rewind");
        ConversationCache parked(256, 1);
        cache.len = idx.valid_pos = 4105;
        require(!parked.resume(ss, nullptr, ids, {2, 3}, true), "expected parking");
        cache.len = 0;
        require(!parked.resume(ss, nullptr, {}, std::vector<int32_t>(525, 1), true),
                "unsafe parked SWA rewind");
        require(parked.resume(ss, nullptr, {}, std::vector<int32_t>(529, 1), true) == 528,
                "lost safe parked prefix");
    }
    current_idx = nullptr;
    std::printf("PASS synthetic greedy turns 1/2, parked session, reject 0..6 and full match, 224 IDs, ring=%d\n",
                cache.swa_ring_cap);
}

void check_mtp_confidence();

int main() try {
    const char* dp = std::getenv("STRATA_DFLY_GGUF");
    const char* tp = std::getenv("STRATA_HY4_FLASH_GGUF");
    if (!dp || !tp) return 77;
    check_mtp_confidence();
    check_carry();
    strata::GgufFile f(tp);
    Geometry g;
    std::string err = read_geometry(f, g, 0);
    require(err.empty(), err);
    Weight embedding, output;
    embedding.read(f, "token_embd.weight", fixture.token_embd_type, fixture.token_embd_shape);
    output.read(f, "output.weight", fixture.output_type, fixture.output_shape);
    fixture.token_embd = embedding.data;
    fixture.output = output.data;
    DenseResidency dense;
    KvCache cache;
    const bool long_test = std::getenv("STRATA_DFLY_LONG") != nullptr;
    const int capacity = long_test ? 262144 : 4096;
    if (long_test && kv_cache_dsa_tiered_default()) {
        std::vector<bool> sliding(42);
        for (int b = 0; b < 42; ++b) sliding[b] = g.layers[b].attention == Attention::Sliding;
        require(kv_cache_init_hybrid(cache, sliding, g.sliding_window, g.kv_lora_rank, g.rope_dim,
                                     capacity, 512, kKvQ8, err, 1, 1, 64), err);
        require(cache.swa_ring_cap == 4096 && cache.dsa_recent_slots == 4096, "hybrid fixture geometry");
    } else {
        require(kv_cache_init(cache, 42, g.kv_lora_rank, g.rope_dim, capacity, kKvQ8, err), err);
    }
    DflyDrafter d;
    require(d.load(dp, g, err), err);
    require(d.max_drafts() == 7 && d.bind(dense, cache, err), err);
    DflyCapture cap;
    cap.sel_blocks.assign(d.target_layers().begin(), d.target_layers().end());
    require(cap.init(g, 2, err), err);
    cap.valid = true;
    cap.n_rows = 2;
    std::vector<float> h(2 * g.hidden_dim);
    for (int i = 0; i < (int) h.size(); ++i) h[i] = std::sin(0.17f * i);
    gpu(cudaMemcpy(cap.hidden, h.data(), h.size() * sizeof(float), cudaMemcpyHostToDevice));
    mat_set_decode_equivalent(true);
    int checked = 0;
    for (int k = 1; k <= 7; ++k) for (int sparse : {0, 1}) for (int turn : {0, 1, 2, 3, 4}) {
        if (turn > 2 && !(long_test && sparse)) continue;
        const int pos = turn == 3 ? 261632 : turn == 4 ? capacity - k - 1 :
                        (sparse ? 3000 : 200) + (turn == 1 ? 9 : -turn);
        cache.len = pos;
        cap.pos_begin = pos - 1 - (turn & 1);
        ++cap.generation;
        cap.engaged = sparse != 0;
        cap.n_sel = sparse ? 2048 : 0;
        std::vector<int32_t> sel(2 * cap.n_sel);
        for (int i = 0; i < (int) sel.size(); ++i) sel[i] = i % 2048 + turn;
        if (turn > 2) for (int i = 0; i < (int) sel.size(); ++i)
            sel[i] = i % 2048 == 0 ? 1 : pos - 2048 + i % 2048;
        if (sparse) for (void* p : cap.sel)
            gpu(cudaMemcpy(p, sel.data(), sel.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        DflyContext ctx;
        require(dfly_context_from_capture(cap, turn & 1, d.target_layers(), ctx, err), err);
        std::array<int32_t, 7> ids[2]{};
        std::array<float, 7> conf[2]{};
        std::vector<unsigned char> tails[2];
        for (int graph : {0, 1}) {
            setenv("STRATA_HY4_FLASH_DFLY_PROPOSAL_GRAPH", graph ? "1" : "0", 1);
            const auto stride = kv_cache_lat_row_bytes(g.kv_lora_rank, kKvQ8);
            for (int b : d.target_layers()) {
                gpu(cudaMemset(cache.kv_cmpr[b], 0, cache.cap_of(b) * stride));
                gpu(cudaMemset(cache.k_pe[b], 0, cache.cap_of(b) * g.rope_dim * 2));
                if (cache.is_dsa_tiered(b)) {
                    for (auto region : {std::make_pair(cache.host_kv_cmpr[b], stride),
                                        std::make_pair(cache.host_k_pe[b], (size_t) g.rope_dim * 2)}) {
                        auto* start = static_cast<char*>(region.first);
                        std::memset(start, 0, 4096 * region.second);
                        std::memset(start, 0x1c, 2 * region.second);
                        if (pos > 4096)
                            std::memset(start + (pos - 2048) * region.second, 0, (2048 + k + 1) * region.second);
                    }
                    // A preceding dense draft also wrote this prefix replica.
                    gpu(cudaMemset(cache.dsa_prefix_cmpr[b], 0, cache.dsa_prefix_slots * stride));
                    gpu(cudaMemset(cache.dsa_prefix_pe[b], 0, cache.dsa_prefix_slots * g.rope_dim * 2));
                    gpu(cudaMemset(cache.dsa_prefix_cmpr[b], 0x1c, 2 * stride));
                    gpu(cudaMemset(cache.dsa_prefix_pe[b], 0x1c, 2 * g.rope_dim * 2));
                    if (pos > 4096) continue;
                }
                // Move the first nonzero keys out of the selection on replay.
                // A stale graph input would read a different set of latents.
                gpu(cudaMemset(cache.kv_cmpr[b], 0x1c, 2 * stride));
                gpu(cudaMemset(cache.k_pe[b], 0x1c, 2 * g.rope_dim * 2));
            }
            require(d.propose(17 + turn, pos, ctx, k, ids[graph].data(), conf[graph].data(), err) ==
                    DflyResult::ok, err);
            require(cache.len == pos && d.consume_pending(pos, k + 1, ctx.generation, err), err);
            for (int b : d.target_layers()) {
                const bool tiered = cache.is_dsa_tiered(b);
                for (auto region : {std::make_pair(tiered ? cache.host_kv_cmpr[b] : cache.kv_cmpr[b], stride),
                                    std::make_pair(tiered ? cache.host_k_pe[b] : cache.k_pe[b], (size_t) g.rope_dim * 2)}) {
                    auto& bytes = tails[graph];
                    // At 256K sample the two prefix sentinels and both sides
                    // of the write, avoiding a GiB host transfer per replay.
                    const int lo = pos > 4096 ? pos - 8 : 2;
                    const auto first = bytes.size(), len = (pos - lo + k + 1) * region.second;
                    bytes.resize(first + 2 * region.second + len);
                    const auto copy = tiered ? cudaMemcpyHostToHost : cudaMemcpyDeviceToHost;
                    gpu(cudaMemcpy(bytes.data() + first, region.first, 2 * region.second, copy));
                    gpu(cudaMemcpy(bytes.data() + first + 2 * region.second,
                                   static_cast<const char*>(region.first) + lo * region.second, len,
                                   copy));
                    const auto begin = bytes.begin() + first;
                    const auto write = begin + (pos - lo + 2) * region.second;
                    const auto nonzero = [](unsigned char v) { return v != 0; };
                    require(std::all_of(begin, begin + 2 * region.second, [](unsigned char v) { return v == 0x1c; }) &&
                            std::none_of(begin + 2 * region.second, write, nonzero) &&
                            std::none_of(bytes.end() - region.second, bytes.end(), nonzero), "KV overwrite");
                    require(std::any_of(write, bytes.end(), nonzero), "empty draft KV");
                }
            }
        }
        require(ids[0] == ids[1] && !std::memcmp(conf, conf + 1, sizeof(conf[0])) && tails[0] == tails[1],
                "eager and graphed proposal differ");
        for (int i = 0; i < k; ++i)
            require(ids[0][i] >= 0 && ids[0][i] < g.vocab_size && conf[0][i] >= 0 && conf[0][i] <= 1,
                    "proposal outside range");
        if (std::getenv("STRATA_DFLY_BENCH")) {
            std::printf("draft k=%d sparse=%d replay=%d", k, sparse, turn);
            for (int i = 0; i < k; ++i) std::printf(" %d/%a", ids[0][i], (double) conf[0][i]);
            std::puts("");
        }
        if ((turn == 2 || turn == 3) && k >= 4 && std::getenv("STRATA_DFLY_BENCH")) {
            for (int graph : {0, 1}) {
                setenv("STRATA_HY4_FLASH_DFLY_PROPOSAL_GRAPH", graph ? "1" : "0", 1);
                constexpr int rounds = 32;
                const auto t = std::chrono::steady_clock::now();
                for (int r = 0; r < rounds; ++r) {
                    require(d.propose(17 + turn, pos, ctx, k, ids[graph].data(), conf[graph].data(), err) ==
                            DflyResult::ok, err);
                    d.drop_pending();
                }
                const auto ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t);
                std::printf("proposal_only synthetic=1 k=%d selections=%d graph=%d pos=%d rounds=%d mean_ms=%.4f\n",
                            k, cap.n_sel, graph, pos, rounds, ms.count() / rounds);
            }
        }
        ++checked;
    }
    std::printf("PASS %d eager/graph comparisons with synthetic context, K=1..7\n", checked);
    d.unbind();
    mat_set_decode_equivalent(false);
    two_turn(g, dp, dense, cache);
    return 0;
} catch (const std::exception& ex) {
    std::fprintf(stderr, "FAIL %s\n", ex.what());
    return 1;
}
