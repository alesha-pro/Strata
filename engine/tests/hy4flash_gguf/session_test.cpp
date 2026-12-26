// SPDX-License-Identifier: MIT
// Exercise the production cache with synthetic rows. No model or tokenizer.
#include "strata/hy4flash_gguf/conversation_cache.hpp"
#include "strata/hy4flash_gguf/indexer.hpp"
#include "strata/hy4flash_gguf/serve.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <stdexcept>

using namespace strata::hy4_flash;
using Tokens = std::vector<int32_t>;
static void check(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
static void expect(bool ok, const char* why) {
    if (!ok) throw std::runtime_error(why);
}

int main(int argc, char** argv) try {
    const bool tiered = !(argc == 2 && std::strcmp(argv[1], "linear") == 0);
    constexpr int ctx = 262144, depth = ctx - 256, group = 4;
    Geometry g;
    g.idx_key_dim = 128;
    g.idx_kpool = group;
    std::vector<bool> sliding;
    Tokens indexed;
    for (int b = 0; b < 42; ++b) {
        const bool sparse = b == 0 || b % 4 == 1;
        g.layers.emplace_back().attention = sparse ? Attention::Sparse : Attention::Sliding;
        sliding.push_back(!sparse);
        indexed.push_back(sparse);
    }
    std::string err;
    KvCache kv;
    if (!kv_cache_init_hybrid(kv, sliding, 512, 512, 64, ctx, 2048, kKvQ8, err, 1, tiered))
        throw std::runtime_error(err);
    auto ix = std::make_unique<IndexerCache>();
    if (!indexer_cache_init(*ix, indexed, g.idx_key_dim, group, ctx, err)) throw std::runtime_error(err);
    auto& idx = *ix;
    DenseResidency dense;
    forward_exchange_indexer(dense, ix);
    ForwardOptions opt;
    opt.dense = &dense;
    ServeState s;
    s.g = &g;
    s.cache = &kv;
    s.fo = &opt;
    ConversationCache store(0, 0);
    store.reserve(s, 4);
    Tokens live;
    // Vary the layer, plane and physical row. Check wrapping, the late and
    // early hot tiers, and a row available only through the mapped backing.
    auto state = [&](int id, bool write) {
        if (write) {
            live.assign(depth, id);
            kv.len = idx.valid_pos = depth;
            idx.n_pool = depth / group;
            store.finish(1234 + id);
        }
        auto row = [&](void* ptr, size_t stride, int slot, int pos, int plane, bool host) {
            const uint32_t word = uint32_t(id * 100000000 + plane * 300000 + pos);
            auto* p = (unsigned char*)ptr + stride * slot + (pos & 1 ? stride - sizeof word : 0);
            if (write) {
                if (host) std::memcpy(p, &word, sizeof word);
                else check(cudaMemcpy(p, &word, sizeof word, cudaMemcpyHostToDevice));
            } else {
                uint32_t value = 0;
                if (host) std::memcpy(&value, p, sizeof value);
                else check(cudaMemcpy(&value, p, sizeof value, cudaMemcpyDeviceToHost));
                expect(value == word, "cache row mismatch");
            }
        };
        for (int b = 0; b < kv.n_blocks; ++b) {
            for (int pe : {0, 1}) {
                const auto stride = pe ? kv_cache_pe_row_bytes(64, kKvQ8) : kv_cache_lat_row_bytes(512, kKvQ8);
                void* dev = pe ? kv.k_pe[b] : kv.kv_cmpr[b];
                const int cap = kv.cap_of(b), plane = b * 2 + pe;
                for (int pos : {0, 4095, depth / 2, depth - cap, depth - 512, depth - 1}) {
                    if (pos < 0) continue;
                    if (kv.is_dsa_tiered(b)) {
                        void* host = pe ? kv.host_k_pe[b] : kv.host_kv_cmpr[b];
                        row(host, stride, pos, pos, plane, true);
                        if (!write) row(pe ? kv.dev_host_k_pe[b] : kv.dev_host_kv_cmpr[b],
                                        stride, pos, pos, plane, false);
                        if (pos < kv.dsa_prefix_slots)
                            row(pe ? kv.dsa_prefix_pe[b] : kv.dsa_prefix_cmpr[b], stride, pos, pos, plane, false);
                    }
                    if (pos >= depth - cap) row(dev, stride, pos % cap, pos, plane, false);
                }
            }
        }
        for (int i = 0; i < idx.n_layers; ++i)
            for (int pos : {0, depth / group - 1})
                row(idx.pooled[i], indexer_pool_row_bytes(idx.key_dim, idx.format), pos, pos, 100+i, false);
        check(cudaDeviceSynchronize());
    };
    auto visit = [&](int id, bool hit) {
        Tokens prompt(depth + 128, id);
        const auto t = std::chrono::steady_clock::now();
        int n = store.resume(s, nullptr, live, prompt, true);
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
        expect(n == (hit ? depth : 0), "wrong prefix");
        if (hit) {
            int counters[2]{};
            check(cudaMemcpy(counters, idx.counters, sizeof counters, cudaMemcpyDeviceToHost));
            expect(counters[0] == 0 && counters[1] == depth/group && idx.valid_pos == depth, "index counters");
            uint64_t rng = 0;
            expect(store.restored_rng(rng) && rng == uint64_t(1234 + id), "sampler state");
            state(id, false);
            live.assign(depth, id);
        } else state(id, true);
        std::printf("tiered=%d id=%d depth=%d hit=%d resume_ms=%.3f\n", tiered, id, depth, hit, ms);
        std::fflush(stdout);
    };
    state(1, true);
    visit(2, false);
    visit(1, true);
    visit(3, false);
    visit(4, false);
    visit(1, true);
    visit(5, false);
    visit(2, false); // 2 was the least recently used.
    visit(1, true);
    if (tiered) {
        const auto lat = kv_cache_lat_row_bytes(512, kKvQ8);
        const auto pe = kv_cache_pe_row_bytes(64, kKvQ8);
        const auto bytes = (lat + pe) * ctx + sizeof(unsigned) * ((ctx + 31) / 32);
        const Tokens positions{depth - 1, -1, 0, 4095, depth / 2, depth, depth - 1, depth - kv.cap_of(0)};
        int32_t* ids = nullptr;
        unsigned char* image = nullptr;
        check(cudaMalloc(&ids, positions.size() * sizeof(int32_t)));
        check(cudaMalloc(&image, bytes));
        check(cudaMemcpy(ids, positions.data(), positions.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        check(cudaMemset(image, 0, bytes));
        expect(forward_stage_selected(kv, 0, depth, ids, int(positions.size()), image, nullptr),
               "stage selected rows");
        for (int p : positions) if (p >= 0 && p < depth) {
            for (int plane : {0, 1}) {
                const auto width = plane ? pe : lat;
                const auto offset = (plane ? ctx * lat : 0) + p * width + (p & 1 ? width - 4 : 0);
                uint32_t value = 0;
                check(cudaMemcpy(&value, image + offset, 4, cudaMemcpyDeviceToHost));
                expect(value == uint32_t(100000000 + plane * 300000 + p), "selected row mismatch");
            }
        }
        // A smaller second selection must clear old bits. Position 0 was in
        // the previous selection, so a stale bit would overwrite this word.
        check(cudaMemset(image, 0, 4));
        expect(forward_stage_selected(kv, 0, depth, ids, 1, image, nullptr), "stage second selection");
        uint32_t sentinel = 1;
        check(cudaMemcpy(&sentinel, image, 4, cudaMemcpyDeviceToHost));
        expect(!sentinel, "stale selection");
        check(cudaFree(image));
        check(cudaFree(ids));
        std::puts("selected prefix, mapped, recent and rollback-guard rows passed");
    }
    // Reuse the committed KV prefix, but reject the sampler state of a
    // longer answer after trimming it at a verifier or prompt boundary.
    store.finish(1235, false);
    const Tokens next(depth + 128, 1);
    uint64_t rng = 0;
    expect(store.resume(s, nullptr, live, next, true) == depth, "trimmed live prefix");
    expect(!store.restored_rng(rng), "trimmed live sampler");
    visit(6, false);
    expect(store.resume(s, nullptr, live, next, true) == depth, "trimmed parked prefix");
    expect(!store.restored_rng(rng), "trimmed parked sampler");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "session check failed: %s\n", e.what());
    return 1;
}
