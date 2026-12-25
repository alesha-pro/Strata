#pragma once

#include "strata/hy4flash_gguf/engram.hpp"
#include "strata/hy4flash_gguf/engram_provider.hpp"
#include "strata/hy4flash_gguf/geometry.hpp"
#include "strata/hy4flash_gguf/own.hpp"
#include <algorithm>
#include <future>
#include <cstdio>
#include <cstdlib>
#include <cstring>

// Include after the runtime headers in forward.cu. The provider itself stays host-only.
namespace strata::hy4_flash {

// One instance per residency. Large calls alternate banks. Verify uses a separate
// fixed allocation because whole-graph captures retain device addresses.
// Each forward pass drains the compute stream before it returns. A copy can
// outlive a pass (layer-major lookahead), but its input history is owned here.
class EngramAsync {
    struct Bank {
        cudaStream_t copy = nullptr;
        cudaEvent_t ready = nullptr;
        cudaEvent_t before = nullptr, after = nullptr;
        bool measured = false;

        // The previous forward has drained the compute stream at reuse.
        void report() {
            if (!measured) return;
            measured = false;
            float ms = 0;
            if (cudaEventElapsedTime(&ms, before, after) == cudaSuccess)
                std::fprintf(stderr, "HY41_ENGRAM_WAIT tokens=%d first=%d tables=%d ms=%.6f\n",
                             n, first, count, ms);
        }
        float* host = nullptr;
        float* device = nullptr;
        size_t capacity = 0;
        std::future<std::string> pending;
        int first = -1, count = 0, n = 0;
        bool joined = false;

        ~Bank() {
            if (pending.valid()) pending.wait();
            if (copy) cudaStreamSynchronize(copy);
            if (device) cudaFree(device);
            if (host) cudaFreeHost(host);
            report();
            if (before) cudaEventDestroy(before);
            if (after) cudaEventDestroy(after);
            if (ready) cudaEventDestroy(ready);
            if (copy) cudaStreamDestroy(copy);
        }

        bool reserve(size_t bytes, std::string& err) {
            if (pending.valid()) (void) pending.get(); // retry after an abandoned pass
            if (copy && !joined && cudaStreamSynchronize(copy) != cudaSuccess) {
                err = "Engram DMA did not finish";
                return false;
            }
            report();
            if (capacity >= bytes) return true;
            const char* stats = std::getenv("STRATA_HY4_FLASH_ENGRAM_STATS");
            if (stats && std::atoi(stats) &&
                ((!before && cudaEventCreate(&before) != cudaSuccess) ||
                 (!after && cudaEventCreate(&after) != cudaSuccess))) {
                err = "Engram timing event creation failed";
                return false;
            }
            if (device) cudaFree(device);
            if (host) cudaFreeHost(host);
            device = host = nullptr;
            capacity = 0;
            if ((!copy && cudaStreamCreateWithFlags(&copy, cudaStreamNonBlocking) != cudaSuccess) ||
                (!ready && cudaEventCreateWithFlags(&ready, cudaEventDisableTiming) != cudaSuccess) ||
                cudaHostAlloc((void**)&host, bytes, own::host_alloc_flags(cudaHostAllocDefault)) != cudaSuccess ||
                cudaMalloc((void**)&device, bytes) != cudaSuccess) {
                err = "Engram asynchronous buffer allocation failed";
                return false;
            }
            capacity = bytes;
            return true;
        }
    };
    Bank large[2], small;
    unsigned next = 0;
    Bank* active = nullptr;
    int width = 0, columns = 0;

    static std::string fill(Bank& bank, EngramRowProvider& provider, const Geometry& g,
                            const std::vector<int32_t>& input, int tail, int gpu,
                            const std::vector<int32_t>& parent) {
        if (gpu >= 0 && cudaSetDevice(gpu) != cudaSuccess) return "Engram copy device selection failed";
        const int n = bank.n, rows = g.engram_heads * n;
        const size_t values = size_t(rows) * g.engram_head_dim;
        std::vector<int32_t> pos(n), prev(2 * n);
        for (int i = 0; i < n; ++i) {
            pos[i] = tail + i;
            if (pos[i] >= 1) prev[2*i + 1] = input[pos[i] - 1];
            if (pos[i] >= 2) prev[2*i] = input[pos[i] - 2];
        }
        std::string err;
        std::vector<int64_t> ids;
        std::vector<float> valid;
        for (int j = 0; j < bank.count; ++j) {
            const auto& et = g.engram_tables[bank.first + j];
            EngramHashParams hp{3, g.engram_heads_per_ngram, g.engram_heads, g.engram_pad_token,
                                et.multipliers, et.head_bucket_counts, et.head_offsets,
                                g.token_map.data(), int64_t(g.token_map.size())};
            if (!parent.empty()) {
                if (!engram_tree_row_ids(hp, input.data()+tail, parent.data(), n,
                                         input.data(), tail, ids, valid, err)) return err;
            } else if (!engram_row_ids(hp, input.data()+tail, pos.data(), prev.data(), nullptr,
                                       n, ids, valid, err)) return err;
            for (auto id : ids) {
                if (uint64_t(id) >= g.engram_total_rows) return "Engram hash outside table";
            }
            float* out = bank.host + j * (values + rows);
            if (!provider.gather(ids.data(), rows, g.engram_head_dim, out, err)) return err;
            std::memcpy(out + values, valid.data(), rows * sizeof(float));
        }
        if (cudaMemcpyAsync(bank.device, bank.host, bank.count * (values + rows) * sizeof(float),
                            cudaMemcpyHostToDevice, bank.copy) != cudaSuccess ||
            cudaEventRecord(bank.ready, bank.copy) != cudaSuccess) return "Engram async H2D failed";
        return {};
    }

public:
    // layer == -1 packs all tables into one DMA (linear decode or verify).
    // Layer-major calls schedule a whole prompt slab once, not per attention tile.
    bool issue(EngramRowProvider& provider, const Geometry& g, int layer, int base,
               const int32_t* tokens, int n, const std::vector<int32_t>* history, std::string& err,
               const uint8_t* tree_parent = nullptr) {
        int first = 0, count = int(g.engram_tables.size());
        if (layer >= 0) {
            for (; first < count; ++first)
                if (std::max(0, g.engram_tables[first].block_id - 2) == layer) break;
            if (first == count) return true;
            count = 1;
        }
        const int tail = std::min(2, base);
        if (n <= 0 || base < 0 || (tail && (!history || history->size() < size_t(base)))) {
            err = "Engram lookahead needs the committed history";
            return false;
        }
        std::vector<int32_t> parent;
        if (tree_parent) {
            if (layer >= 0 || n > 8) {
                err = "Engram tree is only valid for verify windows up to eight nodes";
                return false;
            }
            // DflyTree stores an unsigned parent and leaves parent[0] at zero.
            // Copy before dispatch: the draft buffer may be reused on rewind.
            parent.assign(tree_parent, tree_parent+n);
            parent[0] = -1;
        }
        std::vector<int32_t> input;
        input.reserve(tail + n);
        if (tail) input.insert(input.end(), history->begin()+base-tail, history->begin()+base);
        input.insert(input.end(), tokens, tokens+n);
        width = g.engram_head_dim;
        columns = g.engram_heads;
        const bool verify = layer < 0 && n <= 8;
        Bank& bank = verify ? small : large[next++ & 1];
        if (!bank.reserve(size_t(verify ? 8 : n) * columns * (width+1) * count * sizeof(float), err))
            return false;
        active = &bank;
        bank.joined = false;
        bank.first = first;
        bank.count = count;
        bank.n = n;
        if (verify && provider.mode() == EngramProviderMode::AsyncRam) {
            err = fill(bank, provider, g, input, tail, -1, parent);
            return err.empty();
        }
        int gpu = -1;
        if (cudaGetDevice(&gpu) != cudaSuccess) {
            err = "Engram could not query the current device";
            return false;
        }
        bank.pending = std::async(std::launch::async, [&bank, &provider, &g, data=std::move(input),
                                                        tree=std::move(parent), tail, gpu] {
            return fill(bank, provider, g, data, tail, gpu, tree);
        });
        return true;
    }

    // Captured passes join outside capture/replay. Eager calls join immediately
    // before injection. Never wait on an event before its record is submitted.
    bool join(cudaStream_t compute, std::string& err) {
        if (!active) { err = "Engram lookahead was not issued"; return false; }
        if (active->joined) return true;
        if (active->before && cudaEventRecord(active->before, compute) != cudaSuccess) {
            err = "Engram timing start failed";
            return false;
        }
        if (active->pending.valid()) {
            err = active->pending.get();
            if (!err.empty()) return false;
        }
        if (cudaStreamWaitEvent(compute, active->ready, 0) != cudaSuccess) {
            err = "Engram injection could not wait for H2D";
            return false;
        }
        if (active->after) {
            if (cudaEventRecord(active->after, compute) != cudaSuccess) {
                err = "Engram timing stop failed";
                return false;
            }
            active->measured = true;
        }
        active->joined = true;
        return true;
    }

    bool view(int table, size_t start, int n, void*& rows, void*& valid, std::string& err) const {
        if (!active || !active->joined || table < active->first || table >= active->first + active->count ||
            start + n > size_t(active->n)) {
            err = "Engram lookahead tile mismatch";
            return false;
        }
        const size_t size = size_t(active->n) * columns;
        float* base = active->device + (table - active->first) * size * (width+1);
        rows = base + start * columns * width;
        valid = base + size * width + start * columns;
        return true;
    }
};
} // namespace strata::hy4_flash
