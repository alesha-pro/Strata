#pragma once

#include "strata/hy4flash_gguf/engram.hpp"
#include "strata/hy4flash_gguf/engram_provider.hpp"
#include "strata/hy4flash_gguf/geometry.hpp"
#include "strata/hy4flash_gguf/own.hpp"
#include <algorithm>
#include <future>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <utility>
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

        // At most one outstanding job per bank. Reuse its thread and CUDA
        // context across passes, including the graph-stable verify bank.
        std::mutex mutex;
        std::condition_variable wake;
        std::thread worker;
        std::packaged_task<std::string()> job;
        bool stop = false;

        void dispatch(std::packaged_task<std::string()> task) {
            if (!worker.joinable()) worker = std::thread([this] {
                for (;;) {
                    std::unique_lock<std::mutex> lock(mutex);
                    wake.wait(lock, [this] { return stop || job.valid(); });
                    if (stop) return;
                    auto run = std::move(job);
                    lock.unlock();
                    run();
                }
            });
            pending = task.get_future();
            {
                std::lock_guard<std::mutex> lock(mutex);
                job = std::move(task);
            }
            wake.notify_one();
        }

        // The previous forward has drained the compute stream at reuse.
        void report() {
            if (!measured) return;
            measured = false;
            float ms = 0;
            if (cudaEventElapsedTime(&ms, before, after) == cudaSuccess)
                std::fprintf(stderr, "HY41_ENGRAM_WAIT tokens=%d first=%d tables=%d ms=%.6f\n",
                             n, first, count, ms);
        }
        float* pinned = nullptr;
        float* host = nullptr;
        unsigned slot = 0;
        float* device = nullptr;
        size_t capacity = 0;
        std::future<std::string> pending;
        int first = -1, count = 0, n = 0;
        bool joined = false;

        ~Bank() {
            if (pending.valid()) pending.wait();
            if (worker.joinable()) {
                {
                    std::lock_guard<std::mutex> lock(mutex);
                    stop = true;
                }
                wake.notify_one();
                worker.join();
            }
            if (copy) cudaStreamSynchronize(copy);
            if (device) cudaFree(device);
            if (pinned) cudaFreeHost(pinned);
            report();
            if (before) cudaEventDestroy(before);
            if (after) cudaEventDestroy(after);
            if (ready) cudaEventDestroy(ready);
            if (copy) cudaStreamDestroy(copy);
        }

        bool reserve(size_t bytes, bool verify, std::string& err) {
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
            if (pinned) cudaFreeHost(pinned);
            device = pinned = host = nullptr;
            capacity = 0;
            if ((!copy && cudaStreamCreateWithFlags(&copy, cudaStreamNonBlocking) != cudaSuccess) ||
                (!ready && cudaEventCreateWithFlags(&ready, cudaEventDisableTiming) != cudaSuccess) ||
                cudaHostAlloc((void**)&pinned, bytes * (verify ? 2 : 1), own::host_alloc_flags(cudaHostAllocDefault)) != cudaSuccess ||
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
        std::vector<int64_t> ids, batch;
        if (bank.count > 1) batch.reserve(size_t(rows) * bank.count);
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
            if (bank.count > 1) batch.insert(batch.end(), ids.begin(), ids.end());
            std::memcpy(bank.host + values * bank.count + size_t(j) * rows, valid.data(), rows * sizeof(float));
        }
        // One provider transaction across all tables. A T8 tree now gives
        // the pool 512 rows and NVMe a single sorted page plan.
        if (!provider.gather(bank.count == 1 ? ids.data() : batch.data(), rows * bank.count,
                             g.engram_head_dim, bank.host, err)) return err;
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
            // Schedule immediately after the previous table's last tile.
            // Entries may be in file order rather than block order.
            for (; first < count; ++first) {
                const int target = g.engram_tables[first].block_id;
                int issue_at = 0;
                for (const auto& prior : g.engram_tables)
                    if (prior.block_id < target) issue_at = std::max(issue_at, prior.block_id + 1);
                if (issue_at == layer) break;
            }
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
        if (!bank.reserve(size_t(verify ? 8 : n) * columns * (width+1) * count * sizeof(float), verify, err))
            return false;
        // Verify alternates host slots but keeps the same captured device addresses.
        bank.host = bank.pinned + (verify ? (bank.slot++ & 1) * (bank.capacity / sizeof(float)) : 0);
        active = &bank;
        bank.joined = false;
        bank.first = first;
        bank.count = count;
        bank.n = n;
        int gpu = -1;
        if (cudaGetDevice(&gpu) != cudaSuccess) {
            err = "Engram could not query the current device";
            return false;
        }
        bank.dispatch(std::packaged_task<std::string()>(
            [&bank, &provider, &g, data=std::move(input), tree=std::move(parent), tail, gpu] {
                return fill(bank, provider, g, data, tail, gpu, tree);
            }));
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
        const size_t index = (table - active->first) * size + start * columns;
        rows = active->device + index * width;
        valid = active->device + active->count * size * width + index;
        return true;
    }
};
} // namespace strata::hy4_flash
