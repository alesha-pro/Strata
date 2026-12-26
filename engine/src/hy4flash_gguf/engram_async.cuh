#pragma once

#include "strata/hy4flash_gguf/engram.hpp"
#include "strata/hy4flash_gguf/engram_provider.hpp"
#include "strata/hy4flash_gguf/geometry.hpp"
#include "strata/hy4flash_gguf/own.hpp"
#include <algorithm>
#include <array>
#include <chrono>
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
    using Clock = std::chrono::steady_clock;
    // A verify pass can launch its graph as soon as these records have been
    // submitted. The callback only waits on a CPU producer that never calls
    // CUDA. A slow read for a later block cannot hold up the first injection.
    struct Transfer {
        cudaEvent_t ready = nullptr, before = nullptr, after = nullptr;
        std::mutex mutex;
        std::condition_variable changed;
        bool released = false;

        ~Transfer() {
            if (before) cudaEventDestroy(before);
            if (after) cudaEventDestroy(after);
            if (ready) cudaEventDestroy(ready);
        }
        bool init(bool timing) {
            return (ready || cudaEventCreateWithFlags(&ready, cudaEventDisableTiming) == cudaSuccess) &&
                   (!timing || ((before || cudaEventCreate(&before) == cudaSuccess) &&
                                (after || cudaEventCreate(&after) == cudaSuccess)));
        }
        void release() {
            {
                std::lock_guard<std::mutex> lock(mutex);
                released = true;
            }
            changed.notify_one();
        }
        static void CUDART_CB wait(void* ptr) {
            auto& t = *static_cast<Transfer*>(ptr);
            std::unique_lock<std::mutex> lock(t.mutex);
            t.changed.wait(lock, [&] { return t.released; });
        }
        bool join(cudaStream_t stream, bool capture) {
            const auto flags = capture ? cudaEventRecordExternal : cudaEventRecordDefault;
            return (!before || cudaEventRecordWithFlags(before, stream, flags) == cudaSuccess) &&
                   cudaStreamWaitEvent(stream, ready, capture ? cudaEventWaitExternal : 0) == cudaSuccess &&
                   (!after || cudaEventRecordWithFlags(after, stream, flags) == cudaSuccess);
        }
    };

    struct Bank {
        cudaStream_t copy = nullptr;
        std::array<Transfer, 4> transfers;
        std::array<int, 4> order{};
        bool verify = false, measured = false;
        Clock::time_point issued;
        double supply_ms = 0, issue_ms = 0;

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
            float total = 0;
            for (int j = 0; j < (verify ? count : 1); ++j) {
                float ms = 0;
                auto& t = transfers[j];
                if (cudaEventElapsedTime(&ms, t.before, t.after) != cudaSuccess) return;
                total += ms;
            }
            std::fprintf(stderr, "HY41_ENGRAM_WAIT tokens=%d first=%d tables=%d ms=%.6f supply_ms=%.6f issue_ms=%.6f\n",
                         n, first, count, total, supply_ms, issue_ms);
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
            if (copy) cudaStreamDestroy(copy);
        }

        bool reserve(size_t bytes, bool verify, std::string& err) {
            // A failed pass can leave callbacks and DMA in flight.
            if (pending.valid()) pending.wait();
            if (copy && (!joined || (verify && pending.valid())) && cudaStreamSynchronize(copy) != cudaSuccess) {
                err = "Engram DMA did not finish";
                return false;
            }
            pending = {};
            report();
            if (capacity >= bytes) return true;
            this->verify = verify;
            const char* stats = std::getenv("STRATA_HY4_FLASH_ENGRAM_STATS");
            for (int j = 0; j < (verify ? 4 : 1); ++j) {
                if (!transfers[j].init(stats && std::atoi(stats))) {
                    err = "Engram transfer event creation failed";
                    return false;
                }
            }
            if (device) cudaFree(device);
            if (pinned) cudaFreeHost(pinned);
            device = pinned = host = nullptr;
            capacity = 0;
            if ((!copy && cudaStreamCreateWithFlags(&copy, cudaStreamNonBlocking) != cudaSuccess) ||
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
    Bank* ahead = nullptr;
    double host_seconds = 0;
    int offset = 0, stripe = 0, schedule_layer = 0;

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
        if (!bank.verify && bank.count > 1) batch.reserve(size_t(rows) * bank.count);
        std::vector<float> valid;
        for (int slot = 0; slot < bank.count; ++slot) {
            const int j = bank.verify ? bank.order[slot] : slot;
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
            if (bank.verify) {
                auto* dst = bank.host + size_t(j) * (values + rows);
                if (!provider.gather(ids.data(), rows, g.engram_head_dim, dst, err)) return err;
                std::memcpy(dst + values, valid.data(), rows * sizeof(float));
                bank.transfers[j].release();
                continue;
            }
            if (bank.count > 1) batch.insert(batch.end(), ids.begin(), ids.end());
            std::memcpy(bank.host + values * bank.count + size_t(j) * rows, valid.data(), rows * sizeof(float));
        }
        if (bank.verify) return {};
        // Pack the whole prompt slab into one provider transaction and DMA.
        if (!provider.gather(bank.count == 1 ? ids.data() : batch.data(), rows * bank.count,
                             g.engram_head_dim, bank.host, err)) return err;
        if (cudaMemcpyAsync(bank.device, bank.host, bank.count * (values + rows) * sizeof(float),
                            cudaMemcpyHostToDevice, bank.copy) != cudaSuccess ||
            cudaEventRecord(bank.transfers[0].ready, bank.copy) != cudaSuccess) return "Engram async H2D failed";
        return {};
    }

public:
    // Verify uses fixed device addresses and independent fences per table.
    // A layer-major call schedules a slab spanning multiple attention tiles.
    bool issue(EngramRowProvider& provider, const Geometry& g, int layer, int base,
               const int32_t* tokens, int n, const std::vector<int32_t>* history, std::string& err,
               const uint8_t* tree_parent = nullptr) {
        const auto began = Clock::now();
        int first = 0, count = int(g.engram_tables.size());
        if (count != 4) { err = "Engram lookahead needs four tables"; return false; }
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
        if (!verify && cudaGetDevice(&gpu) != cudaSuccess) {
            err = "Engram could not query the current device";
            return false;
        }
        if (verify) {
            for (int i = 0; i < count; ++i) {
                bank.order[i] = i;
                bank.transfers[i].released = false;
            }
            std::sort(bank.order.begin(), bank.order.end(), [&](int a, int b) {
                return g.engram_tables[a].block_id < g.engram_tables[b].block_id;
            });
        }
        bank.issued = Clock::now();
        bank.dispatch(std::packaged_task<std::string()>(
            [&bank, &provider, &g, data=std::move(input), tree=std::move(parent), tail, gpu] {
                // Unblock every scheduled copy on a read failure or exception.
                // The pass checks the producer result before committing outputs.
                struct Guard {
                    Bank& b;
                    ~Guard() {
                        b.supply_ms = std::chrono::duration<double, std::milli>(Clock::now()-b.issued).count();
                        if (!b.verify) return;
                        for (int i = 0; i < b.count; ++i) {
                            if (b.transfers[i].released) continue;
                            std::fill_n(b.host + i * stride, stride, 0.f);
                            b.transfers[i].release();
                        }
                    }
                    size_t stride;
                } guard{bank, size_t(bank.n) * g.engram_heads * (g.engram_head_dim + 1)};
                return fill(bank, provider, g, data, tail, gpu, tree);
            }));
        if (verify) {
            const size_t stride = size_t(n) * columns * (width + 1);
            for (int j : bank.order) {
                auto& t = bank.transfers[j];
                if (cudaLaunchHostFunc(bank.copy, Transfer::wait, &t) != cudaSuccess ||
                    cudaMemcpyAsync(bank.device + j * stride, bank.host + j * stride, stride * sizeof(float),
                                    cudaMemcpyHostToDevice, bank.copy) != cudaSuccess ||
                    cudaEventRecord(t.ready, bank.copy) != cudaSuccess) {
                    err = "Engram verify transfer submission failed";
                    return false;
                }
            }
        }
        bank.issue_ms = std::chrono::duration<double, std::milli>(Clock::now()-began).count();
        host_seconds += bank.issue_ms * 1.e-3;
        return true;
    }

    // Limit the extra VRAM to two slabs (about 49 MiB at 4096 tokens
    // each), even when the whole 64K prompt is a single expert group.
    bool start_layer(EngramRowProvider& provider, const Geometry& g, int layer,
                     int base, int total, int tile, const std::vector<int32_t>& history,
                     std::string& err) {
        if (base < 0 || total < tile || size_t(base) + total > history.size()) {
            err = "Engram layer-major history is incomplete";
            return false;
        }
        const int span = std::max(1, 4096 / tile) * tile;
        const auto prior = next;
        if (!issue(provider, g, layer, base, history.data()+base, std::min(span, total),
                   &history, err)) return false;
        if (next != prior) {
            ahead = nullptr;
            stripe = span;
            offset = 0;
            schedule_layer = layer;
        }
        return true;
    }

    bool tile(EngramRowProvider& provider, const Geometry& g, cudaStream_t stream,
              int table, int base, int at, int n, int total, const std::vector<int32_t>& history,
              void*& rows, void*& valid, std::string& err) {
        if (ahead && at == offset + stripe) {
            offset = at;
            active = std::exchange(ahead, nullptr);
        }
        if (at < offset) { err = "Engram slab went backwards"; return false; }
        if (!join(stream, table, false, err) ||
            !view(table, at - offset, n, rows, valid, err)) return false;
        if (at == offset && at + stripe < total) {
            // Issue the following slab while this one's attention tiles run.
            // The other bank's final tile drained in a previous pass.
            auto* current = active;
            if (!issue(provider, g, schedule_layer, base + stripe, history.data()+base+stripe,
                       std::min(stripe, total - at - stripe), &history, err)) return false;
            ahead = std::exchange(active, current);
        }
        return true;
    }

    const void* address() const { return active ? active->device : nullptr; }

    bool join(cudaStream_t compute, int table, bool capture, std::string& err) {
        if (!active) { err = "Engram lookahead was not issued"; return false; }
        if (!active->verify && active->joined) return true;
        if (!active->verify && active->pending.valid()) {
            // In eager prefill, include time spent on the host before an
            // outstanding copy is submitted in the measured device gap.
            auto& t = active->transfers[0];
            if (t.before && cudaEventRecord(t.before, compute) != cudaSuccess) {
                err = "Engram timing start failed";
                return false;
            }
            const auto started = Clock::now();
            err = active->pending.get();
            host_seconds += std::chrono::duration<double>(Clock::now()-started).count();
            if (!err.empty()) return false;
            if (cudaStreamWaitEvent(compute, t.ready, 0) != cudaSuccess ||
                (t.after && cudaEventRecord(t.after, compute) != cudaSuccess)) {
                err = "Engram injection could not wait for H2D";
                return false;
            }
        } else if (table < 0 || table >= active->count ||
                   !active->transfers[table].join(compute, capture)) {
            err = "Engram verify injection could not wait for H2D";
            return false;
        }
        active->joined = true;
        active->measured = active->transfers[0].before != nullptr;
        return true;
    }

    // Called after the normal pass drain, also on graph replay (which skips
    // the host layer loop). No host join is required before launching a graph.
    bool finish(std::string& err, double* host_total = nullptr) {
        if (host_total) *host_total += host_seconds;
        host_seconds = 0;
        if (!active) return true;
        if (active->verify && active->pending.valid()) {
            err = active->pending.get();
            active->joined = true;
            active->measured = active->transfers[0].before != nullptr;
            if (!err.empty()) return false;
        }
        if (active->joined) active->report();
        return true;
    }

    bool view(int table, size_t start, int n, void*& rows, void*& valid, std::string& err) const {
        if (!active || !active->joined || table < active->first || table >= active->first + active->count ||
            start + n > size_t(active->n)) {
            err = "Engram lookahead tile mismatch";
            return false;
        }
        const size_t size = size_t(active->n) * columns;
        if (active->verify) {
            auto* data = active->device + table * size * (width + 1);
            rows = data + start * columns * width;
            valid = data + size * width + start * columns;
            return true;
        }
        const size_t index = (table - active->first) * size + start * columns;
        rows = active->device + index * width;
        valid = active->device + active->count * size * width + index;
        return true;
    }
};
} // namespace strata::hy4_flash
