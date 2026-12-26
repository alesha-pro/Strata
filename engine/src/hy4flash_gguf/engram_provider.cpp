// src/hy4flash_gguf/engram_provider.cpp - Engram row provider: mmap thread-pool (Ram) and O_DIRECT PleReader (Direct).
//
// Host-only code: no CUDA headers, so it builds and tests without a GPU. See engram_provider.hpp for the contract.
#include "strata/hy4flash_gguf/engram_provider.hpp"

#include "strata/ngram/ple_reader.hpp"

#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <limits>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <vector>
#include "engram_nvme.hpp"

namespace strata::hy4_flash {
namespace {

using Clock = std::chrono::steady_clock;

struct Mapped {
    uint8_t* base = nullptr;
    uint8_t* ptr = nullptr;
    std::size_t length = 0;
    bool locked = false;
    ~Mapped() { reset(); }
    Mapped() = default;
    Mapped(const Mapped&) = delete;
    Mapped& operator=(const Mapped&) = delete;
    Mapped(Mapped&& o) noexcept { move_from(o); }
    Mapped& operator=(Mapped&& o) noexcept {
        if (this != &o) {
            reset();
            move_from(o);
        }
        return *this;
    }
    void move_from(Mapped& o) {
        base = o.base;
        ptr = o.ptr;
        length = o.length;
        locked = o.locked;
        o.base = o.ptr = nullptr;
        o.length = 0;
        o.locked = false;
    }

    void reset() {
        if (base != nullptr) {
            if (locked) ::munlock(base, length);
            ::munmap(base, length);
        }
        base = ptr = nullptr;
        length = 0;
        locked = false;
    }

    bool map(const std::string& path, uint64_t offset, uint64_t bytes, bool lock, bool prefetch, bool random,
             std::string& error) {
        if (bytes == 0) return true;
        const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) {
            error = "Engram provider: cannot open " + path + ": " + std::strerror(errno);
            return false;
        }
        struct stat st;
        if (::fstat(fd, &st) != 0) {
            error = "Engram provider: fstat " + path + ": " + std::strerror(errno);
            ::close(fd);
            return false;
        }
        const uint64_t size = (uint64_t) st.st_size;
        if (offset > size || bytes > size - offset) {
            error = "Engram provider: " + path + " is too small for the requested range";
            ::close(fd);
            return false;
        }
        const long page = ::sysconf(_SC_PAGESIZE);
        if (page <= 0) {
            error = "Engram provider: cannot read the page size";
            ::close(fd);
            return false;
        }
        const uint64_t aligned = offset - offset % (uint64_t) page;
        const std::size_t len = (std::size_t) (offset - aligned + bytes);
        void* p = ::mmap(nullptr, len, PROT_READ, MAP_SHARED, fd, (off_t) aligned);
        ::close(fd);
        if (p == MAP_FAILED) {
            error = "Engram provider: mmap " + path + ": " + std::strerror(errno);
            return false;
        }
        base = static_cast<uint8_t*>(p);
        ptr = base + (offset - aligned);
        length = len;
        if (prefetch) {
            // Fault the whole range in once at open so the first random row of a page does not pay a page fault.
#ifdef MADV_POPULATE_READ
            if (::madvise(base, length, MADV_POPULATE_READ) != 0)
                (void) ::madvise(base, length, MADV_WILLNEED);
#else
            (void) ::madvise(base, length, MADV_WILLNEED);
#endif
        }
        if (random) (void) ::madvise(base, length, MADV_RANDOM);
        if (lock) {
            if (::mlock(base, length) != 0) {
                error = "Engram provider: mlock " + path + " failed: " + std::strerror(errno) +
                        " (raise ulimit -l or leave options.lock off)";
                reset();
                return false;
            }
            locked = true;
        }
        return true;
    }
};

inline uint32_t type_for_format(EngramRowFormat f) {
    return f == EngramRowFormat::F8_E4M3 ? 43u : 8u;
}

inline uint64_t required_row_bytes(EngramRowFormat f, int head_dim) {
    return f == EngramRowFormat::F8_E4M3 ? (uint64_t) head_dim : (uint64_t) ((head_dim + 31) / 32) * 34;
}

struct Table {
    EngramTableFile desc;
    Mapped rows;
    Mapped scales;
    const uint16_t* scales_host = nullptr; ///< borrowed host BF16 scales, indexed by global row (wins over scales_path)
    bool has_scales = false;
    uint64_t end() const { return desc.row_base + desc.n_rows; }
};

} // namespace

struct EngramRowProvider::Impl {
    EngramProviderMode mode = EngramProviderMode::Off;
    EngramProviderOptions options;
    int head_dim = 0;
    std::vector<Table> tables;
    bool avx2 = false;
    bool opened = false;
    Stats stats_out{};

    std::atomic<uint64_t> tickets{0}, rows{0}, raw_bytes{0}, unpack_ns{0};

    // A worker owns all destinations for one id. Decode into the first
    // pinned row directly; only duplicates need a copy. No dense scratch
    // table or concurrent reads of another worker's unfinished row.
    struct UniqueRows {
        std::vector<int64_t> ids;
        std::vector<int> first, next;

        void plan(const int64_t* input, int n) {
            size_t slots = 1;
            while (slots < 2 * size_t(n)) slots *= 2;
            std::vector<int> index(slots, -1);
            ids.reserve(n);
            first.reserve(n);
            next.assign(n, -1);
            for (int i = 0; i < n; ++i) {
                const auto id = input[i];
                const uint64_t hash = uint64_t(id) * 0x9e3779b97f4a7c15ULL;
                size_t slot = (hash ^ (hash >> 32)) & (slots-1);
                while (index[slot] >= 0 && ids[index[slot]] != id) slot = (slot+1) & (slots-1);
                if (index[slot] < 0) {
                    index[slot] = int(ids.size());
                    ids.push_back(id);
                    first.push_back(i);
                } else {
                    const int head = first[index[slot]];
                    next[i] = next[head];
                    next[head] = i;
                }
            }
        }
        void broadcast(int head, float* out, size_t width) const {
            for (int i = next[head]; i >= 0; i = next[i])
                std::memcpy(out + i*width, out + head*width, width*sizeof(float));
        }
    };

    struct Pending {
        UniqueRows unique;
        std::atomic<int> slices{0};
        std::mutex mu;
        std::condition_variable cv;
        bool done = false;
        bool failed = false;
        std::string error;
    };

    struct Task {
        const int64_t* ids = nullptr;
        int begin = 0;
        int end = 0;
        int head_dim = 0;
        float* out = nullptr;
        uint8_t* raw_out = nullptr;
        const uint8_t* raw = nullptr; // Direct: raw rows for the ticket; null in Ram mode
        const Table* table = nullptr; // Direct: the single table
        std::shared_ptr<Pending> pending;
        std::shared_ptr<void> keepalive; // Direct: keeps the raw row buffer alive until the slice finishes
    };

    std::deque<Task> queue;
    std::mutex q_mu;
    std::condition_variable q_cv;
    std::vector<std::thread> workers;
    bool stop = false;

    std::unordered_map<uint64_t, std::shared_ptr<Pending>> pending_map;
    std::mutex ticket_mu;
    uint64_t next_serial = 1;

    std::unique_ptr<EngramNvme> nvme;
    ngram::PleReader reader;
    bool reader_open = false;
    struct DirectTicket {
        ngram::PleReader::Ticket inner{};
        std::vector<uint32_t> rows32; ///< rows handed to PleReader (sorted order when `sorted`)
        std::vector<uint32_t> perm;   ///< sorted position k holds request row perm[k]
        std::unique_ptr<uint8_t[]> raw;     ///< rows as read (sorted order when `sorted`)
        std::unique_ptr<uint8_t[]> ordered; ///< rows scattered back to request order (only when `sorted`)
        bool sorted = false;
        const int64_t* ids = nullptr;
        int n_rows = 0;
        int head_dim = 0;
        float* out = nullptr;
    };
    std::unordered_map<uint64_t, std::shared_ptr<DirectTicket>> direct;

    int threads() const { return (int) workers.size(); }

    const Table* find_table(int64_t row) const {
        if (row < 0) return nullptr;
        const uint64_t r = (uint64_t) row;
        for (const Table& t : tables)
            if (r >= t.desc.row_base && r - t.desc.row_base < t.desc.n_rows) return &t;
        return nullptr;
    }

    void dequant_row(const Table& t, const uint8_t* src, uint64_t global_row, float* dst, int n) const {
        if (t.desc.format == EngramRowFormat::F8_E4M3) {
            if (t.has_scales) {
                const uint16_t bits = t.scales_host != nullptr ? t.scales_host[global_row]
                                                               : [&] {
                                                                     uint16_t b;
                                                                     std::memcpy(&b, t.scales.ptr +
                                                                                        (global_row - t.desc.row_base) * 2,
                                                                                 2);
                                                                     return b;
                                                                 }();
                const float s = engram_bf16_to_f32(bits);
                if (avx2) engram_dequant_f8_e4m3_row_avx2(src, n, s, dst);
                else engram_dequant_f8_e4m3_scaled_row(src, n, s, dst);
            } else {
                if (avx2) engram_dequant_f8_e4m3_plain_row_avx2(src, n, dst);
                else engram_dequant_f8_e4m3_row(src, n, dst);
            }
        } else {
            if (avx2) engram_dequant_q8_0_row_avx2(src, n, dst);
            else engram_dequant_q8_0_row(src, n, dst);
        }
    }

    void finish_task(const Task& t) {
        if (!t.pending) return;
        if (t.pending->slices.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            std::lock_guard<std::mutex> lk(t.pending->mu);
            t.pending->done = true;
            t.pending->cv.notify_one();
        }
    }

    void decode_ram_row(int64_t row, float* dst, int hd) const {
        const Table* tab = find_table(row);
        if (tab == nullptr) {
            std::memset(dst, 0, sizeof(float) * (std::size_t) hd);
            return;
        }
        const uint8_t* src = tab->rows.ptr + (std::size_t) ((uint64_t) row - tab->desc.row_base) * tab->desc.row_bytes;
        dequant_row(*tab, src, (uint64_t) row, dst, hd);
    }

    void prefetch_row(int64_t id) const {
#if defined(__x86_64__) || defined(__i386__)
        const Table* t = find_table(id);
        if (!t) return;
        const auto at = uint64_t(id) - t->desc.row_base;
        auto src = reinterpret_cast<const char*>(t->rows.ptr + at * t->desc.row_bytes);
        _mm_prefetch(src, _MM_HINT_T0);
        if (t->desc.row_bytes > 64) _mm_prefetch(src + 64, _MM_HINT_T0);
        if (t->scales_host) _mm_prefetch(reinterpret_cast<const char*>(t->scales_host + id), _MM_HINT_T0);
        else if (t->has_scales) _mm_prefetch(reinterpret_cast<const char*>(t->scales.ptr + at * 2), _MM_HINT_T0);
#endif
    }

    void run_task(const Task& t) {
        const auto start = Clock::now();
        const auto& unique = t.pending->unique;
        for (int i = t.begin; i < t.end; ++i) {
            if (!t.raw && i + 12 < t.end) prefetch_row(t.ids[i + 12]);
            const int64_t row = t.ids[i];
            const int head = unique.first.empty() ? i : unique.first[i];
            float* dst = t.out + size_t(head) * t.head_dim;
            if (t.raw != nullptr) {
                const Table& tab = *t.table;
                if (row < (int64_t) tab.desc.row_base || (uint64_t) row >= tab.end()) {
                    std::memset(dst, 0, sizeof(float) * (std::size_t) t.head_dim);
                    continue;
                }
                const uint8_t* src = t.raw + (std::size_t) i * (std::size_t) tab.desc.row_bytes;
                dequant_row(tab, src, (uint64_t) row, dst, t.head_dim);
            } else {
                decode_ram_row(row, dst, t.head_dim);
                if (!unique.first.empty()) unique.broadcast(head, t.out, t.head_dim);
            }
        }
        const uint64_t ns =
            (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
        unpack_ns.fetch_add(ns, std::memory_order_relaxed);
        finish_task(t);
    }

    void worker() {
        for (;;) {
            Task t;
            {
                std::unique_lock<std::mutex> lk(q_mu);
                q_cv.wait(lk, [&] { return stop || !queue.empty(); });
                if (queue.empty()) {
                    if (stop) return;
                    continue;
                }
                t = std::move(queue.front());
                queue.pop_front();
            }
            if (!nvme) {
                run_task(t);
                continue;
            }
            try {
                const Table& tab = tables.front();
                auto& unique = t.pending->unique;
                const int requested = t.end;
                if (!t.raw_out && requested >= 512) {
                    unique.plan(t.ids, requested);
                    t.ids = unique.ids.data();
                    t.end = int(unique.ids.size());
                }
                std::unique_ptr<uint8_t[]> storage;
                if (!t.raw_out) storage.reset(new uint8_t[size_t(t.end) * tab.desc.row_bytes]);
                auto* data = t.raw_out ? t.raw_out : storage.get();
                // A small verify batch need not wait for first-touch faults
                // in the LFU. Keep both IDs and raw bytes on this FIFO worker
                // until admission ends, even if the caller has returned.
                int64_t saved_ids[128];
                const bool defer = !t.raw_out && t.end <= 128;
                if (defer) {
                    std::copy_n(t.ids, t.end, saved_ids);
                    t.ids = saved_ids;
                }
                if (!nvme->gather(t.ids, t.end, data, t.pending->error, defer)) t.pending->failed = true;
                else if (!t.raw_out) {
                    nvme->stats().requests += requested - t.end;
                    nvme->stats().dedup_rows += requested - t.end;
                    const auto begin = Clock::now();
                    nvme->parallel(t.end, [&](size_t a, size_t b) {
                        for (size_t i = a; i < b; ++i) {
                            const int head = unique.first.empty() ? int(i) : unique.first[i];
                            float* out = t.out + size_t(head) * t.head_dim;
                            if (uint64_t(t.ids[i]) - tab.desc.row_base >= tab.desc.n_rows)
                                std::memset(out, 0, t.head_dim * sizeof(float));
                            else dequant_row(tab, data + i * tab.desc.row_bytes, t.ids[i], out, t.head_dim);
                            if (!unique.first.empty()) unique.broadcast(head, t.out, t.head_dim);
                        }
                    });
                    unpack_ns.fetch_add(std::chrono::duration_cast<std::chrono::nanoseconds>(
                        Clock::now() - begin).count(), std::memory_order_relaxed);
                    if (defer) {
                        finish_task(t);
                        nvme->admit();
                        continue;
                    }
                }
            } catch (const std::exception& e) {
                t.pending->error = e.what();
                t.pending->failed = true;
            }
            finish_task(t);
        }
    }

    // Enqueue [0, n_rows) split into slices. Returns the pending state; slices == 0 is already done.
    std::shared_ptr<Pending> enqueue(const int64_t* ids, int n_rows, int head_dim, float* out, const uint8_t* raw,
                                     const Table* table, std::shared_ptr<void> keepalive, uint8_t* raw_out = nullptr) {
        auto p = std::make_shared<Pending>();
        if (!nvme && !raw && n_rows >= 512) {
            p->unique.plan(ids, n_rows);
            ids = p->unique.ids.data();
            n_rows = int(p->unique.ids.size());
        }
        const int th = std::max(1, threads());
        // With demand paging, one inline 128-row verify can pay dozens
        // of consecutive faults. Spread these reads over the existing pool.
        // Bulk prefill still uses at least 64 rows per task.
        int slice = 0;
        if (nvme) slice = n_rows;
        else if (!raw && n_rows > 0 && n_rows <= 128) slice = std::max(8, (n_rows + th - 1) / th);
        else if (n_rows > 64) {
            const int want = th * 2;
            slice = (n_rows + want - 1) / want;
            if (slice < 64) slice = 64;
        } else if (n_rows > 0) {
            slice = n_rows;
        }
        const int slices = slice > 0 ? 1 + (n_rows - 1) / slice : 0;
        p->slices.store(slices, std::memory_order_relaxed);
        if (slices == 0) {
            std::lock_guard<std::mutex> lk(p->mu);
            p->done = true;
            return p;
        }
        {
            std::lock_guard<std::mutex> lk(q_mu);
            for (int b = 0; b < n_rows; b += slice) {
                Task t;
                t.ids = ids;
                t.begin = b;
                t.end = std::min(n_rows, b + slice);
                t.head_dim = head_dim;
                t.out = out;
                t.raw = raw;
                t.raw_out = raw_out;
                t.table = table;
                t.pending = p;
                t.keepalive = keepalive;
                queue.push_back(std::move(t));
            }
        }
        q_cv.notify_all();
        return p;
    }

    bool wait_pending(const std::shared_ptr<Pending>& p, std::string& error) {
        std::unique_lock<std::mutex> lk(p->mu);
        p->cv.wait(lk, [&] { return p->done; });
        if (p->failed) {
            error = p->error;
            return false;
        }
        return true;
    }

    bool valid_open(std::string& error) const {
        if (!opened) {
            error = "Engram provider: not open";
            return false;
        }
        return true;
    }

    Ticket issue(const int64_t* ids, int n_rows, int head_dim_, float* out) {
        Ticket none;
        if (!opened || head_dim_ != head_dim || n_rows < 0 || (n_rows > 0 && (ids == nullptr || out == nullptr)))
            return none;
        Ticket tk;
        {
            std::lock_guard<std::mutex> lk(ticket_mu);
            tk.serial = next_serial++;
            if (tk.serial == 0) tk.serial = next_serial++;
        }
        const uint64_t bytes = (uint64_t) n_rows * tables[0].desc.row_bytes;
        tickets.fetch_add(1, std::memory_order_relaxed);
        rows.fetch_add((uint64_t) n_rows, std::memory_order_relaxed);
        raw_bytes.fetch_add(bytes, std::memory_order_relaxed);
        if (mode != EngramProviderMode::Direct) {
            if (!nvme && (n_rows <= 32 || (options.prefetch && n_rows <= 128))) {
                // Decode-sized batch: decode inline so issue returns with the rows complete. Waking a worker costs
                // more than the decode, and the caller can already launch the layer on the GPU.
                auto p = std::make_shared<Pending>();
                const auto start = Clock::now();
                for (int i = 0; i < n_rows; ++i) {
                    if (i + 12 < n_rows) prefetch_row(ids[i + 12]);
                    decode_ram_row(ids[i], out + (std::size_t) i * (std::size_t) head_dim, head_dim);
                }
                unpack_ns.fetch_add(
                    (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count(),
                    std::memory_order_relaxed);
                {
                    std::lock_guard<std::mutex> lk(p->mu);
                    p->done = true;
                }
                std::lock_guard<std::mutex> lk(ticket_mu);
                pending_map[tk.serial] = p;
                return tk;
            }
            auto p = enqueue(ids, n_rows, head_dim, out, nullptr, nullptr, nullptr);
            std::lock_guard<std::mutex> lk(ticket_mu);
            pending_map[tk.serial] = p;
            return tk;
        }
        // Direct: start the O_DIRECT read now; decoding runs in collect() once the raw rows are in.
        auto dt = std::make_shared<DirectTicket>();
        dt->ids = ids;
        dt->n_rows = n_rows;
        dt->head_dim = head_dim;
        dt->out = out;
        const size_t row_bytes = tables[0].desc.row_bytes;
        dt->rows32.resize((size_t) n_rows);
        dt->raw.reset(n_rows > 0 ? new uint8_t[(size_t) n_rows * row_bytes] : nullptr);
        const uint64_t table_rows = tables[0].desc.n_rows;
        for (int i = 0; i < n_rows; ++i) {
            const int64_t r = ids[i];
            dt->rows32[(size_t) i] =
                (r >= 0 && (uint64_t) r < table_rows) ? (uint32_t) r : (uint32_t) table_rows;
        }
        // Chunked prefill asks for thousands of random rows in one ticket. Sorting them by row id turns the
        // O_DIRECT issue stream into ascending offsets, which is friendlier to the SSD and the page cache.
        if (n_rows > 64) {
            dt->sorted = true;
            dt->perm.resize((size_t) n_rows);
            for (int i = 0; i < n_rows; ++i) dt->perm[(size_t) i] = (uint32_t) i;
            std::stable_sort(dt->perm.begin(), dt->perm.end(), [&](uint32_t a, uint32_t b) {
                return dt->rows32[a] < dt->rows32[b];
            });
            std::vector<uint32_t> io_rows((size_t) n_rows);
            for (int k = 0; k < n_rows; ++k) io_rows[(size_t) k] = dt->rows32[dt->perm[(size_t) k]];
            dt->rows32.swap(io_rows);
        }
        std::lock_guard<std::mutex> lk(ticket_mu);
        if (n_rows > 0) dt->inner = reader.issue(dt->rows32.data(), (size_t) n_rows, dt->raw.get());
        direct.emplace(tk.serial, dt);
        return tk;
    }

    bool collect(Ticket tk, std::string& error) {
        if (!opened) {
            error = "Engram provider: not open";
            return false;
        }
        if (tk.serial == 0) {
            error = "Engram provider: invalid ticket";
            return false;
        }
        if (mode != EngramProviderMode::Direct) {
            std::shared_ptr<Pending> p;
            {
                std::lock_guard<std::mutex> lk(ticket_mu);
                auto it = pending_map.find(tk.serial);
                if (it == pending_map.end()) {
                    error = "Engram provider: unknown or already collected ticket";
                    return false;
                }
                p = std::move(it->second);
                pending_map.erase(it);
            }
            return wait_pending(p, error);
        }
        std::shared_ptr<DirectTicket> dt;
        {
            std::lock_guard<std::mutex> lk(ticket_mu);
            auto it = direct.find(tk.serial);
            if (it == direct.end()) {
                error = "Engram provider: unknown or already collected ticket";
                return false;
            }
            dt = it->second;
            direct.erase(it);
        }
        if (dt->n_rows == 0) return true;
        std::string io_error;
        if (!reader.collect(dt->inner, io_error)) {
            error = io_error.empty() ? "Engram provider: direct read failed" : io_error;
            return false;
        }
        const Table& tab = tables[0];
        if (dt->sorted) {
            // Scatter from sorted read order back to request order so every downstream index line up with ids.
            dt->ordered.reset(new uint8_t[(size_t) dt->n_rows * tab.desc.row_bytes]);
            for (int k = 0; k < dt->n_rows; ++k) {
                const uint32_t i = dt->perm[(size_t) k];
                std::memcpy(dt->ordered.get() + (std::size_t) i * tab.desc.row_bytes,
                            dt->raw.get() + (std::size_t) k * tab.desc.row_bytes, tab.desc.row_bytes);
            }
            dt->raw.reset();
        }
        const uint8_t* src_raw = dt->sorted ? dt->ordered.get() : dt->raw.get();
        if (threads() <= 1 || dt->n_rows < 64) {
            // Small batches (decode) decode inline; skipping the queue is cheaper than a wake-up.
            const auto start = Clock::now();
            for (int i = 0; i < dt->n_rows; ++i) {
                const int64_t row = dt->ids[i];
                float* dst = dt->out + (std::size_t) i * (std::size_t) dt->head_dim;
                if (row < (int64_t) tab.desc.row_base || (uint64_t) row >= tab.end()) {
                    std::memset(dst, 0, sizeof(float) * (std::size_t) dt->head_dim);
                    continue;
                }
                dequant_row(tab, src_raw + (std::size_t) i * tab.desc.row_bytes, (uint64_t) row, dst,
                            dt->head_dim);
            }
            unpack_ns.fetch_add(
                (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count(),
                std::memory_order_relaxed);
            return true;
        }
        auto p = enqueue(dt->ids, dt->n_rows, dt->head_dim, dt->out, src_raw, &tab, dt);
        return wait_pending(p, error);
    }

    void reset_stats() {
        tickets.store(0, std::memory_order_relaxed);
        rows.store(0, std::memory_order_relaxed);
        raw_bytes.store(0, std::memory_order_relaxed);
        unpack_ns.store(0, std::memory_order_relaxed);
        if (reader_open) reader.reset_stats();
        if (nvme) nvme->stats() = {};
    }
};

EngramProviderMode engram_provider_mode() {
    static const EngramProviderMode mode = [] {
        const char* v = std::getenv("STRATA_HY4_FLASH_ENGRAM_PROVIDER");
        if (v && !std::strcmp(v, "nvme")) return EngramProviderMode::Nvme;
        if (v && !std::strcmp(v, "async-ram")) return EngramProviderMode::AsyncRam;
        if (v != nullptr && std::strcmp(v, "ram") == 0) return EngramProviderMode::Ram;
        if (v != nullptr && std::strcmp(v, "direct") == 0) return EngramProviderMode::Direct;
        return EngramProviderMode::Off;
    }();
    return mode;
}

EngramProviderMode engram_provider_resolve_mode(uint64_t required_bytes) {
    const char* v = std::getenv("STRATA_HY4_FLASH_ENGRAM_PROVIDER");
    if (v == nullptr || v[0] == 0 || std::strcmp(v, "off") == 0 || std::strcmp(v, "0") == 0)
        return EngramProviderMode::Off;
    if (!std::strcmp(v, "nvme")) return EngramProviderMode::Nvme;
    if (!std::strcmp(v, "async-ram")) return EngramProviderMode::AsyncRam;
    if (std::strcmp(v, "ram") == 0) return EngramProviderMode::Ram;
    if (std::strcmp(v, "direct") == 0) return EngramProviderMode::Direct;
    if (std::strcmp(v, "auto") != 0 && std::strcmp(v, "1") != 0 && std::strcmp(v, "on") != 0)
        return EngramProviderMode::Off;
    // Keep legacy Direct on platforms without Linux O_DIRECT.
#if defined(__linux__) && defined(O_DIRECT)
    constexpr auto low = EngramProviderMode::Nvme;
#else
    constexpr auto low = EngramProviderMode::Direct;
#endif
    // Ram needs the table resident plus room for the rest of the process; fall back to Direct when it will not fit.
    constexpr uint64_t kHeadroom = (uint64_t) 16 << 30;
    if (required_bytes > std::numeric_limits<uint64_t>::max() - kHeadroom) return low;
    uint64_t avail = 0;
    bool have_avail = false;
    if (FILE* f = std::fopen("/proc/meminfo", "r")) {
        char line[256];
        while (std::fgets(line, sizeof(line), f) != nullptr) {
            unsigned long long kb = 0;
            if (std::sscanf(line, "MemTotal: %llu kB", &kb) == 1 && kb < (96ull << 20)) {
                std::fclose(f);
                return low;
            }
            if (std::sscanf(line, "MemAvailable: %llu kB", &kb) == 1) {
                avail = (uint64_t) kb * 1024u;
                have_avail = true;
                break;
            }
        }
        std::fclose(f);
    }
    if (!have_avail) return EngramProviderMode::Ram;
    return avail >= required_bytes + kHeadroom ? EngramProviderMode::Ram : low;
}

const char* engram_provider_mode_name(EngramProviderMode mode) {
    switch (mode) {
    case EngramProviderMode::Nvme: return "nvme";
    case EngramProviderMode::AsyncRam: return "async-ram";
    case EngramProviderMode::Ram: return "ram";
    case EngramProviderMode::Direct: return "direct";
    default: return "off";
    }
}

EngramRowProvider::EngramRowProvider() : impl_(new Impl) {}
EngramRowProvider::~EngramRowProvider() { close(); }

bool EngramRowProvider::open(const std::vector<EngramTableFile>& tables_in, int head_dim,
                             const EngramProviderOptions& options, std::string& error) {
    close();
    if (options.mode == EngramProviderMode::Off) {
        error = "Engram provider: mode is off";
        return false;
    }
    if (head_dim <= 0 || head_dim > 1024) {
        error = "Engram provider: unsupported head_dim";
        return false;
    }
    if (tables_in.empty()) {
        error = "Engram provider: no tables";
        return false;
    }
    Impl& m = *impl_;
    m.mode = options.mode;
    m.options = options;
    m.head_dim = head_dim;
    m.avx2 = engram_provider_avx2();
    bool ok = false;
    do {
        std::vector<EngramTableFile> descs = tables_in;
        std::sort(descs.begin(), descs.end(),
                  [](const EngramTableFile& a, const EngramTableFile& b) { return a.row_base < b.row_base; });
        for (size_t i = 0; i < descs.size(); ++i) {
            const EngramTableFile& d = descs[i];
            if (d.path.empty() || d.n_rows == 0) {
                error = "Engram provider: table with empty path or no rows";
                break;
            }
            if (d.row_bytes < required_row_bytes(d.format, head_dim)) {
                error = "Engram provider: row_bytes " + std::to_string(d.row_bytes) + " too small for " +
                        std::to_string(head_dim) + " values (" +
                        (d.format == EngramRowFormat::F8_E4M3 ? "F8_E4M3" : "Q8_0") + ")";
                break;
            }
            if (d.n_rows > std::numeric_limits<uint64_t>::max() - d.row_base ||
                d.row_base + d.n_rows > (uint64_t) std::numeric_limits<int64_t>::max()) {
                error = "Engram provider: row range overflow";
                break;
            }
            if (i > 0 && descs[i - 1].row_base + descs[i - 1].n_rows > d.row_base) {
                error = "Engram provider: overlapping or unsorted row ranges";
                break;
            }
            if (d.n_rows > std::numeric_limits<uint64_t>::max() / std::max<uint32_t>(d.row_bytes, 1u)) {
                error = "Engram provider: table byte size overflow";
                break;
            }
            if (!d.scales_path.empty() && d.n_rows > std::numeric_limits<uint64_t>::max() / 2) {
                error = "Engram provider: scales byte size overflow";
                break;
            }
            if (options.scales_host != nullptr && d.format == EngramRowFormat::F8_E4M3 &&
                (options.scales_rows == 0 || d.row_base + d.n_rows > options.scales_rows)) {
                error = "Engram provider: supplied host scales do not cover the table (" +
                        std::to_string(d.row_base + d.n_rows) + " rows need " + std::to_string(options.scales_rows) +
                        ")";
                break;
            }
        }
        if (!error.empty()) break;
        if (options.mode == EngramProviderMode::Direct || options.mode == EngramProviderMode::Nvme) {
            if (descs.size() != 1) {
                error = "Engram provider: direct mode expects one contiguous table file";
                break;
            }
            if (descs[0].n_rows > (uint64_t) std::numeric_limits<uint32_t>::max()) {
                error = "Engram provider: direct mode table has more rows than the row index can hold";
                break;
            }
        }
        for (const EngramTableFile& d : descs) {
            Table t;
            t.desc = d;
            const bool random = options.mode == EngramProviderMode::Ram || options.mode == EngramProviderMode::AsyncRam;
            if (options.mode != EngramProviderMode::Nvme && !t.rows.map(d.path, d.offset, d.n_rows * (uint64_t) d.row_bytes, options.lock, options.prefetch,
                            random, error))
                break;
            if (options.scales_host != nullptr && d.format == EngramRowFormat::F8_E4M3) {
                t.scales_host = options.scales_host;
                t.has_scales = true;
            } else if (!d.scales_path.empty()) {
                if (!t.scales.map(d.scales_path, d.scales_offset, d.n_rows * 2, options.lock, options.prefetch,
                                  random, error))
                    break;
                t.has_scales = true;
            }
            m.tables.push_back(std::move(t));
        }
        if (!error.empty()) break;
        if (options.mode == EngramProviderMode::Direct) {
            const uint32_t max_inflight = options.max_inflight != 0 ? options.max_inflight : 256u;
            const uint64_t cache_rows = options.cache_rows != 0 ? options.cache_rows : (uint64_t) 1 << 20;
            if (!m.reader.open(m.tables[0].desc.path, m.tables[0].desc.offset, m.tables[0].desc.n_rows, max_inflight,
                               cache_rows, error, true, m.tables[0].desc.row_bytes))
                break;
            m.reader_open = true;
            if (options.keepalive_ms > 0) m.reader.set_keepalive(options.keepalive_ms, 60.0);
        }
        int n_threads = options.threads;
        if (n_threads <= 0) {
            const unsigned hw = std::thread::hardware_concurrency();
            const unsigned cap = options.mode == EngramProviderMode::Direct ? 32u : 16u;
            n_threads = hw == 0 ? 8 : std::min(cap, hw);
        }
        if (n_threads > 256) n_threads = 256;
        if (options.mode == EngramProviderMode::Nvme) {
            m.nvme.reset(new EngramNvme);
            const unsigned depth = options.max_inflight ? std::min(128u, options.max_inflight) : unsigned(n_threads);
            if (!m.nvme->open(descs.front(), options.cache_rows, depth, options.max_inflight == 0, error)) break;
            n_threads = 1; // one FIFO planner owns the LFU, depth threads issue parallel preads
        }
        m.stop = false;
        m.workers.reserve((size_t) n_threads);
        for (int i = 0; i < n_threads; ++i) m.workers.emplace_back([&m] { m.worker(); });
        ok = true;
    } while (false);
    if (!ok) {
        close();
        return false;
    }
    m.opened = true;
    return true;
}

void EngramRowProvider::close() {
    Impl& m = *impl_;
    // Stop the pool first: workers only touch caller buffers and the queued tasks' pending state.
    {
        std::lock_guard<std::mutex> lk(m.q_mu);
        m.stop = true;
    }
    m.q_cv.notify_all();
    for (std::thread& t : m.workers)
        if (t.joinable()) t.join();
    m.workers.clear();
    {
        std::lock_guard<std::mutex> lk(m.q_mu);
        m.queue.clear();
        m.stop = false;
    }
    {
        std::lock_guard<std::mutex> lk(m.ticket_mu);
        // Release any uncollected direct tickets before closing the reader.
        m.direct.clear();
        m.pending_map.clear();
    }
    if (m.reader_open) {
        m.reader.close();
        m.reader_open = false;
    }
    m.nvme.reset();
    m.tables.clear();
    m.opened = false;
}

bool EngramRowProvider::is_open() const { return impl_->opened; }
EngramProviderMode EngramRowProvider::mode() const { return impl_->mode; }

EngramRowProvider::Ticket EngramRowProvider::issue(const int64_t* ids, int n_rows, int head_dim, float* out) {
    return impl_->issue(ids, n_rows, head_dim, out);
}

bool EngramRowProvider::collect(Ticket ticket, std::string& error) { return impl_->collect(ticket, error); }

bool EngramRowProvider::gather(const int64_t* ids, int n_rows, int head_dim, float* out, std::string& error) {
    std::string err;
    const Ticket t = issue(ids, n_rows, head_dim, out);
    if (t.serial == 0) {
        error = "Engram provider: issue rejected the batch (not open, wrong head_dim, or null buffer)";
        return false;
    }
    if (!collect(t, err)) {
        error = err;
        return false;
    }
    return true;
}

bool EngramRowProvider::gather_raw(const int64_t* ids, std::size_t count, uint32_t row_bytes, uint32_t type,
                                   uint8_t* dst, std::string& error) {
    Impl& m = *impl_;
    if (!m.valid_open(error)) return false;
    const Table& tab = m.tables[0];
    if (type != type_for_format(tab.desc.format)) {
        error = "Engram provider: hooks batch type " + std::to_string(type) + " does not match the table format (" +
                std::to_string(type_for_format(tab.desc.format)) + ")";
        return false;
    }
    if (row_bytes != tab.desc.row_bytes) {
        error = "Engram provider: hooks batch row_bytes " + std::to_string(row_bytes) + " does not match the table (" +
                std::to_string(tab.desc.row_bytes) + ")";
        return false;
    }
    if (count == 0) return true;
    if (ids == nullptr || dst == nullptr) {
        error = "Engram provider: null ids or destination";
        return false;
    }
    if (m.nvme) {
        if (count > size_t(std::numeric_limits<int>::max())) {
            error = "Engram batch too large";
            return false;
        }
        return m.wait_pending(m.enqueue(ids, int(count), m.head_dim, nullptr, nullptr, nullptr, {}, dst), error);
    }
    if (m.mode == EngramProviderMode::Direct) {
        std::vector<uint32_t> rows32(count);
        const uint64_t table_rows = tab.desc.n_rows;
        for (std::size_t i = 0; i < count; ++i) {
            const int64_t r = ids[i];
            rows32[i] = (r >= 0 && (uint64_t) r < table_rows) ? (uint32_t) r : (uint32_t) table_rows;
        }
        const ngram::PleReader::Ticket t = m.reader.issue(rows32.data(), count, dst);
        std::string io_error;
        if (!m.reader.collect(t, io_error)) {
            error = io_error.empty() ? "Engram provider: direct raw read failed" : io_error;
            return false;
        }
        return true;
    }
    for (std::size_t i = 0; i < count; ++i) {
        uint8_t* out = dst + i * row_bytes;
        const Table* t = m.find_table(ids[i]);
        if (t == nullptr) {
            std::memset(out, 0, row_bytes);
            continue;
        }
        const uint8_t* src = t->rows.ptr + ((uint64_t) ids[i] - t->desc.row_base) * row_bytes;
        std::memcpy(out, src, row_bytes);
    }
    return true;
}

const EngramRowProvider::Stats& EngramRowProvider::stats() const {
    Impl& m = *impl_;
    m.stats_out.tickets = m.tickets.load(std::memory_order_relaxed);
    m.stats_out.rows = m.rows.load(std::memory_order_relaxed);
    m.stats_out.raw_bytes = m.raw_bytes.load(std::memory_order_relaxed);
    m.stats_out.unpack_ns = m.unpack_ns.load(std::memory_order_relaxed);
    return m.stats_out;
}

void EngramRowProvider::reset_stats() { impl_->reset_stats(); }

const ngram::ReaderStats* EngramRowProvider::direct_stats() const {
    if (impl_->nvme) return &impl_->nvme->stats();
    return impl_->reader_open ? &impl_->reader.stats() : nullptr;
}

} // namespace strata::hy4_flash
