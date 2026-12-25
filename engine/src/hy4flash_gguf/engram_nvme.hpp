#pragma once

// The FIFO planner owns LFU insertion and eviction. The pool reads immutable
// keys and payloads in a separate phase. Only frequency counters can race.
// Reads from split pages always write disjoint output byte ranges.
#include <functional>
namespace strata::hy4_flash {

class EngramNvme {
    static constexpr unsigned page = 4096, burst = 16, ways = 4;
    static_assert(std::atomic<uint32_t>::is_always_lock_free);
    struct Tag { uint32_t key = 0; std::atomic<uint32_t> freq{0}; };
    struct Read { uint32_t begin, end; };
    std::unique_ptr<Tag[]> tags;
    std::unique_ptr<uint8_t[]> cache;
    uint64_t sets = 0, offset = 0, rows = 0, base = 0;
    uint32_t stride = 0;
    int fd = -1;

    std::vector<std::thread> threads;
    std::mutex mutex;
    std::condition_variable start, done;
    bool stop = false;
    uint64_t generation = 0;
    unsigned running = 0;
    std::atomic<size_t> cursor{0};
    std::atomic<int> failure{0};
    std::vector<uint64_t> parts; // page number, then destination index
    std::vector<Read> reads;
    std::vector<uint8_t> found;
    std::function<void(size_t,size_t)> task;
    size_t limit = 0;
    const int64_t* ids = nullptr;
    uint8_t* dst = nullptr;
    ngram::ReaderStats stats_{};

    size_t bucket(uint32_t key) const {
        return ((uint64_t(uint32_t(key * 2654435769u)) * sets) >> 32) * ways;
    }
    bool hit(uint32_t key, uint8_t* out) {
        const size_t b = bucket(key);
        for (size_t j = b; j < b + ways; ++j) {
            Tag& t = tags[j];
            if (t.key == key && t.freq.load(std::memory_order_relaxed)) {
                auto freq = t.freq.load(std::memory_order_relaxed);
                while (freq != UINT32_MAX && !t.freq.compare_exchange_weak(freq, freq+1, std::memory_order_relaxed)) {}
                std::memcpy(out, cache.get() + j * stride, stride);
                return true;
            }
        }
        return false;
    }
    void insert(uint32_t key, const uint8_t* src) {
        const size_t b = bucket(key);
        size_t victim = b;
        for (size_t j = b; j < b + ways; ++j) {
            Tag& t = tags[j];
            if (t.freq && t.key == key) {
                if (t.freq != UINT32_MAX) ++t.freq;
                return;
            }
            if (t.freq < tags[victim].freq) victim = j;
        }
        if (tags[victim].freq > 1) {
            for (size_t j = b; j < b + ways; ++j) tags[j].freq = tags[j].freq.load() >> 1;
        }
        tags[victim].key = key;
        tags[victim].freq = 1;
        std::memcpy(cache.get() + victim * stride, src, stride);
    }

    uint64_t address(uint32_t i) const { return offset + (uint64_t(ids[i]) - base) * stride; }
    uint64_t page_at(size_t i) const { return parts[i] >> 32; }
    void execute(const Read& r, uint8_t* buf) {
        const uint64_t lo = page_at(r.begin) * page;
        const uint64_t hi = (page_at(r.end - 1) + 1) * page;
        ssize_t got;
        do { got = ::pread(fd, buf, hi - lo, off_t(lo)); } while (got < 0 && errno == EINTR);
        if (got < 0) { failure.store(errno); return; }
        for (size_t k = r.begin; k < r.end; ++k) {
            const uint32_t i = uint32_t(parts[k]);
            const uint64_t at = address(i), p = page_at(k) * page;
            const uint64_t from = std::max(at, p), to = std::min(at + stride, p + page);
            // The final physical page of an unpadded GGUF can be short.
            if (to - lo > uint64_t(got)) { failure.store(EIO); return; }
            std::memcpy(dst + size_t(i) * stride + (from - at), buf + (from - lo), to - from);
        }
    }
    void worker() {
        alignas(page) uint8_t buffer[page * burst];
        uint64_t seen = 0;
        std::unique_lock<std::mutex> lock(mutex);
        for (;;) {
            start.wait(lock, [&]{ return stop || generation != seen; });
            if (stop) return;
            seen = generation;
            lock.unlock();
            while (!failure.load(std::memory_order_relaxed)) {
                if (task) {
                    const size_t at = cursor.fetch_add(512, std::memory_order_relaxed);
                    if (at >= limit) break;
                    task(at, std::min(at+512, limit));
                    continue;
                }
                const size_t i = cursor.fetch_add(1, std::memory_order_relaxed);
                if (i >= reads.size()) break;
                execute(reads[i], buffer);
            }
            lock.lock();
            if (--running == 0) done.notify_one();
        }
    }
public:
    ~EngramNvme() {
        {
            std::lock_guard<std::mutex> lock(mutex);
            stop = true;
        }
        start.notify_all();
        for (auto& thread : threads) thread.join();
        if (fd >= 0) ::close(fd);
    }

    bool open(const EngramTableFile& d, uint64_t cache_rows, unsigned depth, std::string& err) {
#if defined(__linux__) && defined(O_DIRECT)
        fd = ::open(d.path.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECT);
        if (fd < 0) {
            err = "Engram O_DIRECT: " + std::string(std::strerror(errno));
            return false;
        }
#else
        err = "Engram NVMe requires Linux O_DIRECT";
        return false;
#endif
        struct stat st{};
        if (::fstat(fd, &st) || st.st_size < 0 || d.offset > uint64_t(st.st_size) ||
            d.n_rows > (uint64_t(st.st_size) - d.offset) / d.row_bytes ||
            d.row_bytes > page || d.n_rows > UINT32_MAX ||
            d.offset + d.n_rows * d.row_bytes > (uint64_t(page) << 32)) {
            err = "Invalid or truncated Engram NVMe range";
            return false;
        }
        offset = d.offset;
        stride = d.row_bytes;
        rows = d.n_rows;
        base = d.row_base;
        const uint64_t limit = (uint64_t(2) << 30) / (stride + sizeof(Tag));
        sets = std::max<uint64_t>(1, std::min(rows, cache_rows ? std::min(cache_rows, limit) : limit) / ways);
        tags.reset(new Tag[sets * ways]{});
        cache.reset(new uint8_t[sets * ways * stride]);
        for (unsigned i = 0; i < depth; ++i) threads.emplace_back([this]{ worker(); });
        return true;
    }

    void parallel(size_t n, const std::function<void(size_t,size_t)>& fn) {
        if (n < 4096) { fn(0, n); return; }
        std::unique_lock<std::mutex> lock(mutex);
        cursor = 0;
        failure = 0;
        limit = n;
        task = fn;
        running = unsigned(threads.size());
        ++generation;
        start.notify_all();
        done.wait(lock, [&]{ return running == 0; });
        task = {};
    }

    // Called only by the single provider planner, including raw hook requests.
    bool gather(const int64_t* input, uint32_t n, uint8_t* out, std::string& err) {
        ids = input;
        dst = out;
        parts.clear();
        parts.reserve(n + n / 32);
        found.resize(n);
        parallel(n, [&](size_t begin, size_t end) {
            for (size_t i = begin; i < end; ++i) {
                const uint64_t key = uint64_t(ids[i]) - base;
                found[i] = key < rows && hit(uint32_t(key), dst + i*stride);
            }
        });
        uint64_t hits = 0;
        for (uint32_t i = 0; i < n; ++i) {
            const uint64_t key = uint64_t(ids[i]) - base;
            if (key >= rows) { std::memset(dst + size_t(i)*stride, 0, stride); continue; }
            if (found[i]) { ++hits; continue; }
            const uint64_t a = address(i), p = a / page;
            parts.push_back((p << 32) | i);
            if ((a + stride - 1) / page != p) parts.push_back(((p+1) << 32) | i);
        }
        stats_.requests += n;
        stats_.cache_hits += hits;
        if (parts.empty()) return true;
        std::sort(parts.begin(), parts.end());
        reads.clear();
        uint64_t pages = 0;
        for (size_t i = 0; i < parts.size();) {
            const size_t begin = i;
            uint64_t last = page_at(i++);
            while (i < parts.size() && page_at(i) <= last + 1 && page_at(i) - page_at(begin) < burst)
                last = page_at(i++);
            reads.push_back({uint32_t(begin), uint32_t(i)});
            pages += last + 1 - page_at(begin);
        }
        stats_.dedup_rows += parts.size() - pages;
        stats_.reads += reads.size();
        stats_.bytes += pages * page;
        failure = 0;
        if (reads.size() == 1) {
            alignas(page) uint8_t buffer[page * burst];
            execute(reads.front(), buffer);
        } else {
            std::unique_lock<std::mutex> lock(mutex);
            cursor = 0;
            running = unsigned(threads.size());
            ++generation;
            start.notify_all();
            done.wait(lock, [&]{ return running == 0; });
        }
        if (failure) {
            err = "Engram NVMe read failed: " + std::string(std::strerror(failure.load()));
            return false;
        }
        for (auto part : parts) {
            const auto i = uint32_t(part);
            if (address(i) / page == part >> 32)
                insert(uint32_t(uint64_t(ids[i]) - base), dst + size_t(i)*stride);
        }
        return true;
    }
    ngram::ReaderStats& stats() { return stats_; }
};
} // namespace strata::hy4_flash
