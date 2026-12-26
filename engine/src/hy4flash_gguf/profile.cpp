#include "profile.hpp"
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace strata::hy4_flash::profile {
namespace {
struct Span {
    cudaEvent_t a = nullptr, b = nullptr;
    const char* stage = nullptr;
    size_t nodes = 0, timers = 0;
    double flops = 0;
    uint64_t bytes = 0;
    ~Span() { if (a) cudaEventDestroy(a); if (b) cudaEventDestroy(b); }
};
using Key = std::tuple<int, std::string, std::string>;
struct Total { double us = 0, flops = 0, bytes = 0; size_t calls = 0, steps = 0, last = 0, nodes = 0; };
struct Cpu { std::atomic<uint64_t> ns{0}, count{0}; };
std::atomic<bool> enabled{false};
Cpu cpu[17];
void check(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("Hy4 profiler: ") + cudaGetErrorString(e));
}
} // namespace

struct Recorder {
    std::string path;
    std::map<Key, Total> totals;
    std::map<cudaGraphExec_t, std::vector<Span*>> graphs;
    std::vector<Span*> captured, stack;
    std::vector<std::pair<Span*, const char*>> pending;
    std::deque<Span> pool, pinned;
    size_t used = 0, pass = 0, timers = 0;
    int rows = 0;
    bool capturing = false;
    unsigned errors = 0;
    explicit Recorder(const char* p) : path(p) {}
    void charge(int n, const char* mode, const char* name, double us, double flops, double bytes, size_t calls, const Span* span = nullptr) {
        auto& t = totals[{n, mode, name}];
        if (span) {
            if (t.last != pass) { ++t.steps; t.last = pass; }
            t.nodes += span->nodes;
        }
        t.calls += calls; t.us += us; t.flops += flops; t.bytes += bytes;
    }
};
thread_local Recorder* active = nullptr;

Session::Session(const char* path) {
    if (!path) {
        const char* v = std::getenv("STRATA_HY41_PROFILE");
        if (!v || !std::atoi(v)) return;
        path = "hy41-profile.json";
    }
    if (!*path || active) throw std::runtime_error("invalid Hy4 profile destination");
    auto f = std::fopen(path, "w");
    if (!f) throw std::runtime_error("cannot open Hy4 profile destination");
    std::fclose(f);
    active = new Recorder(path);
    enabled.store(true);
}
Session::~Session() {
    if (!active) return;
    enabled.store(false);
    flush();
    delete active;
    active = nullptr;
}
void host_compute(uint64_t ns, int rows) {
    if (ns && enabled.load(std::memory_order_relaxed)) {
        auto& c = cpu[rows > 0 && rows <= 16 ? rows : 0];
        c.ns.fetch_add(ns, std::memory_order_relaxed);
        c.count.fetch_add(1, std::memory_order_relaxed);
    }
}
void add(const char* stage, int rows, double us, uint64_t bytes, double flops, size_t calls) {
    if (calls) active->charge(rows, "pipeline", stage, us, flops, bytes, calls);
}
void begin(int rows) { active->rows = rows; ++active->pass; }

// Count top-level nodes added between this stage's two external events.
// Nested stage event nodes are instrumentation, not workload. Other streams
// joined to the capture can contribute nodes, so counts are inclusive.
static size_t capture_nodes(void* stream) {
    cudaStreamCaptureStatus status{};
    cudaGraph_t graph = nullptr;
    check(cudaStreamGetCaptureInfo(static_cast<cudaStream_t>(stream), &status, nullptr, &graph));
    if (status != cudaStreamCaptureStatusActive || !graph)
        throw std::logic_error("Hy4 stage outside capture");
    size_t count = 0;
    check(cudaGraphGetNodes(graph, nullptr, &count));
    return count;
}
void recording() { active->capturing = true; }
void start(const char* stage, void* stream, double flops, uint64_t bytes) {
    auto& r = *active;
    if (!r.capturing && r.used == r.pool.size()) r.pool.emplace_back();
    Span* s = r.capturing ? &r.pinned.emplace_back() : &r.pool[r.used++];
    if (!s->a) check(cudaEventCreate(&s->a));
    if (!s->b) check(cudaEventCreate(&s->b));
    s->stage = stage; s->flops = flops; s->bytes = bytes;
    check(cudaEventRecordWithFlags(s->a, static_cast<cudaStream_t>(stream),
                                   r.capturing ? cudaEventRecordExternal : cudaEventRecordDefault));
    if (r.capturing) {
        s->nodes = capture_nodes(stream);
        s->timers = ++r.timers;
    }
    r.stack.push_back(s);
}
void stop(void* stream, const char* mode) {
    auto& r = *active;
    if (r.stack.empty()) throw std::logic_error("unmatched Hy4 timer");
    auto* s = r.stack.back();
    r.stack.pop_back();
    if (r.capturing) {
        const size_t n = capture_nodes(stream);
        const size_t start = s->nodes + (r.timers - s->timers);
        if (n < start) ++r.errors;
        s->nodes = n >= start ? n - start : 0;
        ++r.timers;
    }
    check(cudaEventRecordWithFlags(s->b, static_cast<cudaStream_t>(stream),
                                   r.capturing ? cudaEventRecordExternal : cudaEventRecordDefault));
    if (r.capturing) r.captured.push_back(s);
    else r.pending.emplace_back(s, mode);
}
void launch(cudaGraphExec_t graph, bool captured) {
    auto& r = *active;
    if (captured) {
        r.capturing = false;
        r.graphs[graph] = std::move(r.captured);
        r.captured.clear();
    }
    auto it = r.graphs.find(graph);
    if (it == r.graphs.end()) { ++r.errors; return; }
    for (Span* s : it->second) r.pending.emplace_back(s, captured ? "capture_launch" : "replay");
}
void finish() {
    auto& r = *active;
    if (!r.stack.empty() || r.capturing) ++r.errors;
    // At pass completion the normal path already joined the streams. Never
    // synchronize between layers, or read a capture event before graph launch.
    for (const auto& p : r.pending) {
        float ms = 0;
        auto& s = *p.first;
        if (cudaEventSynchronize(s.b) != cudaSuccess || cudaEventElapsedTime(&ms,s.a,s.b) != cudaSuccess) {
            ++r.errors;
            continue;
        }
        r.charge(r.rows, p.second, s.stage, ms * 1000., s.flops, double(s.bytes), 1, &s);
    }
    r.pending.clear(); r.stack.clear(); r.captured.clear();
    r.capturing = false; r.used = 0;
}
void flush() {
    if (!active) return;
    auto& r = *active;
    for (int i=0; i<=16; ++i) {
        auto n = cpu[i].count.exchange(0);
        if (n) r.charge(i, "host", "moe_cpu_lane", cpu[i].ns.exchange(0)/1000., 0, 0, n);
    }
    auto* f = std::fopen(r.path.c_str(),"w");
    if (!f) { std::fprintf(stderr,"Hy4 profile write failed\n"); return; }
    std::fprintf(f, R"({"version":1,"device":"GA102 RTX 3090","peak_gbs":936,"peak_fp16_dense_tflops":142,"errors":%u,"stages":[)", r.errors);
    bool first = true;
    for (const auto& kv : r.totals) {
        const auto& [rows, mode, stage] = kv.first;
        const auto& t = kv.second;
        std::fprintf(f, R"(%s{"rows":%d,"mode":"%s","stage":"%s","calls":%zu,"us":%.4f,"mean_us":%.4f)",
                     first ? "" : ",\n", rows, mode.c_str(), stage.c_str(), t.calls, t.us, t.us/t.calls);
        first = false;
        if (t.steps) std::fprintf(f, R"(,"steps":%zu)", t.steps);
        if (mode == "capture_launch" || mode == "replay")
            std::fprintf(f, R"(,"nodes":%zu)", t.nodes);
        if (t.us > 0 && t.flops > 0) {
            const double rate = t.flops / (1.e6 * t.us);
            const int gpus = stage == "moe_ep2" ? 2 : stage == "moe_ep4" ? 4 : 1;
            std::fprintf(f, R"(,"logical_flops":%.0f,"tflops":%.5f,"peak_devices":%d,"fp16_peak_pct":%.4f)",
                         t.flops, rate, gpus, rate*100/(142.*gpus));
        }
        if (t.us > 0 && t.bytes > 0) {
            const double rate = t.bytes / (1.e3 * t.us);
            std::fprintf(f, R"(,"logical_bytes":%.0f,"gbs":%.5f)", t.bytes, rate);
            if (stage == "moe_pack_dma" || stage == "dsa_h2d") std::fprintf(f, R"(,"pcie4x16_peak_pct":%.4f)",rate*100/31.508);
            else if (stage != "p2p_exchange") std::fprintf(f, R"(,"gddr_peak_pct":%.4f)",rate*100/936.);
        }
        std::fputc('}',f);
    }
    std::fputs("]}\n",f);
    if (std::fclose(f)) std::fprintf(stderr,"Hy4 profile flush failed\n");
}
} // namespace strata::hy4_flash::profile
