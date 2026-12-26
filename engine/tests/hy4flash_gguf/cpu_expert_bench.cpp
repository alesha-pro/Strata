// Speed of the Hy4 CPU experts through the public CpuExperts API (the same source builds against the old ggml-cpu based
// library and against Strata's own row kernels), plus, with -DBENCH_OWN_ROWS, each row-kernel tier on one expert's three
// matrices on one thread.  usage: cpu_expert_bench [gate_up_type=12] [down_type=14] [workers=8] [experts=64] [iters=300] [--window|--mixed]
#include "strata/hy4flash_gguf/cpu_experts.hpp"
#include "strata/hy4flash_gguf/cpu/native_expert.hpp"

#ifdef BENCH_OWN_ROWS
#include "strata/hy4flash_gguf/cpu/own_rows.hpp"
#endif

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

namespace c = strata::hy4_flash::cpu;
using strata::hy4_flash::CpuExperts;
using Clock = std::chrono::steady_clock;

static size_t block_bytes(int t) {
#ifdef BENCH_OWN_ROWS
    return c::own_rows::block_bytes(t);
#else
    return t == 8 ? 34 : t == 12 ? 144 : 210;
#endif
}
static int block_elems(int t) { return t == 8 ? 32 : 256; }

static void fill(std::uint8_t* row, int type, long k, std::uint32_t& s) {
    const size_t bb = block_bytes(type), nb = static_cast<size_t>(k / block_elems(type));
    for (size_t b = 0; b < nb; ++b) {
        std::uint8_t* p = row + b * bb;
        for (size_t i = 0; i < bb; ++i) { s = s * 1664525u + 1013904223u; p[i] = static_cast<std::uint8_t>(s >> 16); }
        auto put = [&](size_t at) { s = s * 1664525u + 1013904223u; const unsigned h = 0x0900 + (s >> 16) % 0x300; p[at] = h & 255; p[at + 1] = h >> 8; };
        if (type == 14) put(208);
        else if (type == 12) { put(0); put(2); }
        else put(type == 11 ? 108 : 0);
    }
}

static double median(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }

int main(int argc, char** argv) {
    const int gt = argc > 1 ? std::atoi(argv[1]) : 12, dt = argc > 2 ? std::atoi(argv[2]) : 14;
    const int workers = argc > 3 ? std::atoi(argv[3]) : 8, nexp = argc > 4 ? std::atoi(argv[4]) : 64;
    const int iters = argc > 5 ? std::atoi(argv[5]) : 300;
    const bool window = argc == 7 && std::strcmp(argv[6], "--window") == 0;
    const bool mixed = argc == 7 && std::strcmp(argv[6], "--mixed") == 0;
    if (nexp < 1 || iters < 1 || (argc > 6 && !window && !mixed)) return 2;
    const int dim = 1536, ff = 1536;
    std::string err;
    c::NativeFmt f{};
    if (!CpuExperts::make_format(gt, dt, dim, ff, 10.f, f, err, true)) { std::printf("make_format: %s\n", err.c_str()); return 2; }
    std::printf("expert bytes %zu (gate/up type %d, down type %d), %d experts = %.0f MB, workers %d\n", f.bytes, gt, dt, nexp,
                double(f.bytes) * nexp / 1e6, workers);
    std::vector<std::vector<std::uint8_t>> blobs(static_cast<size_t>(nexp), std::vector<std::uint8_t>(f.bytes));
    std::uint32_t seed = 7;
    for (auto& b : blobs) {
        for (int r = 0; r < ff; ++r) fill(b.data() + r * f.gu_row, gt, dim, seed);
        for (int r = 0; r < ff; ++r) fill(b.data() + f.up_off + r * f.gu_row, gt, dim, seed);
        for (int r = 0; r < dim; ++r) fill(b.data() + f.down_off + r * f.d_row, dt, ff, seed);
    }
#ifdef BENCH_OWN_ROWS
    if (window || mixed) {
        // Same packed Q8_1 inputs and FP32 rank scatter as a canonical cache miss.
        // Rotate the working set across calls. GB/s counts logical weight bytes,
        // not hardware counters. "effective" counts the equivalent M singleton calls.
        f.q8_1 = true;
        CpuExperts pool(workers, true);
        constexpr int max_m = 8;
        std::vector<float> x(max_m * dim), parts(max_m * 16 * dim);
        std::vector<uint8_t> packed(max_m * f.act_bytes);
        for (int t = 0; t < max_m; ++t) {
            for (int i = 0; i < dim; ++i) x[t*dim+i] = std::sin(i*.051f+t)*1.7f;
            c::native_quant_act(f, x.data()+t*dim, packed.data()+t*f.act_bytes);
        }
        CpuExperts::WindowJob jobs[16]{};
        double single = 0;
        auto measure = [&](int count, int m, int gap_us) {
            std::vector<double> times;
            for (int it = 0; it < iters + 20; ++it) {
                for (int j = 0; j < count; ++j) {
                    auto& job = jobs[j];
                    const auto* w = blobs[(size_t(it)*count+j)%nexp].data();
                    job.plane[0] = w;
                    job.plane[1] = w + f.up_off;
                    job.plane[2] = w + f.down_off;
                    // Leave the heaviest expert last to expose an uneven tail.
                    job.count = mixed && j+1 < count ? 1+j%3 : m;
                    for (int t = 0; t < job.count; ++t) job.entries[t] = t*16 + (j+t)%16;
                }
                if (gap_us) std::this_thread::sleep_for(std::chrono::microseconds(gap_us));
                const auto start = Clock::now();
                if (!pool.compute_window(f, jobs, count, m, nullptr, parts.data(), err, packed.data())) {
                    std::fprintf(stderr, "%s\n", err.c_str());
                    return 3;
                }
                const auto elapsed = Clock::now()-start;
                if (it >= 20) times.push_back(std::chrono::duration<double, std::micro>(elapsed).count());
            }
            std::sort(times.begin(),times.end());
            const double med = times[times.size()/2];
            if (mixed) {
                std::printf("experts=%d last_M=%d gap_us=%d median_us/call=%.3f p90_us/call=%.3f\n",
                            count, m, gap_us, med, times[times.size()*9/10]);
                return 0;
            }
            const double us = med/count;
            if (m == 1) single = us;
            const double bw = f.bytes/(us*1e3);
            std::printf("M=%d experts=%d median_us/expert=%.3f weight_GB/s=%.2f effective_GB/s=%.2f vs_single=%.3fx\n",
                        m, count, us, bw, m*bw, m*single/us);
            return 0;
        };
        if (mixed) {
            for (int n : {1,2,4,8,16}) if (n <= nexp)
                for (int gap : {0,1000}) {
                    if (n == 1 && measure(n,1,gap)) return 3;
                    if (measure(n,8,gap)) return 3;
                }
        } else {
            for (int m : {1,2,4,8}) if (measure(std::min(8,nexp),m,0)) return 3;
        }
        return 0;
    }
#endif
    std::vector<float> x(dim);
    for (int i = 0; i < dim; ++i) x[i] = std::sin(i * .051f) * 1.7f;
    CpuExperts pool(workers);
    std::vector<float> parts(16 * dim);
    for (int count : {1, 16}) {
        if (count > nexp) continue;
        std::vector<double> t;
        for (int it = 0; it < iters + 20; ++it) {
            std::array<const std::uint8_t*, 16> g{}, u{}, d{};
            int ranks[16];
            for (int j = 0; j < count; ++j) {
                const auto& b = blobs[static_cast<size_t>((it * count + j) % nexp)];
                g[j] = b.data(); u[j] = b.data() + f.up_off; d[j] = b.data() + f.down_off; ranks[j] = j;
            }
            const auto a = Clock::now();
            if (!pool.compute(f, g.data(), u.data(), d.data(), ranks, count, x.data(), parts.data(), err)) { std::printf("compute: %s\n", err.c_str()); return 3; }
            const auto e = Clock::now();
            if (it >= 20) t.push_back(std::chrono::duration<double, std::micro>(e - a).count());
        }
        const double m = median(t);
        std::printf("pool compute, %2d expert(s) per call: median %8.1f us per call, %7.1f us per expert, %6.2f GB/s of weights\n", count, m,
                    m / count, double(f.bytes) * count / (m * 1e3));
    }
#ifdef BENCH_OWN_ROWS
    namespace rows = c::own_rows;
    std::vector<float> in(dim), hq_in(ff);
    for (rows::Tier tier : {rows::Tier::Scalar, rows::Tier::Avx2, rows::Tier::Vnni}) {
        if (!rows::available(tier)) continue;
        const rows::Kernels& K = rows::kernels(tier);
        std::vector<std::uint8_t> a(static_cast<size_t>(dim / 32) * 40);
        K.quant(x.data(), dim, a.data());
        const void* ap[1] = {a.data()};
        std::vector<float> out(static_cast<size_t>(ff));
        float* op[1] = {out.data()};
        const auto& b = blobs[0];
        double tm[3];
        for (int mtx = 0; mtx < 3; ++mtx) {
            const std::uint8_t* w = b.data() + (mtx == 0 ? 0 : mtx == 1 ? f.up_off : f.down_off);
            const int type = mtx == 2 ? dt : gt;
            const size_t rb = mtx == 2 ? f.d_row : f.gu_row;
            std::vector<double> t;
            for (int it = 0; it < 60; ++it) {
                const auto s0 = Clock::now();
                K.for_type(type)(w, rb, mtx == 2 ? ff : dim, ap, 1, 0, 1536, op);
                const auto s1 = Clock::now();
                if (it >= 10) t.push_back(std::chrono::duration<double, std::micro>(s1 - s0).count());
            }
            tm[mtx] = median(t);
        }
        std::vector<double> tq;
        for (int it = 0; it < 200; ++it) {
            const auto s0 = Clock::now();
            K.quant(x.data(), dim, a.data());
            const auto s1 = Clock::now();
            tq.push_back(std::chrono::duration<double, std::micro>(s1 - s0).count());
        }
        std::printf("tier %-6s one thread, hot (one expert): gate %7.1f us, up %7.1f us, down %7.1f us, 1536-value quantise %5.2f us\n", K.name,
                    tm[0], tm[1], tm[2], median(tq));
    }
#endif
    return 0;
}
