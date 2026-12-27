// src/kernels/dense_bigblk_parity.cpp - STRATA_DENSE_BIGBLK=1 (kernels/cuda/dense_bigblk.cu) against the kernels it replaces, in one
// process and through native_mmvq: every output byte at 1..8 columns for every shape and weight type it has, on normal data, with zero,
// huge and tiny activations and zero and subnormal weight scales, and with every code at its extreme; launched directly and replayed from
// a CUDA graph.  Where native_mmvq_il runs the call by default, that output is compared too.  No model.
//     dense_bigblk_parity [--bench]      --bench adds the time of one call with cold weights, default and large blocks in turn
// Exit 77 (skipped): not a q4_lite build (or STRATA_Q4_OPT=0), or not an sm_86 card with 64 SMs or more.
#include "strata/core/q4_opt.hpp"
#include "strata/kernels/dense_bigblk.hpp"
#include "strata/kernels/native_mmvq.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace K = strata::kernels;
namespace {
constexpr int TM = 8, GUARD = 64;   // columns; floats behind the output that nobody may write
void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) { std::printf("%s: %s\n", w, cudaGetErrorString(e)); std::exit(3); }
}
void big(const char* v) {   // the switch: "1", "0", or nullptr for unset
#if defined(_WIN32)
    _putenv_s("STRATA_DENSE_BIGBLK", v ? v : "");
#else
    if (v) setenv("STRATA_DENSE_BIGBLK", v, 1);
    else unsetenv("STRATA_DENSE_BIGBLK");
#endif
}
struct Shape { const char* name; int type, n_in, n_out, bytes, scale[2]; };   // bytes of 256 weights; where their fp16 scales are
const Shape SHAPES[] = {
    {"IQ4_XS 2048->4096", 23, 2048, 4096, 136, {0, -1}},  {"IQ4_XS 2048->8192", 23, 2048, 8192, 136, {0, -1}},
    {"Q4_K 2048->4096", 12, 2048, 4096, 144, {0, 2}},     {"Q4_K 2048->8192", 12, 2048, 8192, 144, {0, 2}},
    {"Q5_K 2048->4096", 13, 2048, 4096, 176, {0, 2}},     {"Q5_K 2048->8192", 13, 2048, 8192, 176, {0, 2}},
    {"IQ4_XS 4096->2048", 23, 4096, 2048, 136, {0, -1}},  {"Q4_K 4096->2048", 12, 4096, 2048, 144, {0, 2}},
    {"Q5_K 4096->2048", 13, 4096, 2048, 176, {0, 2}},     {"Q6_K 4096->2048", 14, 4096, 2048, 210, {208, -1}},
};
// random codes, fp16 scales of either sign around 2^-10; top: every byte of a row the same, 0xff, 0x00, 0x80 or 0x7f
std::vector<uint8_t> weights(std::mt19937& g, const Shape& s, bool edge, bool top = false) {
    const size_t row = (size_t) s.n_in / 256 * s.bytes;
    std::vector<uint8_t> w(row * s.n_out);
    static constexpr uint8_t TOP[4] = {0xff, 0x00, 0x80, 0x7f};
    for (size_t i = 0; i < w.size(); ++i) w[i] = top ? TOP[i / row % 4] : (uint8_t) g();
    for (size_t b = 0; b < w.size(); b += s.bytes)
        for (int at : s.scale) {
            if (at < 0) continue;
            const uint16_t h = edge && g() % 8 == 0 ? (uint16_t) (g() % 3u) : (uint16_t) ((g() & 1u) << 15 | (4u + g() % 3u) << 10 | (g() & 1023u));
            std::memcpy(&w[b + at], &h, 2);
        }
    return w;
}
}  // namespace

int main(int argc, char** argv) {
    const bool bench = argc > 1 && std::strcmp(argv[1], "--bench") == 0;
    cudaDeviceProp p{};
    if (!strata::core::q4_opt_enabled() || cudaGetDeviceProperties(&p, 0) != cudaSuccess || p.major != 8 || p.minor != 6 ||
        p.multiProcessorCount < 64) {
        std::printf("skipped: needs a q4_lite build and an sm_86 card with 64 SMs or more\n");
        return 77;
    }
    if (std::getenv("STRATA_B6_MMVQ_ROWS") == nullptr) K::native_mmvq_set_b6_rows(1);   // the engine's own default on sm_86 (nv_defaults.cpp)
    std::mt19937 g(7);
    std::normal_distribution<float> nd(0.f, 1.f);
    cudaStream_t s; ck(cudaStreamCreate(&s), "stream");
    float *x = nullptr, *y = nullptr;
    void *xq = nullptr, *xil = nullptr;
    ck(cudaMalloc((void**) &x, (size_t) TM * 4096 * 4), "alloc"); ck(cudaMalloc((void**) &y, ((size_t) TM * 8192 + GUARD) * 4), "alloc");
    ck(cudaMalloc(&xq, K::native_q8_1_bytes(4096, TM)), "alloc"); ck(cudaMalloc(&xil, K::native_q8_1_il_bytes(4096, TM)), "alloc");
    auto activations = [&](int n_in, bool edge, bool top = false) {   // TM columns, quantized as the engine does; top: +-1 by column
        std::vector<float> v((size_t) TM * n_in);
        for (size_t i = 0; i < v.size(); ++i) {
            const size_t kind = edge ? i / 32 % 4 : 0;   // by q8_1 block: normal, zero, huge, tiny (its fp16 scale is subnormal)
            v[i] = top ? (i / n_in % 2 ? -1.f : 1.f) : kind == 1 ? 0.f : nd(g) * (kind == 2 ? 300.f : kind == 3 ? 1e-4f : 1.f);
        }
        ck(cudaMemcpy(x, v.data(), v.size() * 4, cudaMemcpyHostToDevice), "copy");
        K::native_quantize_q8_1(x, xq, n_in, TM, s);
        ck(cudaStreamSynchronize(s), "quantize");
    };
    // the single-column calls that stay with the default kernels
    auto kept = [](const Shape& c, int T) { return T == 1 && (c.n_out == 2048 || (c.type == 13 && c.n_out == 4096)); };
    // one call as the engine makes it: the interleaved kernel where it runs, else native_mmvq
    auto il_runs = [&](const Shape& c, int T) { return T >= 2 && K::native_mmvq_il_supported(c.type, T, c.n_out, c.n_in); };
    auto call = [&](const Shape& c, const void* w, int T, bool il) {
        if (il) K::native_mmvq_il(c.type, w, xq, xil, y, c.n_in, c.n_out, T, s);
        else K::native_mmvq(c.type, w, xq, y, c.n_in, c.n_out, T, s);
    };
    auto output = [&](const Shape& c, const void* w, int T, bool il, bool graph = false) {
        std::vector<uint8_t> r(((size_t) T * c.n_out + GUARD) * 4);
        ck(cudaMemset(y, 0x5a, r.size()), "clear");
        if (il) K::native_q8_1_interleave(xq, xil, c.n_in, T, s);
        if (graph) {
            cudaGraph_t gr; cudaGraphExec_t ex;
            ck(cudaStreamSynchronize(s), c.name);
            ck(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal), "capture");
            call(c, w, T, il);
            ck(cudaStreamEndCapture(s, &gr), "capture"); ck(cudaGraphInstantiate(&ex, gr, 0), "graph"); ck(cudaGraphLaunch(ex, s), "graph");
            ck(cudaStreamSynchronize(s), c.name); ck(cudaGraphExecDestroy(ex), "graph"); ck(cudaGraphDestroy(gr), "graph");
        } else {
            call(c, w, T, il);
        }
        ck(cudaStreamSynchronize(s), c.name);
        ck(cudaMemcpy(r.data(), y, r.size(), cudaMemcpyDeviceToHost), "back");
        return r;
    };
    int cases = 0, bad = 0;
    for (const Shape& c : SHAPES)
        for (int data = 0; data < 5; ++data) {   // 0 to 3: bit 0 edge activations, bit 1 edge weight scales; 4: extreme codes
            const auto h = weights(g, c, data & 2, data == 4);
            void* w = nullptr; ck(cudaMalloc(&w, h.size()), "alloc"); ck(cudaMemcpy(w, h.data(), h.size(), cudaMemcpyHostToDevice), "copy");
            activations(c.n_in, data & 1, data == 4);
            for (int T = 1; T <= TM; ++T) {
                big(data & 1 ? "0" : nullptr);
                const long long n0 = K::dense_bigblk_calls();
                const bool il = il_runs(c, T);
                const auto want = output(c, w, T, false);
                const bool same_il = !il || output(c, w, T, true) == want;
                const long long n1 = K::dense_bigblk_calls();
                big("1");
                const bool declined = !K::native_mmvq_il_supported(c.type, T, c.n_out, c.n_in);   // so the engine skips the interleaved copy
                const auto got = output(c, w, T, false);
                const bool same_graph = output(c, w, T, false, true) == want;
                const bool ran = n1 == n0 && K::dense_bigblk_calls() == n1 + (kept(c, T) ? 0 : 2) && declined;   // taken when set, and only then
                size_t diff = 0, finite = 0;
                for (size_t i = 0; i < want.size(); ++i) diff += want[i] != got[i];
                for (size_t i = 0; i < (size_t) T * c.n_out; ++i) { uint32_t u; std::memcpy(&u, &want[i * 4], 4); finite += (u & 0x7f800000u) != 0x7f800000u; }
                ++cases;
                if (diff || !same_graph || !same_il || !ran || finite != (size_t) T * c.n_out) {
                    ++bad;
                    std::printf("%s, %d columns, data %d: %zu bytes differ%s%s%s%s\n", c.name, T, data, diff, same_graph ? "" : ", the graph replay differs",
                                same_il ? "" : ", the two default kernels differ",
                                ran ? "" : ", the large-block kernel did not run as asked", finite == (size_t) T * c.n_out ? "" : ", the reference is not finite");
                }
            }
            ck(cudaFree(w), "free");
        }
    // a shape with the same row count that is not theirs (a K-quant shared expert) keeps its kernel
    big("1");
    const bool other = K::native_mmvq_il_supported(12, 4, 2048, 512);
    big(nullptr);
    if (other != K::native_mmvq_il_supported(12, 4, 2048, 512)) { ++bad; std::printf("512->2048: the switch changed the kernel choice\n"); }
    std::printf("%s: %d cases, %d bad (%s, %d SMs)\n", bad ? "FAIL" : "PASS", cases, bad, p.name, p.multiProcessorCount);
    if (!bench) return bad ? 1 : 0;

    cudaEvent_t e0, e1; ck(cudaEventCreate(&e0), "event"); ck(cudaEventCreate(&e1), "event");
    std::printf("one call, us; the default's native_q8_1_interleave launch is not counted\n");
    for (const Shape& c : SHAPES) {
        constexpr int COPIES = 8;   // 36 to 92 MB: every call finds its weights cold
        const auto h = weights(g, c, false);
        uint8_t* w = nullptr; ck(cudaMalloc((void**) &w, h.size() * COPIES), "alloc");
        for (int i = 0; i < COPIES; ++i) ck(cudaMemcpy(w + i * h.size(), h.data(), h.size(), cudaMemcpyHostToDevice), "copy");
        activations(c.n_in, false);
        for (int T = kept(c, 1) ? 2 : 1; T <= TM; ++T) {
            double us[2] = {1e9, 1e9};
            big(nullptr);
            const bool il = il_runs(c, T);
            if (il) K::native_q8_1_interleave(xq, xil, c.n_in, T, s);
            for (int round = 0; round < 8; ++round) {
                const int m = (round ^ (round >> 1)) & 1;   // A B B A A B B A
                big(m == 1 ? "1" : nullptr);
                for (int i = 0; i < 520; ++i) {
                    if (i == 20) ck(cudaEventRecord(e0, s), "event");
                    call(c, w + (i % COPIES) * h.size(), T, m == 0 && il);
                }
                ck(cudaEventRecord(e1, s), "event"); ck(cudaEventSynchronize(e1), "event");
                float ms = 0; ck(cudaEventElapsedTime(&ms, e0, e1), "event"); us[m] = std::min(us[m], 1e3 * ms / 500);
            }
            std::printf("%-18s T=%d  default%s %6.2f  large blocks %6.2f  (%+.1f%%)\n", c.name, T, il ? " (il)" : "     ", us[0], us[1], 100.0 * (us[1] / us[0] - 1));
        }
        ck(cudaFree(w), "free");
    }
    return bad ? 1 : 0;
}
