// src/kernels/hc_q8_bigblk_parity.cpp - STRATA_HC_Q8_BIGBLK=1 (kernels/cuda/hc_q8_bigblk.cuh) against the default Q8_0 hyper-connection
// read, in one process and through fused_gr_read_multi: every output byte at T = 1..8, with and without the self-commit, with Q8_0, bf16
// and no inject rows, on normal data and on zeros / huge / tiny activations with zero and subnormal weight scales.  No model.
//     hc_q8_bigblk_parity [--bench]      --bench adds the time of one read with cold weights, default and big blocks in turn
// Exit 77 (skipped): not a q4_lite build, or not an sm_86 card with 64 SMs or more.
#include "strata/core/geometry.hpp"
#include "strata/kernels/fused_gr.hpp"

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
constexpr int N = 2048, HC = 4, D = N * HC, LR = 256, TM = 8, Q81 = N / 32 * 36, OUT = LR + 2 * HC + N;
void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) { std::printf("%s: %s\n", w, cudaGetErrorString(e)); std::exit(3); }
}
template <class V> V* dev(size_t n) { V* p = nullptr; ck(cudaMalloc((void**) &p, n * sizeof(V)), "alloc"); return p; }
template <class V> void put(V* p, const std::vector<V>& v) { ck(cudaMemcpy(p, v.data(), v.size() * sizeof(V), cudaMemcpyHostToDevice), "copy"); }
template <class V> V* up(const std::vector<V>& v) { V* p = dev<V>(v.size()); put(p, v); return p; }
void big(bool on) {
#if defined(_WIN32)
    _putenv_s("STRATA_HC_Q8_BIGBLK", on ? "1" : "0");
#else
    setenv("STRATA_HC_Q8_BIGBLK", on ? "1" : "0", 1);
#endif
}
struct Weights { float* norm; uint8_t *down, *up, *inj; uint16_t* inj_bf16; };
std::vector<uint8_t> q8_0(std::mt19937& g, size_t rows, size_t cols, bool edge) {   // scales around 2^-10, codes uniform
    std::vector<uint8_t> o(rows * cols / 32 * 34);
    for (size_t b = 0; b < o.size() / 34; ++b) {
        const uint16_t h = edge && g() % 64 == 0 ? (uint16_t) (g() % 3u) : (uint16_t) ((4u + g() % 3u) << 10 | (g() & 1023u));
        std::memcpy(&o[b * 34], &h, 2);
        for (int i = 0; i < 32; ++i) o[b * 34 + 2 + i] = (uint8_t) (int8_t) ((int) (g() % 255u) - 127);
    }
    return o;
}
}  // namespace

int main(int argc, char** argv) {
    const bool bench = argc > 1 && std::strcmp(argv[1], "--bench") == 0;
    const auto& geo = strata::core::kCompiledGeometry;
    cudaDeviceProp p{};
    if (geo.n_embd != N || geo.hc != HC || geo.hc_lr != LR || cudaGetDeviceProperties(&p, 0) != cudaSuccess || p.major != 8 || p.minor != 6 ||
        p.multiProcessorCount < 64) {
        std::printf("skipped: needs a q4_lite build and an sm_86 card with 64 SMs or more\n");
        return 77;
    }
    std::mt19937 g(11);
    std::normal_distribution<float> nd(0.f, 1.f);
    auto rnd = [&](size_t n, float scale, float add) { std::vector<float> v(n); for (auto& x : v) x = add + scale * nd(g); return v; };
    std::vector<float> R0[2], bo0[2];
    std::vector<Weights> W;
    for (int e = 0; e < 2; ++e) {
        R0[e] = rnd((size_t) TM * D, 1.f, 0.f); bo0[e] = rnd((size_t) TM * N, .5f, 0.f);
        if (e) for (int i = 0; i < D; ++i) { R0[e][D + i] = 0.f; R0[e][2 * D + i] *= 1e15f; R0[e][3 * D + i] *= 1e-30f; if (i < N) bo0[e][N + i] = 0.f; }
    }
    for (int i = 0; i < 8; ++i) {   // odd sets: the edge scales
        std::vector<uint16_t> b((size_t) HC * D);
        for (auto& x : b) { const float f = .02f * nd(g); uint32_t u; std::memcpy(&u, &f, 4); x = (uint16_t) (u >> 16); }
        W.push_back({ up(rnd(D, .3f, 1.f)), up(q8_0(g, LR, D, i & 1)), up(q8_0(g, D, LR, i & 1)), up(q8_0(g, HC, D, false)), up(b) });
    }
    float *R = dev<float>((size_t) TM * D), *bo = dev<float>((size_t) TM * N), *ij = up(rnd(TM * HC, 1.f, 0.f));
    float *xn = dev<float>((size_t) TM * D), *out = dev<float>((size_t) TM * OUT);
    uint8_t* q81 = dev<uint8_t>((size_t) TM * Q81);
    unsigned* cnt = up(std::vector<unsigned>(N / 32, 0u));
    cudaStream_t s; ck(cudaStreamCreate(&s), "stream");
    auto args = [&](const Weights& w, int T, bool apply, int inject) {   // inject 0 none, 1 Q8_0, 2 bf16
        std::vector<K::FusedGrArgs> a(T);
        for (int t = 0; t < T; ++t) {
            float* o = out + (size_t) t * OUT;
            a[t].R = a[t].R_out = R + (size_t) t * D; a[t].apply = apply; a[t].bo_prev = bo + (size_t) t * N; a[t].inj_prev = ij + (size_t) t * HC;
            a[t].w_norm = w.norm; a[t].q8_down = w.down; a[t].q8_up = w.up;
            a[t].q8_inject = inject == 1 ? w.inj : nullptr; a[t].w_inject = inject == 2 ? w.inj_bf16 : nullptr;
            a[t].w_down = (const uint16_t*) w.down; a[t].w_up = (const uint16_t*) w.up;   // not read by the Q8_0 path
            a[t].lo = o; a[t].rs = o + LR; a[t].inject_out = o + LR + HC; a[t].mixed = o + LR + 2 * HC;
            a[t].q8_mixed = q81 + (size_t) t * Q81; a[t].q8_cnt = cnt;
        }
        return a;
    };
    auto read = [&](const std::vector<K::FusedGrArgs>& a, int e) {   // the outputs of one read: R, then rs / inject / mixed, then the q8_1 image
        const int T = (int) a.size();
        put(R, R0[e]); put(bo, bo0[e]);
        ck(cudaMemset(out, 0, (size_t) TM * OUT * 4), "clear"); ck(cudaMemset(q81, 0, (size_t) TM * Q81), "clear");
        K::fused_gr_read_multi(a.data(), T, xn, s);
        ck(cudaStreamSynchronize(s), "read");
        std::vector<uint8_t> r((size_t) T * (D + OUT) * 4 + (size_t) T * Q81);
        ck(cudaMemcpy(r.data(), R, (size_t) T * D * 4, cudaMemcpyDeviceToHost), "back");
        ck(cudaMemcpy(r.data() + (size_t) T * D * 4, out, (size_t) T * OUT * 4, cudaMemcpyDeviceToHost), "back");
        ck(cudaMemcpy(r.data() + (size_t) T * (D + OUT) * 4, q81, (size_t) T * Q81, cudaMemcpyDeviceToHost), "back");
        for (int t = 0; t < T; ++t) std::memset(&r[((size_t) T * D + (size_t) t * OUT) * 4], 0, LR * 4);   // lo is a workspace
        return r;
    };
    int cases = 0, bad = 0;
    for (int T = 1; T <= TM; ++T)
        for (int v = 0; v < 24; ++v) {   // self-commit x inject x activations x weight scales
            const auto a = args(W[(v >> 1) & 1], T, v & 1, v / 8);
            const int e = (v >> 2) & 1;
            big(false); const long long n0 = K::fused_gr_hc_q8_bigblk_reads(); const auto want = read(a, e);
            big(true);  const long long n1 = K::fused_gr_hc_q8_bigblk_reads(); const auto got = read(a, e);
            size_t diff = 0;
            for (size_t i = 0; i < want.size(); ++i) diff += want[i] != got[i];
            const bool ran = n1 == n0 && K::fused_gr_hc_q8_bigblk_reads() == n1 + 1;   // the switch picked the kernels, and only when set
            ++cases;
            if (diff || !ran) { ++bad; std::printf("T=%d case %d: %zu bytes differ%s\n", T, v, diff, ran ? "" : ", the big-block read did not run as asked"); }
        }
    std::printf("%s: %d cases, %d bad (%s, %d SMs)\n", bad ? "FAIL" : "PASS", cases, bad, p.name, p.multiProcessorCount);
    if (!bench) return bad ? 1 : 0;
    cudaEvent_t e0, e1; ck(cudaEventCreate(&e0), "event"); ck(cudaEventCreate(&e1), "event");
    put(R, R0[0]); put(bo, bo0[0]);
    for (int T = 1; T <= TM; ++T) {
        double us[2] = { 1e9, 1e9 };
        for (int round = 0; round < 8; ++round) {
            const int m = (round ^ (round >> 1)) & 1;   // A B B A A B B A
            big(m == 1);
            for (int i = 0; i < 520; ++i) {
                if (i == 20) ck(cudaEventRecord(e0, s), "event");
                K::fused_gr_read_multi(args(W[i % 8], T, true, 1).data(), T, xn, s);
            }
            ck(cudaEventRecord(e1, s), "event"); ck(cudaEventSynchronize(e1), "event");
            float ms = 0; ck(cudaEventElapsedTime(&ms, e0, e1), "event"); us[m] = std::min(us[m], 1e3 * ms / 500);
        }
        std::printf("T=%d  default %.2f us  big blocks %.2f us  (%+.1f%%)\n", T, us[0], us[1], 100.0 * (us[1] / us[0] - 1));
    }
    return bad ? 1 : 0;
}
