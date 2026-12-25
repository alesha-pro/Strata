// SPDX-License-Identifier: MIT
// Isolate the five DFly2.1 FFNs. Time graph replay only, including the
// two activation quantizers, without the attention or target head.
#include "own/dfly_q8.cuh"
#include "own/dfly_head.cuh"
#include <algorithm>
#include "strata/artifact/gguf_reader.hpp"
#include <cmath>
#include <cstdio>
#include <stdexcept>

using namespace strata::hy4_flash;

static void check(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
struct Allocation {
    void* p = nullptr;
    Allocation() = default;
    explicit Allocation(size_t n) { check(cudaMalloc(&p, n)); }
    Allocation(const Allocation&) = delete;
    ~Allocation() { if (p) cudaFree(p); }
    float* f() { return static_cast<float*>(p); }
    void upload(const void* src, size_t n) {
        check(cudaMalloc(&p, n));
        check(cudaMemcpy(p, src, n, cudaMemcpyHostToDevice));
    }
};

// Reuse one captured selector for consecutive inputs, including cutoffs
// with thousands of ties spanning CTA boundaries and both signed zeros.
static void check_selection(cudaStream_t s) {
    using namespace sm86::head;
    Allocation data(V * sizeof(float)), list(N * sizeof(int)), scratch(sizeof(Threshold));
    auto* state = static_cast<Threshold*>(scratch.p);
    check(cudaMemsetAsync(state, 0, sizeof(*state), s));
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    check(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
    select(data.f(), state, static_cast<int*>(list.p), s);
    check(cudaStreamEndCapture(s, &graph));
    check(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    std::vector<float> scores(V);
    std::vector<int> ids(N), order(V);
    for (int test = 0; test < 8; ++test) {
        for (int i = 0; i < V; ++i) {
            float x = std::sin(.017f * i);
            switch (test) {
                case 0: x = -1.f; break;
                case 1: x = i % 2 ? -0.f : 0.f; break;
                case 2: x = float(i % 29) - 38.f; break;
                case 3: x = i >= V - N ? 1.f : 0.f; break;
                case 4: x = i % 5 ? -FLT_MAX : float(i % 341); break;
                case 5: x = 1 + x * 1.e-5f; break;
                case 6: x = i >= V - N/2 ? FLT_MAX : 12.f; break;
            }
            scores[i] = x;
            order[i] = i;
        }
        check(cudaMemcpyAsync(data.p, scores.data(), V * 4, cudaMemcpyHostToDevice, s));
        check(cudaGraphLaunch(exec, s));
        check(cudaMemcpyAsync(ids.data(), list.p, N * 4, cudaMemcpyDeviceToHost, s));
        check(cudaStreamSynchronize(s));
        std::partial_sort(order.begin(), order.begin() + N, order.end(), [&](int a, int b) {
            return scores[a] == scores[b] ? a < b : scores[a] > scores[b];
        });
        std::sort(order.begin(), order.begin() + N);
        std::sort(ids.begin(), ids.end());
        if (!std::equal(ids.begin(), ids.end(), order.begin())) throw std::runtime_error("shortlist mismatch");
    }
    check(cudaGraphExecDestroy(exec));
    check(cudaGraphDestroy(graph));
    std::puts("PASS exact top-512 on eight graph replays with ties");
}

int main(int argc, char** argv) try {
    if (argc != 2) throw std::runtime_error("usage: hy41_draft_test draft.gguf");
    constexpr int n = 3072, ff = 9216, width = 7, layers = 5;
    constexpr size_t bytes = size_t(n)*ff/32*34;
    strata::GgufFile f(argv[1]);
    Allocation weights[2][layers][3];
    std::vector<char> tmp;
    const char* names[] = {"gate", "up", "down"};
    for (int i = 0; i < layers; ++i) for (int r = 0; r < 3; ++r) {
        auto* t = f.find("blk." + std::to_string(i) + ".ffn_" + names[r] + ".weight");
        if (!t || t->type != 8 || strata::tensor_payload_bytes(*t) != bytes ||
            t->offset + bytes > f.file_size() - f.data_start())
            throw std::runtime_error("expected five DFly2.1 Q8_0 FFNs");
        auto* src = f.tensor_data(*t);
        weights[0][i][r].upload(src, bytes);
        sm86::draft::pack(tmp, src, bytes);
        weights[1][i][r].upload(tmp.data(), bytes);
    }
    std::vector<float> x(width*n), ref(layers*width*n), out(ref.size());
    for (size_t j = 0; j < x.size(); ++j) x[j] = std::sin(float(j)*.17f);
    Allocation dx, q(own::act_size(n, width)), h(own::act_size(ff, width)),
               g(width*ff*4), u(width*ff*4), y(out.size()*4);
    dx.upload(x.data(), x.size()*4);
    cudaStream_t s;
    check(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    check_selection(s);
    cudaEvent_t start, end;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&end));
    for (int m = 1; m <= width; ++m) for (int packed : {0, 1}) {
        auto run = [&] {
            for (int i = 0; i < layers; ++i) {
                auto* w = weights[packed][i];
                float* dst = y.f() + i*m*n;
                own::quantize_act(dx.f(), q.p, n, m, s);
                if (packed) sm86::draft::window<n>(m, w[0].p, q.p, g.f(), ff, s, w[1].p, u.f());
                else if (!own::mmvq_pair(8, w[0].p, w[1].p, q.p, g.f(), u.f(), n, ff, m, s)) {
                    own::mmvq(8, w[0].p, q.p, g.f(), n, ff, m, s);
                    own::mmvq(8, w[1].p, q.p, u.f(), n, ff, m, s);
                }
                own::swiglu_quantize_act(g.f(), u.f(), h.p, ff, m, s);
                if (packed) sm86::draft::window<ff>(m, w[2].p, h.p, dst, n, s);
                else own::mmvq(8, w[2].p, h.p, dst, ff, n, m, s);
            }
        };
        run();
        check(cudaStreamSynchronize(s));
        cudaGraph_t graph;
        cudaGraphExec_t exec;
        check(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
        run();
        check(cudaStreamEndCapture(s, &graph));
        check(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        for (int j = 0; j < 5; ++j) check(cudaGraphLaunch(exec, s));
        check(cudaEventRecord(start, s));
        constexpr int rounds = 50;
        for (int j = 0; j < rounds; ++j) check(cudaGraphLaunch(exec, s));
        check(cudaEventRecord(end, s));
        check(cudaEventSynchronize(end));
        float ms;
        check(cudaEventElapsedTime(&ms, start, end));
        ms /= rounds;
        const int count = m*n*layers;
        check(cudaMemcpy(out.data(), y.p, count*4, cudaMemcpyDeviceToHost));
        for (int i = 0; i < count; ++i)
            if (!std::isfinite(out[i])) throw std::runtime_error("non-finite FFN");
        if (!packed) ref = out;
        else if (std::memcmp(ref.data(), out.data(), count*4)) throw std::runtime_error("FFN mismatch");
        std::printf("five_ffn K=%d packed=%d graph_ms=%.5f effective_GB_s=%.2f\n",
                    m, packed, ms, (3.0*layers*bytes)/(ms*1.e6));
        check(cudaGraphExecDestroy(exec));
        check(cudaGraphDestroy(graph));
    }
    std::puts("PASS all five FFN outputs bit-identical K=1..7");
    check(cudaEventDestroy(start));
    check(cudaEventDestroy(end));
    check(cudaStreamDestroy(s));
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
