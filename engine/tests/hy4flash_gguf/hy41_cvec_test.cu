// Link against libstrata_hy4_flash_own.a. Check all three block exits and replay with new inputs.
#include "strata/hy4flash_gguf/ihc.hpp"
#include "strata/hy4flash_gguf/own.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>
using namespace strata::hy4_flash;

static void check(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}

int main() {
    constexpr int T = 8, D = 3072, N = 4 * D, M = N * T;
    cudaStream_t s;
    check(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    float* arena = nullptr;
    check(cudaMallocManaged(&arena, 12 * M * sizeof(float)));
    std::fill_n(arena, 12 * M, 0.f);
    float *state = arena, *x = arena + M, *y = x + M, *u = y + M, *post = u + M;
    float *norm = post + M, *q8 = norm + M, *mix = q8 + 2*M, *reduced = mix + M, *fn = reduced + M;
    for (int i = 0; i < D; ++i) {
        u[i] = 1.f / std::sqrt(float(D));
        u[D+i] = (i & 1 ? 1.f : -1.f) * u[i];
        u[2*D+i] = (i & 2 ? 1.f : -1.f) * u[i];
    }
    for (int path = 0; path < 3; ++path) {
        Cvec cv{u, 3, .85f};
        auto launch = [&] {
            if (!path) own::hc_post_project(y, x, post, T, state, s, cv);
            if (path == 1) own::hc_post_flat_rms_quantize_act(y, x, post, D, 4, T, 1e-6f, state, norm, q8, s, cv);
            if (path == 2 && !own::hc_transition(y, x, post, fn, fn, fn, fn, T, 1e-6f, 1e-6f, 1.f,
                                               state, norm, mix, reduced, q8, s, nullptr, nullptr, cv))
                throw std::runtime_error("transition unavailable");
        };
        launch();
        check(cudaStreamSynchronize(s));
        cudaGraph_t graph;
        cudaGraphExec_t exec;
        check(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
        launch();
        check(cudaStreamEndCapture(s, &graph));
        size_t nodes = 0;
        check(cudaGraphGetNodes(graph, nullptr, &nodes));
        if (nodes != 1) return 2;
        check(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        for (int pass = 0; pass < 2; ++pass) {
            for (int i = 0; i < M; ++i) x[i] = std::sin(i * .01f) + .25f * pass;
            for (int i = 0; i < D*T; ++i) y[i] = std::cos(i * .003f) + .5f;
            for (int h = 0; h < 4*T; ++h) post[h] = h * .03f;
            std::vector<double> ref(M);
            for (int h = 0; h < 4*T; ++h) {
                double dot[3] = {};
                for (int i = 0; i < D; ++i) {
                    double v = x[h*D+i] + post[h] * y[(h/4)*D+i];
                    ref[h*D+i] = v;
                    for (int r = 0; r < 3; ++r) dot[r] += v * u[r*D+i];
                }
                for (int i = 0; i < D; ++i)
                    for (int r = 0; r < 3; ++r) ref[h*D+i] -= cv.scale * dot[r] * u[r*D+i];
            }
            check(cudaGraphLaunch(exec, s));
            check(cudaStreamSynchronize(s));
            double error = 0;
            for (int i = 0; i < M; ++i) {
                if (!std::isfinite(state[i])) return 3;
                error = std::max(error, std::abs(state[i] - ref[i]));
            }
            std::printf("path=%d pass=%d nodes=%zu max_error=%.9g\n", path, pass, nodes, error);
            if (error > 2e-6) return 4;
        }
        check(cudaGraphExecDestroy(exec));
        check(cudaGraphDestroy(graph));
    }
    check(cudaFree(arena));
    check(cudaStreamDestroy(s));
}
