// Minimal two-layer router stress test for compute-sanitizer. No model or warmup.
#include "strata/hy4flash_gguf/own.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>

namespace {
void check(cudaError_t rc) {
    if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}
}

int main() try {
    constexpr int m = 64, experts = 512, k = 16;
    std::vector<float> logits(m * experts, 0.f), weights(m * k), bias(experts, -INFINITY);
    std::vector<int32_t> ids(m * k);
    for (int t = 0; t < m; ++t) {
        float* row = logits.data() + t * experts;
        if (t % 4 < 2) std::fill_n(row, experts, NAN);
        if (t % 4 == 1 || t % 4 == 2) row[experts - 1] = INFINITY;
    }
    float *x, *b, *w;
    int32_t* i;
    cudaStream_t stream;
    check(cudaStreamCreate(&stream));
    check(cudaMalloc(&x, logits.size() * sizeof(float)));
    check(cudaMalloc(&b, bias.size() * sizeof(float)));
    check(cudaMalloc(&w, weights.size() * sizeof(float)));
    check(cudaMalloc(&i, ids.size() * sizeof(int32_t)));
    check(cudaMemcpy(x, logits.data(), logits.size() * sizeof(float), cudaMemcpyHostToDevice));
    check(cudaMemcpy(b, bias.data(), bias.size() * sizeof(float), cudaMemcpyHostToDevice));
    for (int layer = 0; layer < 2; ++layer) {
        strata::hy4_flash::own::router_sigmoid(x, layer ? b : nullptr, i, w, experts, k, m, 1.f, stream);
        check(cudaStreamSynchronize(stream));
        check(cudaMemcpy(ids.data(), i, ids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(weights.data(), w, weights.size() * sizeof(float), cudaMemcpyDeviceToHost));
        for (int t = 0; t < m; ++t) {
            const bool last = !layer && (t % 4 == 1 || t % 4 == 2);
            for (int r = 0; r < k; ++r) {
                if (ids[t*k+r] != (last ? (r == 0 ? experts - 1 : r - 1) : r))
                    throw std::runtime_error("invalid id or tie order");
                if ((t % 4 == 0 && !std::isnan(weights[t*k+r])) ||
                    (t % 4 == 3 && weights[t*k+r] != 1.f / k))
                    throw std::runtime_error("unexpected probability");
            }
        }
    }
    check(cudaFree(i)); check(cudaFree(w)); check(cudaFree(b)); check(cudaFree(x));
    check(cudaStreamDestroy(stream));
    std::puts("router bounds: M=64 layers=2 experts=512 k=16 PASS");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "router bounds: %s\n", e.what());
    return 1;
}
