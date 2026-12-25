#include "mtp_confidence.cuh"

#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>

using namespace strata::hy4_flash;

void check_mtp_confidence() {
    auto check = [](cudaError_t e) {
        if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
    };
    constexpr int n = 120832;
    float* logits = nullptr;
    int* ids = nullptr;
    check(cudaMalloc(&logits, n * sizeof(float)));
    check(cudaMalloc(&ids, 2 * sizeof(int)));
    auto test = [&](int pick, float floor, int expected) {
        check(cudaMemcpy(ids, &pick, sizeof(int), cudaMemcpyHostToDevice));
        mtp_confidence_k<<<1,512>>>(logits, n, ids, floor, ids + 1);
        int both[2]{};
        check(cudaMemcpy(both, ids, sizeof(both), cudaMemcpyDeviceToHost));
        if (both[0] != pick || both[1] != expected) throw std::runtime_error("MTP confidence cut");
    };
    std::vector<float> scores(n, 1000.f);
    scores[n-1] += std::log(float(n-1));  // p(top) approximately 1/2
    check(cudaMemcpy(logits, scores.data(), n * sizeof(float), cudaMemcpyHostToDevice));
    test(n-1, .49f, n-1);
    test(n-1, .51f, kMtpCut);
    test(-1, .01f, -1);
    scores[0] = scores[1] = 2000.f;
    check(cudaMemcpy(logits, scores.data(), n * sizeof(float), cudaMemcpyHostToDevice));
    test(0, .5f, 0);
    test(0, .501f, kMtpCut);
    check(cudaFree(logits));
    check(cudaFree(ids));
    std::puts("PASS MTP confidence, high logits, ties, error propagation and intact chain input");
}
