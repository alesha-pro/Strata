// SPDX-License-Identifier: MIT
// Link with the isolated tree build's expert_predictor.cu.o and libcudart.
// Uses W01 teacher hiddens. The draft IDs below are synthetic.
#include "expert_predictor.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <vector>

using namespace strata::moe;
extern "C" void update_draft_tree(int, const int*, int, const float*, cudaStream_t);
static void check(cudaError_t result) {
    if (result != cudaSuccess) throw std::runtime_error(cudaGetErrorString(result));
}
template<class T>
static T* upload(const std::vector<T>& data) {
    T* p;
    check(cudaMalloc(&p, data.size()*sizeof(T)));
    check(cudaMemcpy(p, data.data(), data.size()*sizeof(T), cudaMemcpyHostToDevice));
    return p;
}

int main(int argc, char** argv) {
    if (argc != 3) {
        std::fprintf(stderr, "usage: bench_tree_router weights w01.bin\n");
        return 2;
    }
    constexpr int N = 768, D = 3072, K = 16;
    std::vector<float> x(38*N*D);
    std::vector<int> y(41*N*K);
    std::ifstream f(argv[2], std::ios::binary);
    f.read(reinterpret_cast<char*>(x.data()), x.size()*sizeof(float));
    f.read(reinterpret_cast<char*>(y.data()), y.size()*sizeof(int));
    if (!f || f.peek() != EOF) throw std::runtime_error("wrong input file size");
    auto* hidden = upload(x);
    auto* ids = upload(y);
    const bool tree = std::getenv("S07_TREE");
    ExpertPredictor predictor;
    PredictorConfig config;
    config.top_k = 32;
    config.enable_prefetch = false;
    std::string err;
    if (!predictor.load(argv[1], config, err)) throw std::runtime_error(err);
    if (predictor.header().delta_layers != 3) throw std::runtime_error("expected delta 3");
    cudaStream_t s;
    check(cudaStreamCreate(&s));
    auto run = [&](int src, int index, int nt, int history) {
        auto* h = history > 0 ? ids + ((history-1)*N+index)*K : nullptr;
        if (predictor.predict_cross_layer(src, hidden + ((src-1)*N+index)*D, nt, h, s) != src+3)
            throw std::runtime_error("unexpected layer");
    };
    auto read = [&](int src) {
        std::array<int32_t,32> picks{};
        float probabilities[32];
        uint32_t epoch;
        int n;
        if (!predictor.poll_prediction(src+3, 0, epoch, n, picks.data(), probabilities) || n != 32)
            throw std::runtime_error("bad mailbox");
        std::sort(picks.begin(), picks.end());
        if (picks.front() < 0 || picks.back() >= 512 ||
            std::adjacent_find(picks.begin(), picks.end()) != picks.end())
            throw std::runtime_error("bad shortlist");
        return picks;
    };
    if (!tree) {
        for (int mode = 0; mode < 3; ++mode) {
            int hits = 0;
            for (int i = 0; i < N; ++i) {
                for (int l = 1; l <= 38; ++l) run(l, i, 1, mode == 0 ? 0 : mode == 1 ? l-1 : l);
                check(cudaStreamSynchronize(s));
                for (int l = 1; l <= 38; ++l) {
                    auto picks = read(l);
                    for (int j = 0; j < K; ++j)
                        hits += std::binary_search(picks.begin(), picks.end(), y[((l+2)*N+i)*K+j]);
                }
            }
            std::printf("W01 context=%d hits=%d total=%d recall=%.6f\n", mode, hits, 38*K*N,
                        double(hits)/(38*K*N));
            std::fflush(stdout);
        }
    }
    auto* draft = upload(std::vector<int>{3,41,66,45,11,221,51});
    std::vector<float> scores(120832);
    scores[3] = 2;
    scores[12501] = 1;
    auto* logits = upload(scores);
    cudaEvent_t start, stop;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&stop));
    for (int nt : {1,4,8}) {
        cudaGraph_t graph;
        cudaGraphExec_t instance;
        check(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
        if (tree) update_draft_tree(521, draft, 7, logits, s);
        for (int l = 1; l <= 38; ++l) run(l, 0, nt, 0);
        check(cudaStreamEndCapture(s, &graph));
        check(cudaGraphInstantiate(&instance, graph, 0));
        for (int i = 0; i < 10; ++i) check(cudaGraphLaunch(instance, s));
        check(cudaEventRecord(start, s));
        for (int i = 0; i < 100; ++i) check(cudaGraphLaunch(instance, s));
        check(cudaEventRecord(stop, s));
        check(cudaEventSynchronize(stop));
        float ms;
        check(cudaEventElapsedTime(&ms, start, stop));
        for (int l = 1; l <= 38; ++l) read(l);
        std::printf("graph tree=%d T=%d us_per_layer=%.3f\n", int(tree), nt, ms*1000/(38*100));
        check(cudaGraphExecDestroy(instance));
        check(cudaGraphDestroy(graph));
    }
    check(cudaEventDestroy(start));
    check(cudaEventDestroy(stop));
    check(cudaStreamDestroy(s));
    for (void* p : std::vector<void*>{hidden, ids, draft, logits}) check(cudaFree(p));
}
