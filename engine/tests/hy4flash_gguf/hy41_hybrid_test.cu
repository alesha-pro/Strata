// SPDX-License-Identifier: MIT
// Exercise the W02 route tap with permuted physical slots and W06 masked
// reductions. The reference runs GPU and CPU separately in logical order.
#include "own/hy41_hybrid.hpp"
#include "own/act_format.hpp"
#include "strata/hy4flash_gguf/cpu/own_rows.hpp"
#include "strata/quant/dequant.hpp"
#include "strata/hy4flash_gguf/cpu_experts.hpp"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <vector>

using namespace strata::hy4_flash;
using namespace strata::hy4_flash::sm86;

static void check(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}

template<class T> struct Buffer {
    T* p = nullptr;
    explicit Buffer(size_t n) { check(cudaMalloc(&p, n * sizeof(T))); }
    ~Buffer() { cudaFree(p); }
    void upload(const std::vector<T>& v) {
        check(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    }
};
struct Observer final : SmartExpertCache {
    int called = 0;
    void routed(const RouteTap& tap) override {
        if (tap.block != 3 || tap.position != 42) throw std::runtime_error("wrong tap");
        ++called;
    }
};

// Independent dequantized reference for CPU codebooks, scale bits and
// affine corrections. Feed the quantized activation to isolate weight math.
static void check_rows(int type, const uint8_t* plane) {
    namespace rows = cpu::own_rows;
    const auto stride = rows::row_bytes(type, D);
    float x[D], w[D];
    own::ActBlock act[D / 32];
    const void* input[] = {act};
    for (int i = 0; i < D; ++i) x[i] = std::sin(0.71f*i);
    rows::best().quant(x, D, act);
    constexpr int n = 128;
    float a[n], b[n];
    float* scalar[] = {a};
    float* fast[] = {b};
    rows::scalar_kernels().for_type(type)(plane, stride, D, input, 1, 0, n, scalar);
    rows::best().for_type(type)(plane, stride, D, input, 1, 0, n, fast);
    for (int i = 0; i < n; ++i) {
        if (!strata::quant::dequant_row(strata::quant::Type(type), plane + i*stride, w, D))
            throw std::runtime_error("dequant_row");
        double ref = 0, norm = 0;
        for (int j = 0; j < D; ++j) {
            auto& q = act[j / 32];
            double v = double(w[j]) * q.d * q.q[j % 32];
            ref += v;
            norm += std::abs(v);
        }
        if (a[i] != b[i] || !(std::abs(ref - a[i]) <= 2.e-6 * norm + 1.e-9))
            throw std::runtime_error("AVX2, scalar or dequant reference mismatch at row " + std::to_string(i));
    }
}

int main(int argc, char** argv) try {
    setenv("STRATA_HY41_HYBRID", "1", 1);
    if (argc != 4) throw std::runtime_error("usage: hy41_hybrid_test gu_type down_type sample.bin");
    const int gu = std::atoi(argv[1]), dn = std::atoi(argv[2]);
    std::ifstream in(argv[3], std::ios::binary);
    std::string error;
    cpu::NativeFmt fmt;
    if (!CpuExperts::make_format(gu, dn, D, D, 10, fmt, error)) throw std::runtime_error(error);
    const size_t a = bytes(gu), b = bytes(dn);
    Buffer<uint8_t> wg(K*a), wu(K*a), wd(K*b);
    ExpertGroup gpu{wg.p,a,wu.p,a,wd.p,b};
    std::vector<uint8_t> host[3];
    const uint8_t* planes[3];
    for (int r = 0; r < 3; ++r) {
        const size_t stride = r == 2 ? b : a;
        std::vector<uint8_t> sample(stride), reversed(K*stride);
        if (!in.read(reinterpret_cast<char*>(sample.data()), stride)) throw std::runtime_error("short sample");
        host[r].resize(K*stride);
        for (int e = 0; e < K; ++e) {
            auto* dst = host[r].data() + e*stride;
            size_t shift = (r+1)*e*(stride/D);
            std::memcpy(dst, sample.data()+shift, stride-shift);
            std::memcpy(dst+stride-shift, sample.data(), shift);
            std::memcpy(reversed.data()+(K-1-e)*stride, dst, stride);
        }
        (r == 0 ? wg : r == 1 ? wu : wd).upload(reversed);
        planes[r] = host[r].data();
        check_rows(r == 2 ? dn : gu, planes[r]);
    }
    std::vector<int> ids(kWindowEntries), slots(E);
    std::vector<float> weights(kWindowEntries), x(kWindowTokens*D), y(x.size()), ref(x.size());
    for (int i = 0; i < kWindowEntries; ++i) {
        ids[i] = (i * 7 + i/K) % K;
        weights[i] = (1 + i%K) / 136.f;
    }
    for (size_t i = 0; i < x.size(); ++i) x[i] = std::sin(float(i)*.71f);
    Buffer<int> index(ids.size()), map(E);
    Buffer<float> rw(weights.size()), input(x.size()), parts(ids.size()*D), out(x.size());
    Buffer<uint8_t> workspace(scratch(kWindowTokens));
    index.upload(ids);
    input.upload(x);
    rw.upload(weights);
    cudaStream_t s;
    check(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    Observer observer;
    Hybrid split(8,4);
    CpuExperts oracle(4);
    std::vector<uint16_t> sums(x.size());
    for (int m = 1; m <= kWindowTokens; ++m) for (int hits : {0, 7, 16}) {
        const auto before = split.picks();
        for (int e = 0; e < E; ++e) slots[e] = (e%K) < hits ? K-1-(e%K) : -1;
        split.bind(gpu, slots.data(), K, planes, gu, dn, 10, &observer);
        split.routed({3, 42, m, 3072, E, K, nullptr, index.p, rw.p, s});
        split.execute(input.p, parts.p, out.p, workspace.p);
        check(cudaMemcpyAsync(y.data(), out.p, m*D*4, cudaMemcpyDeviceToHost, s));
        check(cudaStreamSynchronize(s));

        uint32_t masks[kWindowTokens] = {};
        for (int i = 0; i < m*K; ++i)
            if (ids[i] >= hits) masks[i/K] |= 1u << (i%K);
        if (!oracle.compute_masked(fmt, planes, ids.data(), weights.data(), masks, m, x.data(), sums.data(), error))
            throw std::runtime_error(error);
        map.upload(slots);
        check(cudaMemsetAsync(parts.p, 0, size_t(m)*K*D*4, s));
        run(gpu, gu, dn, input.p, index.p, map.p, parts.p, m, 10, workspace.p, s);
        combine(parts.p, rw.p, out.p, m, s);
        check(cudaMemcpyAsync(ref.data(), out.p, m*D*4, cudaMemcpyDeviceToHost, s));
        check(cudaStreamSynchronize(s));
        for (int i = 0; i < m*D; ++i) {
            half h;
            std::memcpy(&h, &sums[i], 2);
            if (!std::isfinite(y[i]) || y[i] != ref[i] + __half2float(h))
                throw std::runtime_error("hybrid sum differs from serial split");
        }
        split.bind(gpu, slots.data(), K, planes, gu, dn, 10, nullptr);
        cudaGraph_t graph;
        cudaGraphExec_t exec;
        check(cudaStreamBeginCapture(s,cudaStreamCaptureModeThreadLocal));
        split.routed({3, 42, m, 3072, E, K, nullptr, index.p, rw.p, s});
        split.execute(input.p, parts.p, out.p, workspace.p);
        check(cudaStreamEndCapture(s,&graph));
        check(cudaGraphInstantiate(&exec,graph,nullptr,nullptr,0));
        check(cudaGraphDestroy(graph));
        // Poison the output and change the live input between launches.
        // A callback that reuses stale host sums must fail the zero pass.
        for (int pass=0;pass<3;pass++) {
            if (pass==1) check(cudaMemsetAsync(input.p,0,m*D*4,s));
            if (pass==2) input.upload(x);
            check(cudaMemsetAsync(out.p,0xff,m*D*4,s));
            check(cudaGraphLaunch(exec,s));
            check(cudaMemcpyAsync(ref.data(), out.p, m*D*4, cudaMemcpyDeviceToHost, s));
            check(cudaStreamSynchronize(s));
            if (!split.finish(error)) throw std::runtime_error(error);
            for (int i=0;i<m*D;++i)
                if (ref[i]!=(pass==1 ? 0.f : y[i])) throw std::runtime_error("graph differs from eager");
        }
        check(cudaGraphExecDestroy(exec));
        const auto after = split.picks();
        if (after.hits-before.hits != 4u*m*hits || after.misses-before.misses != 4u*m*(K-hits))
            throw std::runtime_error("incorrect live hybrid hit count");
    }
    if (observer.called != 24) throw std::runtime_error("routing callback count");
    check(cudaStreamDestroy(s));
    std::printf("PASS 24 split windows GU=%d DN=%d M=1..8 hits=0,7,16\n", gu, dn);
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
