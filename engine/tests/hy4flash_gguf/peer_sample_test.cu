// SPDX-License-Identifier: MIT
// One real GGUF expert per format, with cyclically shifted rows to populate
// distinct slots. Compare the same layer and routes with and without EP.
#include "peer_team.hpp"
#include "profile.hpp"
#include "peer_reduce.cuh"
#include "own/hy41_moe.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <vector>

using namespace strata::hy4_flash;
using namespace strata::hy4_flash::sm86;
using peer::check;

template<class T> T* allocate(size_t n, const T* from = nullptr) {
    T* p;
    check(cudaMalloc(&p, n*sizeof(T)), "sample VRAM");
    if (from) check(cudaMemcpy(p, from, n*sizeof(T), cudaMemcpyHostToDevice), "sample upload");
    return p;
}

int main(int argc, char** argv) try {
    if (argc != 4 && argc != 5)
        throw std::runtime_error("usage: peer_sample_test GU_TYPE DOWN_TYPE sample.bin [profile.json]");
    int ranks = 0;
    check(cudaGetDeviceCount(&ranks), "visible devices");
    if (ranks != 2 && ranks != 4) return 77;
    const int gu = std::atoi(argv[1]), dn = std::atoi(argv[2]);
    if (!bytes(gu) || !bytes(dn)) throw std::runtime_error("invalid quant types");
    std::ifstream f(argv[3], std::ios::binary);
    peer::Layer layer{1, 7.f, {gu,gu,dn}, {bytes(gu),bytes(gu),bytes(dn)}, {}};
    std::vector<uint8_t> bank[3];
    uint8_t* dev[3];
    for (int k = 0; k < 3; ++k) {
        auto stride = layer.stride[k];
        bank[k].resize(stride*E);
        auto* p = bank[k].data();
        if (!f.read(reinterpret_cast<char*>(p), stride)) throw std::runtime_error("short expert sample");
        for (int e = 1; e < E; ++e) {
            size_t cut = ((e * (k+1))%D) * (stride/D);
            std::memcpy(p+e*stride, p+cut, stride-cut);
            std::memcpy(p+(e+1)*stride-cut, p, cut);
        }
        layer.data[k] = p;
        dev[k] = allocate(bank[k].size(), p);
    }
    if (f.peek() != EOF) throw std::runtime_error("wrong sample length");
    const char* order = std::getenv("STRATA_HY4_FLASH_EP_ORDERED");
    const bool ordered = order && std::atoi(order);
    const bool mapped = order && std::atoi(order) == 2;
    const bool forecast = !ordered && std::getenv("STRATA_HY4_EXPERTNET_PATH") != nullptr;
    std::vector<peer::Layer> layers{layer};
    if (forecast) {
        layers.push_back(layer);
        layers.back().block = 2;
    }
    const auto* super = std::getenv("STRATA_HY4_FLASH_PREFILL_SUPERCHUNK");
    const int max_m = super && std::atoi(super) == 8192 ? 8192 : ordered ? 4096 : 2048;
    auto team = peer::Team::create(ranks, layers, 0, {}, max_m);
    ExpertGroup group{dev[0], bytes(gu), dev[1], bytes(gu), dev[2], bytes(dn)};
    cudaStream_t stream;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "sample stream");
    std::vector<int> ids(max_m*K);
    std::vector<float> x(max_m*D), w(max_m*K), ref(x.size()), out(x.size());
    std::mt19937 rng(741);
    std::normal_distribution<float> normal(0,1);
    for (float& v : x) v = normal(rng);
    for (int t = 0; t < max_m; ++t) {
        float sum = 0;
        for (int j = 0; j < K; ++j) {
            auto first = ids.begin()+t*K;
            int id;
            do { id = rng()%E; } while (std::find(first, first+j, id) != first+j);
            ids[t*K+j] = id;
            sum += (w[t*K+j] = 0.1f + (rng()%1000)*0.001f);
        }
        for (int j = 0; j < K; ++j) w[t*K+j] *= 3.998f/sum;
    }
    if (forecast && std::find(ids.begin(), ids.begin()+K, E-1) == ids.begin()+K) ids[0] = E-1;
    auto* di = allocate(ids.size(), ids.data());
    auto* dx = allocate(x.size(), x.data());
    auto* dw = allocate(w.size(), w.data());
    auto* dy = allocate<float>(x.size());
    auto* parts = allocate<float>(x.size()*K);
    auto* ws = allocate<uint8_t>(scratch(max_m));
    profile::Session measurements(argc == 5 ? argv[4] : nullptr);
    for (int m : {1,8,max_m}) {
        profile::Pass pass(m);
        if (forecast && m <= 8) {
            // Synthetic predictor targets block 2. Drain the copy stream to
            // test a guaranteed hit, independently of PCIe scheduling.
            team->moe(1, dx, di, dw, dy, m, stream, dx);
            check(cudaStreamSynchronize(stream), "forecast source");
            team->finish();
        }
        const auto before = team->finish();
        auto run = [&](bool parallel) {
            if (parallel) team->moe(forecast ? 2 : 1,dx,di,dw,dy,m,stream);
            else {
                sm86::run(group,gu,dn,dx,di,nullptr,parts,m,7.f,ws,stream);
                sm86::combine(parts,dw,dy,m,stream);
            }
        };
        auto time = [&](bool parallel, std::vector<float>& y) {
            run(parallel);
            check(cudaStreamSynchronize(stream), "warmup");
            const int repeats = ordered ? 1 : m == max_m ? 3 : 24;
            const auto begin = std::chrono::steady_clock::now();
            for (int i = 0; i < repeats; ++i) run(parallel);
            check(cudaStreamSynchronize(stream), "sample join");
            double us = std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-begin).count()/repeats;
            check(cudaMemcpy(y.data(),dy,m*D*4,cudaMemcpyDeviceToHost), "sample result");
            return us;
        };
        const auto single = time(false, ref);
        const auto multi = time(true, out);
        const auto stats = team->finish();
        double sse = 0, norm = 0, worst = 0;
        for (int i = 0; i < m*D; ++i) {
            const double err = double(out[i])-ref[i];
            if (!std::isfinite(err)) throw std::runtime_error("nonfinite output");
            sse += err*err;
            norm += double(ref[i])*ref[i];
            worst = std::max(worst,std::abs(err));
        }
        const double rel = std::sqrt(sse/norm);
        const int resident = stats.slots / int(layers.size());
        printf("gu=%d dn=%d M=%d ranks=%d resident=%d single_us=%.3f ep_us=%.3f max_abs=%g rel_l2=%g cpu_jobs=%ld forecast_picks=%zu forecast_bytes=%zu\n",
               gu,dn,m,ranks,resident,single,multi,worst,rel,stats.cpu_picks,
               stats.forecast_picks-before.forecast_picks,stats.forecast_bytes);
        if (forecast && m <= 8 && stats.forecast_picks == before.forecast_picks)
            throw std::runtime_error("expected the fixture's cold expert 511 to land");
        if (ordered && (stats.cpu_picks || stats.forecast_picks ||
                        std::memcmp(out.data(), ref.data(), m*D*sizeof(float))))
            throw std::runtime_error("ordered EP must match every bit of the monolithic result");
        if (mapped && resident < E && ((m <= 8) != (stats.staged_bytes == before.staged_bytes)))
            throw std::runtime_error("mapped reads must replace staging only on short windows");
        if (!(rel < (resident == E ? 0.002 : 0.04))) throw std::runtime_error("excessive EP error");
    }
    team.reset();
    for (void* p : std::vector<void*>{di,dx,dw,dy,parts,ws,dev[0],dev[1],dev[2]}) check(cudaFree(p), "free");
    check(cudaStreamDestroy(stream), "destroy");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "peer_sample_test: %s\n", e.what());
    return 1;
}
