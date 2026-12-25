// SPDX-License-Identifier: MIT
// Test the private production staging callbacks without exporting a test ABI.
#include "forward.cu"

namespace strata::hy4_flash {
static void ring_check(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}

static void test_ring(const char* path, int m) {
    constexpr int d = sm86::D, k = sm86::K, experts = sm86::E;
    Gguf model(path);
    ExpertSlices supply;
    supply.pool = std::make_unique<Pool>(8);
    supply.n_expert = experts;
    supply.n_pools = 2;
    supply.pool_of = {0, 1};
    const int types[2][3] = {{16,16,18}, {12,12,14}};
    for (int l = 0; l < 2; ++l)
        for (int r = 0; r < 3; ++r)
            supply.pools[l].stride_r[r] = sm86::bytes(types[l][r]);

    cudaStream_t s;
    ring_check(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    std::vector<int> ids(m*k);
    std::vector<float> x(m*d);
    for (int i = 0; i < m*k; ++i) ids[i] = (i*7 + i/k)%k;
    for (int i = 0; i < m*d; ++i) x[i] = std::sin(0.71f*i);
    const size_t n = size_t(m)*k*d;
    Buf dx(x.size()*4), di(ids.size()*4), ref(n*4), parts(n*4), work(sm86::scratch(m));
    ring_check(cudaMemcpy(dx.p, x.data(), x.size()*4, cudaMemcpyHostToDevice));
    ring_check(cudaMemcpy(di.p, ids.data(), ids.size()*4, cudaMemcpyHostToDevice));
    std::vector<float> a(n), b(n);
    for (int layer : {0, 1, 0}) {
        std::string err;
        if (!supply.open_block(model, "blk." + std::to_string(layer) + ".", layer, d, d, s))
            throw std::runtime_error("open block");
        // Three slots per bank, six batches including a single-entry tail.
        if (!supply.prefill_ring_open(6, experts, err)) throw std::runtime_error(err);
        if (!supply.pring_ahead.dev || supply.pring.slots != 3 || supply.pring_ahead.slots != 3)
            throw std::runtime_error("double buffer inactive");
        const int gu = types[layer][0], dn = types[layer][2];
        auto run = [&](ExpertGroup g, const int* map, Buf& out) {
            sm86::run(g, gu, dn, dx.as<float>(), di.as<int>(), map, out.as<float>(), m, 10, work.p, s);
        };

        Buf planes[3];
        for (int r = 0; r < 3; ++r) {
            auto size = k * supply.stride[r];
            if (size != k * sm86::bytes(types[layer][r])) throw std::runtime_error("fixture type");
            planes[r] = Buf(size);
            ring_check(cudaMemcpy(planes[r].p, model.at(supply.base[r], size), size, cudaMemcpyHostToDevice));
        }
        ExpertGroup all{planes[0].p, supply.stride[0], planes[1].p, supply.stride[1],
                        planes[2].p, supply.stride[2]};
        run(all, nullptr, ref);

        int plan[k];
        for (int i = 0; i < k; ++i) plan[i] = (i * 5 + 1)%k;
        // Poison the destination to catch a missed batch or stale map entry.
        ring_check(cudaMemsetAsync(parts.p, 0xff, n*4, s));
        stage_plan_cb(layer, plan, k, s, &supply);
        for (int i = 0; i < k; i += 3) {
            ExpertGroup group{};
            const int* map = nullptr;
            if (!stage_experts_cb(layer, plan+i, std::min(3, k-i), &group, &map, s, &supply))
                throw std::runtime_error("stage");
            run(group, map, parts);
            stage_release_cb(s, &supply);
        }
        ring_check(cudaStreamSynchronize(s));
        ring_check(cudaMemcpy(a.data(), ref.p, n*4, cudaMemcpyDeviceToHost));
        ring_check(cudaMemcpy(b.data(), parts.p, n*4, cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < n; ++i)
            if (!std::isfinite(a[i]) || a[i] != b[i]) throw std::runtime_error("ring vs resident");
        std::printf("PASS ring M=%d gu=%d dn=%d checked=%zu\n", m, gu, dn, n);
    }
    supply.prefill_ring_close();
    ring_check(cudaStreamDestroy(s));
}
} // namespace strata::hy4_flash

int main(int argc, char** argv) try {
    if (argc != 3) throw std::runtime_error("usage: hy41_ring_test fixture.gguf 256|4096");
    const int m = std::atoi(argv[2]);
    if (m != 256 && m != 4096) throw std::runtime_error("expected M=256 or 4096");
    setenv("STRATA_HY41_HYBRID", "1", 1);
    strata::hy4_flash::test_ring(argv[1], m);
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
