// tests/cuda/loop_window_test.cpp - the --loop-adapter products at every verify window width, on a tiny synthetic checkpoint.
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// A row's LoRA, entry and mixer output is bitwise the same at every window width 1 .. kVerifyLongT, and a chunk past
// kVerifyLongT (cuBLAS) matches the rows alone within FP32 rounding.
#include "strata/kernels/loop_adapter.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <random>
#include <string>
#include <vector>

namespace {

namespace sk = strata::kernels;

void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "loop_window_test: %s: %s\n", w, cudaGetErrorString(e));
        std::exit(1);
    }
}

int g_fail = 0;
void expect(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "loop_window_test: FAIL: %s\n", what);
        ++g_fail;
    }
}

struct T {
    std::vector<int64_t> shape;
    std::vector<float> data;
};

void write_safetensors(const std::string& path, const std::map<std::string, T>& ts) {
    std::string hdr = "{";
    uint64_t off = 0;
    for (const auto& [name, t] : ts) {
        if (hdr.size() > 1) hdr += ",";
        hdr += "\"" + name + "\":{\"dtype\":\"F32\",\"shape\":[";
        for (size_t i = 0; i < t.shape.size(); ++i) hdr += (i ? "," : "") + std::to_string(t.shape[i]);
        const uint64_t end = off + t.data.size() * 4;
        hdr += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(end) + "]}";
        off = end;
    }
    hdr += "}";
    std::ofstream f(path, std::ios::binary);
    const uint64_t n = hdr.size();
    f.write(reinterpret_cast<const char*>(&n), 8);
    f.write(hdr.data(), (std::streamsize) n);
    for (const auto& [name, t] : ts) f.write(reinterpret_cast<const char*>(t.data.data()), (std::streamsize) (t.data.size() * 4));
}

}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev == 0) {
        std::fprintf(stderr, "loop_window_test: no CUDA device, skipped\n");
        return 77;
    }

    // Geometry: 4 layers, core [1, 3) (not the struct defaults 16 / 32), n_embd 256 x 4 streams.
    const int64_t n_layers = 4, n_embd = 256, hc = 4, hc_dim = n_embd * hc;
    const int core_len = 2, er = 32, mr = 32, lr = 16, n_slots = 7, out_dim = 512;
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    auto rnd = [&](std::vector<int64_t> shape, float s) {
        T t{shape, {}};
        int64_t n = 1;
        for (int64_t d : shape) n *= d;
        t.data.resize((size_t) n);
        for (float& v : t.data) v = s * u(rng);
        return t;
    };
    std::map<std::string, T> ts;
    ts["workspace_entry.norm_s.weight"] = rnd({hc_dim}, 1.0f);
    ts["workspace_entry.norm_a.weight"] = rnd({hc_dim}, 1.0f);
    ts["workspace_entry.entry_a"] = rnd({er, 2 * hc_dim}, 0.05f);
    ts["workspace_entry.entry_b"] = rnd({hc_dim, er}, 0.05f);
    ts["workspace_entry.g_state_base"] = rnd({hc_dim}, 1.0f);
    ts["workspace_entry.g_mix_base"] = rnd({hc_dim}, 1.0f);
    for (int i = 0; i < core_len; ++i) {
        const std::string p = "core_steps." + std::to_string(i) + ".mixer.";
        ts[p + "norm.weight"] = rnd({hc_dim}, 1.0f);
        ts[p + "mix_a"] = rnd({mr, hc_dim}, 0.05f);
        ts[p + "mix_b"] = rnd({hc_dim, mr}, 0.05f);
        ts[p + "gamma"] = rnd({hc_dim}, 1.0f);
        ts[p + "delta_kappa"] = rnd({hc_dim}, 1.0f);
    }
    const std::string lp = "core_steps.0.layer.mlp.gate";
    ts[lp + ".lora_a"] = rnd({lr, n_embd}, 0.1f);
    ts[lp + ".lora_b"] = rnd({out_dim, lr}, 0.1f);
    ts[lp + ".pass_delta"] = rnd({n_slots, lr}, 0.5f);
    ts[lp + ".rem_delta"] = rnd({n_slots, lr}, 0.5f);
    ts["coda.0.mlp.gate.lora_a"] = rnd({lr, n_embd}, 0.1f);
    ts["coda.0.mlp.gate.lora_b"] = rnd({out_dim, lr}, 0.1f);

    // Writes the checkpoint and its sibling JSON under a per-run stem, loads it at T = 4, removes both files.
    const char* tmp = std::getenv("TMPDIR");
    const std::string stem = std::string(tmp ? tmp : "/tmp") + "/strata_loop_window_test_" +
                             std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
    std::string summary, err;
    auto load = [&](const std::map<std::string, T>& tensors, const char* json) {
        write_safetensors(stem + ".safetensors", tensors);
        std::ofstream(stem + ".json") << json;
        const bool ok = sk::loop_adapter_load(stem + ".safetensors", 4, 0.0f, n_layers, n_embd, hc, summary, err);
        std::remove((stem + ".safetensors").c_str());
        std::remove((stem + ".json").c_str());
        return ok;
    };

    if (!load(ts, "{\"core_start\": 1, \"core_end\": 3}")) {
        std::fprintf(stderr, "loop_window_test: FAIL: load: %s\n", err.c_str());
        return 1;
    }

    // 3. Every row of a window of n rows, bitwise the same as that row alone, for n = 1 .. kVerifyLongT; a chunk past
    // kVerifyLongT (cuBLAS) matches within FP32 rounding.
    const int max_n = sk::kVerifyLongT, big_n = sk::kVerifyLongT + 8;
    cudaStream_t cs;
    ck(cudaStreamCreate(&cs), "stream");
    std::vector<float> h_x((size_t) big_n * hc_dim), h_m((size_t) big_n * hc_dim);
    for (float& v : h_x) v = u(rng);
    for (float& v : h_m) v = u(rng);
    float *x = nullptr, *m = nullptr, *y = nullptr;
    const size_t bytes = (size_t) big_n * hc_dim * 4;
    ck(cudaMalloc(&x, bytes), "x");
    ck(cudaMalloc(&m, bytes), "m");
    ck(cudaMalloc(&y, bytes), "y");
    ck(cudaMemcpy(x, h_x.data(), bytes, cudaMemcpyHostToDevice), "x up");
    ck(cudaMemcpy(m, h_m.data(), bytes, cudaMemcpyHostToDevice), "m up");
    const char* names[3] = {"LoRA", "workspace entry", "cross-pass mixer"};
    const int width[3] = {out_dim, (int) hc_dim, (int) hc_dim};
    for (int prod = 0; prod < 3; ++prod) {
        auto run = [&](int row0, int n, std::vector<float>& out) {
            ck(cudaMemsetAsync(y, 0, bytes, cs), "y zero");
            const float* xr = x + (size_t) row0 * hc_dim;
            const float* mr_ = m + (size_t) row0 * hc_dim;
            if (prod == 0) sk::loop_lora_add(xr, (int) hc_dim, y, out_dim, 1, 1, sk::LoopTarget::kMoeGate, n, cs);
            if (prod == 1) sk::loop_workspace_entry(xr, mr_, y, 0, n, cs);
            if (prod == 2) sk::loop_cross_pass_mixer(xr, mr_, y, 0, 0, n, cs);
            out.resize((size_t) n * width[prod]);
            ck(cudaMemcpyAsync(out.data(), y, out.size() * 4, cudaMemcpyDeviceToHost, cs), "y down");
            ck(cudaStreamSynchronize(cs), "sync");
        };
        std::vector<std::vector<float>> alone((size_t) big_n);
        for (int i = 0; i < big_n; ++i) run(i, 1, alone[(size_t) i]);
        int bad_n = 0;
        std::vector<float> win;
        for (int n = 2; n <= max_n && bad_n == 0; ++n) {
            run(0, n, win);
            for (int i = 0; i < n; ++i) {
                if (std::memcmp(win.data() + (size_t) i * width[prod], alone[(size_t) i].data(), (size_t) width[prod] * 4) != 0) {
                    bad_n = n;
                    break;
                }
            }
        }
        if (bad_n != 0) {
            std::fprintf(stderr, "loop_window_test: FAIL: %s: a %d-row window differs from its rows alone\n", names[prod], bad_n);
            ++g_fail;
        }
        run(0, big_n, win);
        double worst = 0.0;
        for (int i = 0; i < big_n; ++i) {
            for (int k = 0; k < width[prod]; ++k) {
                const float a = alone[(size_t) i][(size_t) k], b = win[(size_t) i * width[prod] + k];
                worst = std::max(worst, (double) std::fabs(a - b) / (1.0 + std::fabs(a)));
            }
        }
        if (worst > 1e-4) {
            std::fprintf(stderr, "loop_window_test: FAIL: %s: a %d-row chunk is off by %.3g from its rows alone\n", names[prod], big_n, worst);
            ++g_fail;
        }
    }
    if (g_fail == 0) std::printf("loop_window_test: OK (%s; windows 1..%d, chunk %d)\n", summary.c_str(), max_n, big_n);
    return g_fail == 0 ? 0 : 1;
}
