// tests/cuda/loop_slot_test.cpp - the --loop-adapter per-pass slot fold on a tiny synthetic checkpoint.
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// "t_max": null (or no t_max) leaves the pass / rem slots unclamped: at T = 4, pass 1 folds rem_delta row 2. A numeric
// t_max still clamps. Pass / rem slot tables of different shapes are refused.
#include "strata/kernels/loop_adapter.hpp"

#include <cuda_runtime.h>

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
        std::fprintf(stderr, "loop_slot_test: %s: %s\n", w, cudaGetErrorString(e));
        std::exit(1);
    }
}

int g_fail = 0;
void expect(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "loop_slot_test: FAIL: %s\n", what);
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
        std::fprintf(stderr, "loop_slot_test: no CUDA device, skipped\n");
        return 77;
    }

    // Geometry: 4 layers, core [1, 3) (not the struct defaults 16 / 32), n_embd 256 x 4 streams.
    const int64_t n_layers = 4, n_embd = 256, hc = 4, hc_dim = n_embd * hc;
    const int core_len = 2, er = 32, mr = 32, lr = 16, n_slots = 7, out_dim = 512;
    const float alpha = 8.0f;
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
    const std::string stem = std::string(tmp ? tmp : "/tmp") + "/strata_loop_slot_test_" +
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
    const sk::LoopAdapter& la = sk::loop_adapter();

    // Pass 1 of 4 has p_idx 0, rem_idx 2: does its folded B carry b * (1 + pass_delta[0] + rem_delta[rem]) * alpha / r?
    auto folds_rem = [&](int rem) {
        const sk::LoopLoraPair* lora = la.lora(1, 1, sk::LoopTarget::kMoeGate);
        if (lora == nullptr) return false;
        std::vector<float> b_eff((size_t) out_dim * lr);
        ck(cudaMemcpy(b_eff.data(), lora->b_eff, b_eff.size() * 4, cudaMemcpyDeviceToHost), "read b_eff");
        const T& tb = ts[lp + ".lora_b"];
        const T& pd = ts[lp + ".pass_delta"];
        const T& rd = ts[lp + ".rem_delta"];
        for (int o = 0; o < out_dim; ++o) {
            for (int r = 0; r < lr; ++r) {
                const float gate = 1.0f + pd.data[(size_t) r] + rd.data[(size_t) rem * lr + r];
                const float want = tb.data[(size_t) o * lr + r] * (gate * (alpha / (float) lr));
                if (std::fabs(b_eff[(size_t) o * lr + r] - want) > 1e-5f * (1.0f + std::fabs(want))) return false;
            }
        }
        return true;
    };

    // "t_max": null (the published checkpoint's value): pass 1 of 4 folds rem_delta row 2, unclamped.
    if (!load(ts, "{\"core_start\": 1, \"core_end\": 3, \"lora_alpha\": 8.0, \"t_max\": null}")) {
        std::fprintf(stderr, "loop_slot_test: FAIL: load: %s\n", err.c_str());
        return 1;
    }
    expect(folds_rem(2), "pass 1 of 4 folds rem_delta row 2 (t_max null: no slot clamp)");

    // A numeric t_max still clamps: t_max 3 (max slot 1) folds row 1.
    if (!load(ts, "{\"core_start\": 1, \"core_end\": 3, \"lora_alpha\": 8.0, \"t_max\": 3}")) {
        std::fprintf(stderr, "loop_slot_test: FAIL: load: %s\n", err.c_str());
        return 1;
    }
    expect(folds_rem(1), "t_max 3 clamps pass 1 of 4 to rem_delta row 1");

    // A rem table with fewer rows than its pass table is refused, not read past its end.
    {
        std::map<std::string, T> bad = ts;
        bad[lp + ".rem_delta"] = rnd({2, lr}, 0.5f);
        expect(!load(bad, "{\"core_start\": 1, \"core_end\": 3, \"t_max\": null}"),
               "pass_delta [7, r] with rem_delta [2, r] is refused");
    }
    if (g_fail == 0) std::printf("loop_slot_test: OK (%s)\n", summary.c_str());
    return g_fail == 0 ? 0 : 1;
}
