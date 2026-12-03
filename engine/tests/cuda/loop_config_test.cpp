// tests/cuda/loop_config_test.cpp - the --loop-adapter sidecar JSON on a tiny synthetic checkpoint.
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// The published ckpt_final.json nests its fields under "loop_config": they are read. A core range or coda length
// shorter than what the checkpoint stores is refused instead of silently dropping trained weights.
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
        std::fprintf(stderr, "loop_config_test: %s: %s\n", w, cudaGetErrorString(e));
        std::exit(1);
    }
}

int g_fail = 0;
void expect(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "loop_config_test: FAIL: %s\n", what);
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
        std::fprintf(stderr, "loop_config_test: no CUDA device, skipped\n");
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
    const std::string stem = std::string(tmp ? tmp : "/tmp") + "/strata_loop_config_test_" +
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

    // A flat file whose core range or coda length is shorter than the checkpoint's is refused (it would drop weights).
    expect(!load(ts, "{\"core_start\": 1, \"core_end\": 2}"), "core [1, 2) with 2 core steps is refused");
    expect(!load(ts, "{\"core_start\": 1, \"core_end\": 3, \"coda_lora_layers\": 0}"),
           "coda_lora_layers 0 with a stored coda.0 LoRA is refused");

    // The fields under "loop_config" are read.
    if (!load(ts, "{\"loop_config\": {\"core_start\": 1, \"core_end\": 3, \"coda_lora_layers\": 1, \"lora_alpha\": 8.0, "
                  "\"t_max\": null, \"mode\": \"gated_workspace\"}}")) {
        std::fprintf(stderr, "loop_config_test: FAIL: load: %s\n", err.c_str());
        return 1;
    }
    expect(la.core_start == 1 && la.core_end == 3, "core range read from loop_config");
    expect(la.lora_alpha == alpha, "lora_alpha read from loop_config");
    if (g_fail == 0) std::printf("loop_config_test: OK (%s)\n", summary.c_str());
    return g_fail == 0 ? 0 : 1;
}
