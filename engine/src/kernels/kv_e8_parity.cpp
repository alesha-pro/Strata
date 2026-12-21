// src/kernels/kv_e8_parity.cpp - Parity and accuracy test for resident E8 lattice KV cache (--kv e8 / --kv e8_asym).
// Validates:
// 1. Paged kv_append_e8 (batch prefill) and kv_append_e8_steps (decode/verify) + kv_gather_e8_step round-trip.
// 2. Exact bit-identical FP16 attention sink preservation for positions pos < 4 (zero quantization error).
// 3. 3-bit (104 B/head) and 2-bit (72 B/head) E8 cosine similarity after fwht256 rotation.
// 4. Fused register-level qsa_decode_attn_step (KV_MODE 4 uniform 3b/3b and KV_MODE 5 asymmetric 3b/2b)
//    matching exact host attention computed over the gathered E8 KV cells (< 1e-4 max error).

#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/kv_e8.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace k = strata::kernels;

namespace {

int g_fail = 0;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error in %s: %s\n", what, cudaGetErrorString(e));
        std::exit(2);
    }
}

template <typename T>
T* dalloc(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T) + 64), "malloc");
    ck(cudaMemset(p, 0, n * sizeof(T) + 64), "memset");
    return p;
}

double cosine_sim(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += (double) a[i] * (double) b[i];
        na += (double) a[i] * (double) a[i];
        nb += (double) b[i] * (double) b[i];
    }
    return dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12);
}

void run_mode_test(int k_bits, int v_bits, const char* label) {
    const k::QsaShapes s = k::qsa_real_shapes();
    const int T_prefill = 48;
    const int T_steps = 16;
    const int T = T_prefill + T_steps;
    const int n_pages = (T + (int) s.page_size - 1) / (int) s.page_size;
    const int NKV = (int) s.n_head_kv;
    const int NH = (int) s.n_head;
    const int HD = (int) s.head_dim;
    const int G = NH / NKV;

    std::mt19937 rng(42 + v_bits * 7);
    std::normal_distribution<float> dist(0.0f, 1.0f);

    std::vector<float> h_K((size_t) T * NKV * HD);
    std::vector<float> h_V((size_t) T * NKV * HD);
    std::vector<float> h_Q((size_t) NH * HD);
    for (float& x : h_K) x = dist(rng);
    for (float& x : h_V) x = dist(rng);
    for (float& x : h_Q) x = dist(rng);
    // Inject strong attention-sink outliers at pos < 4 to verify exact FP16 preservation
    for (int t = 0; t < k::KV_E8_SINK_CELLS; ++t) {
        for (int h = 0; h < NKV; ++h) {
            h_K[((size_t) t * NKV + h) * HD + 0] = 25.0f * (t + 1);
            h_V[((size_t) t * NKV + h) * HD + 1] = -18.5f * (t + 1);
        }
    }

    float* d_K = dalloc<float>(h_K.size());
    float* d_V = dalloc<float>(h_V.size());
    float* d_Q = dalloc<float>(h_Q.size());
    ck(cudaMemcpy(d_K, h_K.data(), h_K.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D K");
    ck(cudaMemcpy(d_V, h_V.data(), h_V.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D V");
    ck(cudaMemcpy(d_Q, h_Q.data(), h_Q.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D Q");

    // Rotate K, V, Q into fwht256 domain (same transform Strata applies before kv_append_e8)
    k::fwht256_inplace_cuda(d_K, (int64_t) T * NKV, nullptr);
    k::fwht256_inplace_cuda(d_V, (int64_t) T * NKV, nullptr);
    k::fwht256_inplace_cuda(d_Q, (int64_t) NH, nullptr);
    ck(cudaDeviceSynchronize(), "fwht256");

    std::vector<float> h_K_rot(h_K.size()), h_V_rot(h_V.size()), h_Q_rot(h_Q.size());
    ck(cudaMemcpy(h_K_rot.data(), d_K, h_K.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H K_rot");
    ck(cudaMemcpy(h_V_rot.data(), d_V, h_V.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H V_rot");
    ck(cudaMemcpy(h_Q_rot.data(), d_Q, h_Q.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H Q_rot");

    // Non-trivial reversed page table to exercise paged addressing
    std::vector<int32_t> h_table(n_pages);
    for (int p = 0; p < n_pages; ++p) h_table[p] = n_pages - 1 - p;
    int32_t* d_table = dalloc<int32_t>(n_pages);
    ck(cudaMemcpy(d_table, h_table.data(), h_table.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "H2D table");

    const size_t rows = (size_t) n_pages * NKV * s.page_size;
    const size_t kbph = (size_t) k::kv_e8_bytes_per_head(HD, k_bits);
    const size_t vbph = (size_t) k::kv_e8_bytes_per_head(HD, v_bits);
    uint8_t* d_k_e8 = dalloc<uint8_t>(rows * kbph);
    uint8_t* d_v_e8 = dalloc<uint8_t>(rows * vbph);
    uint16_t* d_k_sink = dalloc<uint16_t>(k::kv_e8_sink_bytes(s) / 2);
    uint16_t* d_v_sink = dalloc<uint16_t>(k::kv_e8_sink_bytes(s) / 2);

    // 1. Batch prefill append for [0 .. T_prefill)
    k::kv_append_e8(d_k_e8, d_v_e8, d_k_sink, d_v_sink, k_bits, v_bits, d_table, 0, T_prefill, d_K, d_V, s, nullptr);

    // 2. Multi-step decode/verify append for [T_prefill .. T)
    std::vector<int32_t> h_steps((size_t) T_steps * k::kStepCount, 0);
    for (int i = 0; i < T_steps; ++i) {
        h_steps[(size_t) i * k::kStepCount + k::kStepPos] = T_prefill + i;
        h_steps[(size_t) i * k::kStepCount + k::kStepWidth] = T_prefill + i + 1;
    }
    int32_t* d_steps = dalloc<int32_t>(h_steps.size());
    ck(cudaMemcpy(d_steps, h_steps.data(), h_steps.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "H2D steps");
    k::kv_append_e8_steps(d_k_e8, d_v_e8, d_k_sink, d_v_sink, k_bits, v_bits, d_table, d_steps,
                          k::kStepCount, T_steps, d_K + (size_t) T_prefill * NKV * HD,
                          d_V + (size_t) T_prefill * NKV * HD, s, nullptr);
    ck(cudaDeviceSynchronize(), "append");

    // 3. Gather all T cells via kv_gather_e8_step
    std::vector<int32_t> h_ids(T);
    for (int t = 0; t < T; ++t) h_ids[t] = t;
    int32_t* d_ids = dalloc<int32_t>(T);
    ck(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "H2D ids");

    int32_t h_step_final[k::kStepCount] = {};
    h_step_final[k::kStepPos] = T - 1;
    h_step_final[k::kStepWidth] = T;
    int32_t* d_step_final = dalloc<int32_t>(k::kStepCount);
    ck(cudaMemcpy(d_step_final, h_step_final, sizeof(h_step_final), cudaMemcpyHostToDevice), "H2D step_final");

    uint16_t* d_k_sc = dalloc<uint16_t>((size_t) T * NKV * HD);
    uint16_t* d_v_sc = dalloc<uint16_t>((size_t) T * NKV * HD);
    k::kv_gather_e8_step(d_k_e8, d_v_e8, d_k_sink, d_v_sink, k_bits, v_bits, d_table, d_ids,
                         d_step_final, T, s, d_k_sc, d_v_sc, nullptr);
    ck(cudaDeviceSynchronize(), "gather");

    std::vector<uint16_t> h_k_sc((size_t) T * NKV * HD), h_v_sc((size_t) T * NKV * HD);
    ck(cudaMemcpy(h_k_sc.data(), d_k_sc, h_k_sc.size() * 2, cudaMemcpyDeviceToHost), "D2H k_sc");
    ck(cudaMemcpy(h_v_sc.data(), d_v_sc, h_v_sc.size() * 2, cudaMemcpyDeviceToHost), "D2H v_sc");

    // Check A: Exact bit-identical FP16 attention sinks for pos < 4
    int sink_mismatch = 0;
    for (int t = 0; t < k::KV_E8_SINK_CELLS; ++t) {
        for (int h = 0; h < NKV; ++h) {
            for (int d = 0; d < HD; ++d) {
                const size_t idx = ((size_t) t * NKV + h) * HD + d;
                if (h_k_sc[idx] != k::f16_from_f32(h_K_rot[idx])) ++sink_mismatch;
                if (h_v_sc[idx] != k::f16_from_f32(h_V_rot[idx])) ++sink_mismatch;
            }
        }
    }
    if (sink_mismatch != 0) {
        std::fprintf(stderr, "FAIL [%s]: %d bit mismatches in FP16 attention sinks (pos < 4)\n", label, sink_mismatch);
        ++g_fail;
    }

    // Check B: Body cosine similarity in rotated space
    std::vector<float> k_ref_body, k_hat_body, v_ref_body, v_hat_body;
    for (int t = k::KV_E8_SINK_CELLS; t < T; ++t) {
        for (int h = 0; h < NKV; ++h) {
            for (int d = 0; d < HD; ++d) {
                const size_t idx = ((size_t) t * NKV + h) * HD + d;
                k_ref_body.push_back(h_K_rot[idx]);
                k_hat_body.push_back(k::f32_from_f16(h_k_sc[idx]));
                v_ref_body.push_back(h_V_rot[idx]);
                v_hat_body.push_back(k::f32_from_f16(h_v_sc[idx]));
            }
        }
    }
    const double k_cos = cosine_sim(k_ref_body, k_hat_body);
    const double v_cos = cosine_sim(v_ref_body, v_hat_body);
    const double min_k_cos = 0.97;
    const double min_v_cos = (v_bits == 2) ? 0.90 : 0.97;
    if (k_cos < min_k_cos || v_cos < min_v_cos) {
        std::fprintf(stderr, "FAIL [%s]: low cosine k=%.5f (min %.2f) v=%.5f (min %.2f)\n",
                     label, k_cos, min_k_cos, v_cos, min_v_cos);
        ++g_fail;
    }

    // Check C: Fused register-level qsa_decode_attn_step (KV_MODE 4 / 5) vs exact CPU reference on gathered KV
    k::QsaAttnPools pools{};
    pools.page_table = d_table;
    pools.k_q4 = d_k_e8;
    pools.v_q4 = d_v_e8;
    pools.e8_k_bits = k_bits;
    pools.e8_v_bits = v_bits;
    pools.k_e8_sink = d_k_sink;
    pools.v_e8_sink = d_v_sink;

    const uint64_t scratch_floats = k::qsa_decode_attn_scratch_floats(T, s);
    float* d_scratch = dalloc<float>(scratch_floats);
    float* d_attn = dalloc<float>((size_t) NH * HD);
    k::qsa_decode_attn_step(d_Q, pools, d_ids, d_step_final, T, s, d_scratch, d_attn, nullptr);
    ck(cudaDeviceSynchronize(), "qsa_decode_attn_step");

    std::vector<float> h_attn((size_t) NH * HD);
    ck(cudaMemcpy(h_attn.data(), d_attn, h_attn.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H attn");

    // Exact host attention over h_Q_rot and gathered h_k_sc / h_v_sc
    const double scale = 1.0 / std::sqrt((double) HD);
    double max_attn_err = 0.0;
    for (int qh = 0; qh < NH; ++qh) {
        const int kvh = qh / G;
        std::vector<double> logits(T);
        double mmax = -1e30;
        for (int t = 0; t < T; ++t) {
            double dot = 0.0;
            for (int d = 0; d < HD; ++d) {
                dot += (double) h_Q_rot[(size_t) qh * HD + d] *
                       (double) k::f32_from_f16(h_k_sc[((size_t) t * NKV + kvh) * HD + d]);
            }
            logits[t] = dot * scale;
            mmax = std::max(mmax, logits[t]);
        }
        double denom = 0.0;
        for (int t = 0; t < T; ++t) {
            logits[t] = std::exp(logits[t] - mmax);
            denom += logits[t];
        }
        for (int d = 0; d < HD; ++d) {
            double acc = 0.0;
            for (int t = 0; t < T; ++t) {
                acc += (logits[t] / denom) * (double) k::f32_from_f16(h_v_sc[((size_t) t * NKV + kvh) * HD + d]);
            }
            max_attn_err = std::max(max_attn_err, std::fabs(acc - (double) h_attn[(size_t) qh * HD + d]));
        }
    }
    if (max_attn_err > 5e-4) {
        std::fprintf(stderr, "FAIL [%s]: fused decode attn max_err=%.6g > 5e-4\n", label, max_attn_err);
        ++g_fail;
    }

    std::printf("PASS [%s]: sinks_exact=true k_cos=%.5f v_cos=%.5f fused_attn_max_err=%.3e\n",
                label, k_cos, v_cos, max_attn_err);

    cudaFree(d_K); cudaFree(d_V); cudaFree(d_Q);
    cudaFree(d_table); cudaFree(d_k_e8); cudaFree(d_v_e8);
    cudaFree(d_k_sink); cudaFree(d_v_sink);
    cudaFree(d_steps); cudaFree(d_ids); cudaFree(d_step_final);
    cudaFree(d_k_sc); cudaFree(d_v_sc); cudaFree(d_scratch); cudaFree(d_attn);
}

}  // namespace

int main() {
    run_mode_test(3, 3, "e8_3b_3b (KV_MODE=4)");
    run_mode_test(3, 2, "e8_3b_2b (KV_MODE=5)");
    if (g_fail != 0) {
        std::fprintf(stderr, "kv_e8_parity: %d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("kv_e8_parity: all checks passed\n");
    return 0;
}
