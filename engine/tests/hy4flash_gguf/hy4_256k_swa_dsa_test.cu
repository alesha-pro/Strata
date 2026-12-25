// W09 256K Context SWA + DSA Sparse Attention & Quantized Paged KV Engine Verification & Benchmark Suite.
#include "strata/hy4flash_gguf/attention.hpp"
#include "strata/hy4flash_gguf/geometry.hpp"
#include "strata/hy4flash_gguf/indexer.hpp"
#include "strata/hy4flash_gguf/kv_cache.hpp"
#include "strata/kernels/mla_latent_attn.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <set>
#include <string>
#include <vector>

namespace {

using namespace strata::hy4_flash;
using namespace strata::kernels;

#define CUDA_CHECK(call)                                                                          \
    do {                                                                                          \
        cudaError_t _e = (call);                                                                  \
        if (_e != cudaSuccess) {                                                                  \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
            std::exit(1);                                                                         \
        }                                                                                         \
    } while (0)

struct GpuTimer {
    cudaEvent_t a = nullptr, b = nullptr;
    GpuTimer() {
        CUDA_CHECK(cudaEventCreate(&a));
        CUDA_CHECK(cudaEventCreate(&b));
    }
    ~GpuTimer() {
        if (a) cudaEventDestroy(a);
        if (b) cudaEventDestroy(b);
    }
    void start(cudaStream_t s) { CUDA_CHECK(cudaEventRecord(a, s)); }
    float stop(cudaStream_t s) {
        CUDA_CHECK(cudaEventRecord(b, s));
        CUDA_CHECK(cudaEventSynchronize(b));
        float ms = 0.f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, a, b));
        return ms;
    }
};

// Deterministic GPU data fill kernels so we can populate 262,144 tokens in <5 ms.
__global__ void iota_k(int32_t* p, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) p[i] = i;
}

__global__ void fill_kv_f32_k(float* lat, float* pe, int kv_lora, int n_rot, int start_pos, int n_tok,
                              uint32_t seed) {
    const long long total_lat = (long long) n_tok * kv_lora;
    for (long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x; i < total_lat;
         i += (long long) gridDim.x * blockDim.x) {
        const int t = (int) (i / kv_lora);
        const int d = (int) (i % kv_lora);
        uint32_t h = (uint32_t) (start_pos + t) * 2654435761u ^ (uint32_t) d * 2246822519u ^ seed;
        h ^= h >> 16; h *= 0x85ebca6bu; h ^= h >> 13; h *= 0xc2b2ae35u; h ^= h >> 16;
        const float u = ((float) (h & 0xFFFFu) / 32768.0f) - 1.0f;
        lat[i] = u * 0.45f;
    }
    const long long total_pe = (long long) n_tok * n_rot;
    for (long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x; i < total_pe;
         i += (long long) gridDim.x * blockDim.x) {
        const int t = (int) (i / n_rot);
        const int d = (int) (i % n_rot);
        uint32_t h = (uint32_t) (start_pos + t) * 1597334677u ^ (uint32_t) d * 3812015801u ^ (seed + 7u);
        h ^= h >> 16; h *= 0x85ebca6bu; h ^= h >> 13;
        const float u = ((float) (h & 0xFFFFu) / 32768.0f) - 1.0f;
        pe[i] = u * 0.5f;
    }
}

__global__ void fill_pooled_f32_k(float* pooled, int n_pools, int dim, uint32_t seed) {
    const long long total = (long long) n_pools * dim;
    for (long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += (long long) gridDim.x * blockDim.x) {
        const int p = (int) (i / dim);
        const int d = (int) (i % dim);
        uint32_t h = (uint32_t) p * 2654435761u ^ (uint32_t) d * 2246822519u ^ seed;
        h ^= h >> 16; h *= 0x85ebca6bu; h ^= h >> 13; h *= 0xc2b2ae35u; h ^= h >> 16;
        // Approximate zero-mean unit-variance Gaussian via sum of 3 uniforms, with mild channel scaling.
        const float u1 = ((float) (h & 0x3FFu) / 512.0f) - 1.0f;
        const float u2 = ((float) ((h >> 10) & 0x3FFu) / 512.0f) - 1.0f;
        const float u3 = ((float) ((h >> 20) & 0x3FFu) / 512.0f) - 1.0f;
        const float ch_scale = (d % 16 == 0) ? 2.2f : 0.85f;  // mild outlier channels (realistic RMSNorm)
        pooled[i] = (u1 + u2 + u3) * 0.57f * ch_scale;
    }
}

__global__ void plant_needle_pool_k(float* pooled, const float* needle_vec, int pool_idx, int dim, float gain) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d < dim) pooled[(std::size_t) pool_idx * dim + d] = needle_vec[d] * gain;
}

__global__ void inc_dev_len_k(int32_t* d_len) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        d_len[0] += 1;
        d_len[1] = d_len[0] + 1;
    }
}

std::vector<bool> hy41_sliding_mask() {
    // Exact Hy4.1-flash 42-layer pattern: 12 DSA layers {0,1,5,9,13,17,21,25,29,33,37,41}, 30 SWA layers.
    std::vector<bool> sliding(42, true);
    const int dsa[] = {0, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41};
    for (int b : dsa) sliding[(std::size_t) b] = false;
    return sliding;
}

std::vector<int32_t> hy41_indexer_mask() {
    std::vector<int32_t> has(42, 0);
    const int dsa[] = {0, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41};
    for (int b : dsa) has[(std::size_t) b] = 1;
    return has;
}

struct DiffStats {
    double max_abs = 0.0;
    double rel_rms = 0.0;
};

DiffStats compare_vecs(const std::vector<float>& a, const std::vector<float>& b) {
    DiffStats st{};
    double se = 0.0, sr = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const double d = std::fabs((double) a[i] - (double) b[i]);
        if (d > st.max_abs) st.max_abs = d;
        se += d * d;
        sr += (double) a[i] * (double) a[i];
    }
    st.rel_rms = sr > 0.0 ? std::sqrt(se / sr) : std::sqrt(se);
    return st;
}

bool run_vram_audit() {
    std::printf("\n=== 1. FULL 42-LAYER HY4.1-FLASH VRAM AUDIT AT 262,144 (256K) ON 1x RTX 3090 ===\n");
    const int kCtx = 262144;
    const int kKvLora = 512, kRot = 64, kW = 512, kChunk = 2048;
    const auto sliding = hy41_sliding_mask();
    const auto has_idx = hy41_indexer_mask();

    auto measure_cfg = [&](const char* label, int kv_fmt, int swa_ring, int dsa_tiered, int dsa_pages,
                           int idx_fmt) -> bool {
        CUDA_CHECK(cudaDeviceSynchronize());
        std::size_t free0 = 0, total0 = 0;
        CUDA_CHECK(cudaMemGetInfo(&free0, &total0));
        KvCache kv;
        IndexerCache idx;
        std::string err;
        if (!kv_cache_init_hybrid(kv, sliding, kW, kKvLora, kRot, kCtx, kChunk, kv_fmt, err,
                                  swa_ring, dsa_tiered, dsa_pages)) {
            std::fprintf(stderr, "FAIL %s kv init: %s\n", label, err.c_str());
            return false;
        }
        if (!indexer_cache_init(idx, has_idx, 128, 4, kCtx, idx_fmt, err)) {
            std::fprintf(stderr, "FAIL %s idx init: %s\n", label, err.c_str());
            return false;
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        std::size_t free1 = 0, total1 = 0;
        CUDA_CHECK(cudaMemGetInfo(&free1, &total1));
        const double kv_vram_gib = (double) kv_cache_vram_bytes(kv) / (1024.0 * 1024.0 * 1024.0);
        const double kv_host_gib = (double) kv_cache_host_bytes(kv) / (1024.0 * 1024.0 * 1024.0);
        const double idx_vram_gib =
            (double) indexer_cache_bytes(idx.n_layers, idx.key_dim, idx.kpool, kCtx, idx.format) /
            (1024.0 * 1024.0 * 1024.0);
        const double total_vram_gib = kv_vram_gib + idx_vram_gib;
        const double free_left_gib = (double) free1 / (1024.0 * 1024.0 * 1024.0);
        std::printf("  %-38s | KV VRAM: %5.2f GiB | Idx VRAM: %4.2f GiB | Total VRAM: %5.2f GiB | Host DDR4: %4.2f GiB | Free Left: %5.2f GiB\n",
                    label, kv_vram_gib, idx_vram_gib, total_vram_gib, kv_host_gib, free_left_gib);
        return true;
    };

    bool ok = true;
    ok &= measure_cfg("Baseline F16 Linear + F32 Idx", kKvF16, 0, 0, 0, kIdxF32);
    ok &= measure_cfg("Baseline Q8_0 Linear + F32 Idx", kKvQ8, 0, 0, 0, kIdxF32);
    ok &= measure_cfg("W09 Mode A: SWA Ring + Q8 DSA + F16Idx", kKvQ8, 1, 0, 0, kIdxF16);
    ok &= measure_cfg("W09 Mode B: SWA Ring + Tiered32K+F16Id", kKvQ8, 1, 1, 512, kIdxF16);
    ok &= measure_cfg("W09 Mode B-mini: Tiered8K + Q8 Idx", kKvQ8, 1, 1, 128, kIdxQ8);
    return ok;
}

// Helper to run mla_latent_attn cleanly on one block and return host output [n_tok * n_head * R].
std::vector<float> run_mla_block(const KvCache& kv, int block, int n_head, int n_tok, int n_kv,
                                 const float* d_q_abs, const float* d_q_rope, const int32_t* d_q_pos,
                                 const int32_t* d_kv_pos, int window, const int32_t* d_sel, int n_sel,
                                 bool kv_pos_linear, bool gathered, int kv_stride, cudaStream_t stream,
                                 float* out_ms = nullptr, int warmup = 0, int iters = 1,
                                 const KvAttnView* override_view = nullptr) {
    const int R = kv.kv_lora, P = kv.n_rot;
    const void* lat_ptr = override_view ? override_view->kv_cmpr : kv.kv_cmpr[(std::size_t) block];
    const void* pe_ptr = override_view ? override_view->k_pe : kv.k_pe[(std::size_t) block];
    const int ring_mask = override_view ? override_view->ring_mask : kv.ring_mask_of(block);
    const int32_t* active_sel = override_view ? override_view->sel : d_sel;

    MlaLatentArgs a{};
    a.n_head = n_head;
    a.n_tok = n_tok;
    a.R = R;
    a.P = P;
    a.scale = 1.0f / std::sqrt(256.0f);
    a.q_abs = d_q_abs;
    a.qa_tok = R;
    a.qa_head = (int64_t) n_tok * R;
    a.q_rope = d_q_rope;
    a.qr_tok = (int64_t) n_head * P;
    a.qr_head = P;
    if (kv_format(kv) == kKvQ8) {
        a.type = MlaCacheType::kQ8_0;
        a.lat = lat_ptr;
        a.lat_stride = R + R / 16;
        a.lat_scales = reinterpret_cast<const char*>(lat_ptr) + R;
        a.scale_stride = (R + R / 16) / 2;
    } else {
        a.type = MlaCacheType::kF16;
        a.lat = lat_ptr;
        a.lat_stride = R;
    }
    a.pe = pe_ptr;
    a.pe_stride = P;
    a.n_kv = n_kv;
    a.kv_pos = gathered ? nullptr : d_kv_pos;
    a.q_pos = d_q_pos;
    a.window = gathered ? 0 : window;
    a.ring_mask = gathered ? 0 : ring_mask;
    a.kv_pos_linear = gathered ? false : kv_pos_linear;
    a.max_kv = kv_stride;
    a.sel = active_sel;
    a.n_sel = n_sel;
    a.sel_tok = n_sel;
    a.precision = MlaPrecision::kTcFast;
    a.use_pdl = true;

    const int suggest_len = (active_sel != nullptr && n_sel > 0) ? n_sel : kv_stride;
    const int suggest_win = (active_sel == nullptr && kv_pos_linear && window > 0) ? window : 0;
    a.n_split = std::max(1, mla_latent_suggest_splits(n_head, n_tok, suggest_len, a.type, a.precision, false,
                                                      suggest_win));

    MlaLatentPlan plan{};
    CUDA_CHECK(mla_latent_plan(a, &plan));

    float* d_out = nullptr;
    void* d_work = nullptr;
    const std::size_t out_n = (std::size_t) n_tok * n_head * R;
    const std::size_t work_bytes = plan.workspace_bytes;
    CUDA_CHECK(cudaMalloc(&d_out, out_n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_work, std::max<std::size_t>(work_bytes, 64)));
    a.out = d_out;
    a.out_tok = (int64_t) n_head * R;
    a.out_head = R;
    a.workspace = d_work;
    a.workspace_bytes = std::max<std::size_t>(work_bytes, 64);

    for (int i = 0; i < warmup; ++i) CUDA_CHECK(mla_latent_attn(a, stream));
    if (out_ms != nullptr) {
        GpuTimer timer;
        timer.start(stream);
        for (int i = 0; i < iters; ++i) CUDA_CHECK(mla_latent_attn(a, stream));
        *out_ms = timer.stop(stream) / (float) iters;
    } else {
        CUDA_CHECK(mla_latent_attn(a, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    std::vector<float> h_out(out_n);
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, out_n * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFree(d_work));
    return h_out;
}

bool run_swa_ring_parity_and_rollback(cudaStream_t stream) {
    std::printf("\n=== 2. SWA CIRCULAR RING PARITY, SPECDEC ROLLBACK (W08) & CUDA GRAPH REPLAY ===\n");
    const int kCtx = 262144;
    const int kW = 512, kR = 512, kP = 64, kH = 64;
    const std::vector<bool> one_swa = {true};
    KvCache kv_lin, kv_ring;
    std::string err;
    if (!kv_cache_init_hybrid(kv_lin, one_swa, kW, kR, kP, kCtx, 2048, kKvQ8, err, 0, 0) ||
        !kv_cache_init_hybrid(kv_ring, one_swa, kW, kR, kP, kCtx, 2048, kKvQ8, err, 1, 0)) {
        std::fprintf(stderr, "SWA init failed: %s\n", err.c_str());
        return false;
    }
    std::printf("  SWA ring_cap=%d (mask=0x%x), VRAM linear=%.2f MiB vs ring=%.2f MiB (%.1fx savings)\n",
                kv_ring.swa_ring_cap, kv_ring.ring_mask_of(0),
                (double) kv_cache_vram_bytes(kv_lin) / 1048576.0,
                (double) kv_cache_vram_bytes(kv_ring) / 1048576.0,
                (double) kv_cache_vram_bytes(kv_lin) / (double) kv_cache_vram_bytes(kv_ring));

    // Fill all 262,144 tokens in 4096-token chunks into both caches.
    const int chunk = 4096;
    float *d_lat = nullptr, *d_pe = nullptr;
    int32_t* d_kv_pos = nullptr;
    CUDA_CHECK(cudaMalloc(&d_lat, (std::size_t) chunk * kR * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_pe, (std::size_t) chunk * kP * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_kv_pos, (std::size_t) kCtx * sizeof(int32_t)));
    iota_k<<<(kCtx + 255) / 256, 256, 0, stream>>>(d_kv_pos, kCtx);

    const int depths[] = {4096, 65536, 131072, 262144};
    int filled = 0;

    float *d_q_abs = nullptr, *d_q_rope = nullptr;
    int32_t* d_q_pos = nullptr;
    CUDA_CHECK(cudaMalloc(&d_q_abs, (std::size_t) 9 * kH * kR * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_q_rope, (std::size_t) 9 * kH * kP * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_q_pos, 9 * sizeof(int32_t)));
    fill_kv_f32_k<<<256, 256, 0, stream>>>(d_q_abs, d_q_rope, kR, kP, 12345, 9 * kH, 0xCAFEu);

    bool all_ok = true;
    for (int depth : depths) {
        while (filled < depth) {
            const int n = std::min(chunk, depth - filled);
            fill_kv_f32_k<<<512, 256, 0, stream>>>(d_lat, d_pe, kR, kP, filled, n, 0x1337u);
            if (!kv_cache_append(kv_lin, 0, filled, d_lat, d_pe, n, err, stream) ||
                !kv_cache_append(kv_ring, 0, filled, d_lat, d_pe, n, err, stream)) {
                std::fprintf(stderr, "SWA append failed: %s\n", err.c_str());
                return false;
            }
            filled += n;
        }
        for (int M : {1, 4, 9}) {
            std::vector<int32_t> qpos((std::size_t) M);
            for (int t = 0; t < M; ++t) qpos[(std::size_t) t] = depth - M + t;
            CUDA_CHECK(cudaMemcpyAsync(d_q_pos, qpos.data(), (std::size_t) M * sizeof(int32_t),
                                       cudaMemcpyHostToDevice, stream));
            auto ref = run_mla_block(kv_lin, 0, kH, M, depth, d_q_abs, d_q_rope, d_q_pos, d_kv_pos, kW,
                                     nullptr, 0, false, false, kCtx, stream);
            auto ring = run_mla_block(kv_ring, 0, kH, M, depth, d_q_abs, d_q_rope, d_q_pos, d_kv_pos, kW,
                                      nullptr, 0, true, false, kCtx, stream);
            auto lin_direct = run_mla_block(kv_lin, 0, kH, M, depth, d_q_abs, d_q_rope, d_q_pos, d_kv_pos, kW,
                                            nullptr, 0, true, false, kCtx, stream);
            const auto st_auto = compare_vecs(ref, ring);
            const auto st_exact = compare_vecs(lin_direct, ring);
            const bool pass = (st_exact.max_abs == 0.0) && (st_auto.max_abs < 5e-5 && st_auto.rel_rms < 5e-4);
            std::printf("  depth=%6d M=%d | ring_vs_lin_direct=%.2e | auto_split max_abs=%.3e rel_rms=%.3e | %s\n",
                        depth, M, st_exact.max_abs, st_auto.max_abs, st_auto.rel_rms, pass ? "PASS" : "FAIL");
            all_ok &= pass;
        }
    }

    // SpecDec rollback test across wraparound boundary (a = 262134 -> append 9 -> rollback to a+3 -> append 9).
    {
        const int a = 262134;
        const int w = 9;
        const int accept = 3;
        // 1) Speculative append [a, a+9) with seed A
        fill_kv_f32_k<<<128, 256, 0, stream>>>(d_lat, d_pe, kR, kP, a, w, 0xAAAAu);
        kv_cache_append(kv_lin, 0, a, d_lat, d_pe, w, err, stream);
        kv_cache_append(kv_ring, 0, a, d_lat, d_pe, w, err, stream);
        // 2) Rollback to a + accept, overwrite [a+accept, a+accept+6) with seed B
        const int new_len = a + accept;
        kv_lin.len = new_len;
        kv_ring.len = new_len;
        fill_kv_f32_k<<<128, 256, 0, stream>>>(d_lat, d_pe, kR, kP, new_len, 6, 0xBBBBu);
        kv_cache_append(kv_lin, 0, new_len, d_lat, d_pe, 6, err, stream);
        kv_cache_append(kv_ring, 0, new_len, d_lat, d_pe, 6, err, stream);
        const int final_len = new_len + 6;
        int32_t qpos_end = final_len - 1;
        CUDA_CHECK(cudaMemcpyAsync(d_q_pos, &qpos_end, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        auto ref = run_mla_block(kv_lin, 0, kH, 1, final_len, d_q_abs, d_q_rope, d_q_pos, d_kv_pos, kW,
                                 nullptr, 0, true, false, kCtx, stream);
        auto ring = run_mla_block(kv_ring, 0, kH, 1, final_len, d_q_abs, d_q_rope, d_q_pos, d_kv_pos, kW,
                                  nullptr, 0, true, false, kCtx, stream);
        const auto st = compare_vecs(ref, ring);
        const bool pass = st.max_abs == 0.0;
        std::printf("  SpecDec Rollback (a=%d, w=%d, accept=%d) | max_abs=%.3e (bit-exact) | %s\n",
                    a, w, accept, st.max_abs, pass ? "PASS" : "FAIL");
        all_ok &= pass;
    }

    // CUDA Graph capture + replay across 3 consecutive positions (262140, 262141, 262142).
    {
        int32_t* d_len = nullptr;
        CUDA_CHECK(cudaMalloc(&d_len, 2 * sizeof(int32_t)));
        int32_t init_pair[2] = {262140, 262141};
        CUDA_CHECK(cudaMemcpy(d_len, init_pair, sizeof(init_pair), cudaMemcpyHostToDevice));
        fill_kv_f32_k<<<32, 256, 0, stream>>>(d_lat, d_pe, kR, kP, 262140, 1, 0x7777u);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        MlaLatentArgs a{};
        a.n_head = kH; a.n_tok = 1; a.R = kR; a.P = kP; a.scale = 1.0f / std::sqrt(256.0f);
        a.q_abs = d_q_abs; a.qa_tok = kR; a.qa_head = kR;
        a.q_rope = d_q_rope; a.qr_tok = kH * kP; a.qr_head = kP;
        a.type = MlaCacheType::kQ8_0;
        a.lat = kv_ring.kv_cmpr[0]; a.lat_stride = kR + kR / 16;
        a.lat_scales = reinterpret_cast<const char*>(kv_ring.kv_cmpr[0]) + kR;
        a.scale_stride = (kR + kR / 16) / 2;
        a.pe = kv_ring.k_pe[0]; a.pe_stride = kP;
        a.n_kv = kCtx; a.n_kv_dev = d_len + 1; a.n_kv_dev_stride = 0;
        a.q_pos = d_len; a.kv_pos = d_kv_pos;
        a.window = kW; a.ring_mask = kv_ring.ring_mask_of(0); a.kv_pos_linear = true;
        a.max_kv = kCtx; a.precision = MlaPrecision::kTcFast;
        a.n_split = std::max(1, mla_latent_suggest_splits(kH, 1, kCtx, a.type, a.precision, false, kW));
        MlaLatentPlan plan{};
        CUDA_CHECK(mla_latent_plan(a, &plan));
        float* d_out = nullptr; void* d_work = nullptr;
        const std::size_t wb = std::max<std::size_t>(plan.workspace_bytes, 64);
        CUDA_CHECK(cudaMalloc(&d_out, (std::size_t) kH * kR * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_work, wb));
        a.out = d_out; a.out_tok = kH * kR; a.out_head = kR;
        a.workspace = d_work; a.workspace_bytes = wb;

        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        if (!kv_cache_append_dev(kv_ring, 0, d_len, d_lat, d_pe, 1, err, stream)) return false;
        CUDA_CHECK(mla_latent_attn(a, stream));
        inc_dev_len_k<<<1, 1, 0, stream>>>(d_len);
        CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
        CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        // Replay 3 steps: 262140, 262141, 262142
        for (int step = 0; step < 3; ++step) {
            CUDA_CHECK(cudaGraphLaunch(exec, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
        }
        int32_t final_pair[2] = {};
        CUDA_CHECK(cudaMemcpy(final_pair, d_len, sizeof(final_pair), cudaMemcpyDeviceToHost));
        const bool pass = (final_pair[0] == 262143 && final_pair[1] == 262144);
        std::printf("  SWA Ring CUDA Graph Capture+3x Replay -> pos=%d | %s\n", final_pair[0], pass ? "PASS" : "FAIL");
        all_ok &= pass;
        cudaGraphExecDestroy(exec);
        cudaGraphDestroy(graph);
        cudaFree(d_out);
        cudaFree(d_work);
        cudaFree(d_len);
    }

    cudaFree(d_lat); cudaFree(d_pe); cudaFree(d_kv_pos);
    cudaFree(d_q_abs); cudaFree(d_q_rope); cudaFree(d_q_pos);
    return all_ok;
}

bool run_dsa_indexer_quality_and_speed(cudaStream_t stream) {
    std::printf("\n=== 3. DSA INDEXER QUALITY GATE (KL, TOP-512 RECALL, PASSKEY/NEEDLE) & SPEED ===\n");
    const int kCtx = 262144;
    const int kPool = 4, kDim = 128, kHeads = 16, kTopK = 2048;
    const int kMaxPools = kCtx / kPool;  // 65,536
    const int kTopPools = kTopK / kPool - 1;  // 511

    float *d_pooled_f32 = nullptr, *d_iqr = nullptr, *d_wgt = nullptr, *d_score_ref = nullptr, *d_score_cmp = nullptr;
    void *d_pooled_f16 = nullptr, *d_pooled_bf16 = nullptr, *d_pooled_q8 = nullptr;
    int32_t *d_sel_ref = nullptr, *d_sel_cmp = nullptr, *d_q_pos = nullptr;
    float *d_needle = nullptr;

    CUDA_CHECK(cudaMalloc(&d_pooled_f32, (std::size_t) kMaxPools * kDim * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_pooled_f16, (std::size_t) kMaxPools * indexer_pool_row_bytes(kDim, kIdxF16)));
    CUDA_CHECK(cudaMalloc(&d_pooled_bf16, (std::size_t) kMaxPools * indexer_pool_row_bytes(kDim, kIdxBF16)));
    CUDA_CHECK(cudaMalloc(&d_pooled_q8, (std::size_t) kMaxPools * indexer_pool_row_bytes(kDim, kIdxQ8)));
    CUDA_CHECK(cudaMalloc(&d_iqr, (std::size_t) 9 * kHeads * kDim * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_wgt, (std::size_t) 9 * kHeads * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_score_ref, (std::size_t) 9 * kMaxPools * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_score_cmp, (std::size_t) 9 * kMaxPools * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_sel_ref, (std::size_t) 9 * kTopK * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_sel_cmp, (std::size_t) 9 * kTopK * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_q_pos, 9 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_needle, (std::size_t) kDim * sizeof(float)));

    // Generate realistic query & weights on host (so we can plant 4 passkey/needle vectors aligned with query).
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> h_iqr(9 * kHeads * kDim), h_wgt(9 * kHeads), h_needle(kDim, 0.f);
    for (float& x : h_iqr) x = nd(rng);
    for (int t = 0; t < 9; ++t)
        for (int h = 0; h < kHeads; ++h)
            h_wgt[(std::size_t) t * kHeads + h] = (0.5f + 0.1f * (h % 5)) / std::sqrt((float) (kHeads * kDim));
    // Construct needle direction as normalized average of token-0 head queries.
    for (int d = 0; d < kDim; ++d) {
        double s = 0.0;
        for (int h = 0; h < kHeads; ++h) s += h_iqr[(std::size_t) h * kDim + d];
        h_needle[(std::size_t) d] = (float) (s / std::sqrt((double) kHeads));
    }
    CUDA_CHECK(cudaMemcpy(d_iqr, h_iqr.data(), h_iqr.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_wgt, h_wgt.data(), h_wgt.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_needle, h_needle.data(), h_needle.size() * sizeof(float), cudaMemcpyHostToDevice));

    // Fill 65,536 pools with realistic background noise.
    fill_pooled_f32_k<<<1024, 256, 0, stream>>>(d_pooled_f32, kMaxPools, kDim, 0x2026u);

    // Plant 4 passkey/needle pools at 10%, 35%, 65%, 88% of each depth's range (here planted for 256K + early depths).
    const int needles_256k[4] = {6553, 22937, 42598, 57671};   // tokens ~26K, 92K, 170K, 230K
    const float needle_gains[4] = {1.35f, 1.25f, 1.15f, 1.05f};
    for (int i = 0; i < 4; ++i)
        plant_needle_pool_k<<<1, 128, 0, stream>>>(d_pooled_f32, d_needle, needles_256k[i], kDim, needle_gains[i]);
    // Also plant needles inside 4K, 64K, 128K
    const int needles_early[4] = {256, 700, 12000, 28000};
    for (int i = 0; i < 4; ++i)
        plant_needle_pool_k<<<1, 128, 0, stream>>>(d_pooled_f32, d_needle, needles_early[i], kDim, 1.25f);

    indexer_quantize_pooled(d_pooled_f32, d_pooled_f16, kDim, kMaxPools, kIdxF16, stream);
    indexer_quantize_pooled(d_pooled_f32, d_pooled_bf16, kDim, kMaxPools, kIdxBF16, stream);
    indexer_quantize_pooled(d_pooled_f32, d_pooled_q8, kDim, kMaxPools, kIdxQ8, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    bool all_ok = true;
    const int depths[] = {4096, 65536, 131072, 262144};

    // Exercise the production stride (capacity plus the carry pool) on
    // multiple queries. A single query always starts on an aligned row.
    {
        constexpr int rows = 8;
        int32_t pos[rows];
        std::vector<int32_t> aligned(rows * kTopK), carry(rows * kTopK);
        for (int end : {2056, 2304, kCtx}) {
            for (int t = 0; t < rows; ++t) pos[t] = end - rows + t;
            CUDA_CHECK(cudaMemcpy(d_q_pos, pos, sizeof(pos), cudaMemcpyHostToDevice));
            for (int extra : {0, 1}) {
                indexer_score_and_select(d_iqr, d_wgt, d_pooled_f16, kIdxF16, d_score_cmp, d_sel_cmp,
                                         kMaxPools + extra, end / kPool, rows, kPool, kTopPools, kTopK,
                                         d_q_pos, true, true, stream);
                CUDA_CHECK(cudaStreamSynchronize(stream));
                auto& dst = extra ? carry : aligned;
                CUDA_CHECK(cudaMemcpy(dst.data(), d_sel_cmp, dst.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
            }
            std::printf("  Radix selection, depth %d, 8 rows, stride %d vs %d: %s\n",
                        end, kMaxPools, kMaxPools + 1, aligned == carry ? "PASS" : "FAIL");
            all_ok &= aligned == carry;
        }
    }

    // Helper: compute KL(P_ref || P_fmt) over softmax of selected pool scores (proxy for DSA attention distribution).
    auto compute_kl = [](const std::vector<float>& scores_ref, const std::vector<int32_t>& sel_ref,
                         const std::vector<int32_t>& sel_fmt, int n_top, int kpool) -> double {
        // Compute softmax over union of selected pools using exact reference scores, comparing mass & KL.
        std::set<int> u;
        for (int i = 0; i < n_top; ++i) {
            if (sel_ref[(std::size_t) i * kpool] >= 0) u.insert(sel_ref[(std::size_t) i * kpool] / kpool);
            if (sel_fmt[(std::size_t) i * kpool] >= 0) u.insert(sel_fmt[(std::size_t) i * kpool] / kpool);
        }
        std::set<int> s_ref, s_fmt;
        for (int i = 0; i < n_top; ++i) {
            if (sel_ref[(std::size_t) i * kpool] >= 0) s_ref.insert(sel_ref[(std::size_t) i * kpool] / kpool);
            if (sel_fmt[(std::size_t) i * kpool] >= 0) s_fmt.insert(sel_fmt[(std::size_t) i * kpool] / kpool);
        }
        double m = -1e30;
        for (int p : u) m = std::max(m, (double) scores_ref[(std::size_t) p]);
        double z_ref = 0.0, z_fmt = 0.0;
        const double eps_p = 1e-9;
        for (int p : u) {
            const double e = std::exp((double) scores_ref[(std::size_t) p] - m);
            if (s_ref.count(p)) z_ref += e;
            if (s_fmt.count(p)) z_fmt += e;
        }
        double kl = 0.0;
        for (int p : s_ref) {
            const double pr = std::exp((double) scores_ref[(std::size_t) p] - m) / z_ref;
            const double pf = s_fmt.count(p) ? (std::exp((double) scores_ref[(std::size_t) p] - m) / z_fmt) : eps_p;
            if (pr > 0.0) kl += pr * std::log(pr / std::max(pf, eps_p));
        }
        return std::max(0.0, kl);
    };

    for (int depth : depths) {
        const int n_live = depth / kPool;
        const int32_t qpos0 = depth - 1;
        CUDA_CHECK(cudaMemcpy(d_q_pos, &qpos0, sizeof(int32_t), cudaMemcpyHostToDevice));

        // 1) Legacy FP32 reference
        GpuTimer t_leg;
        indexer_score_and_select(d_iqr, d_wgt, d_pooled_f32, kIdxF32, d_score_ref, d_sel_ref, kMaxPools,
                                 n_live, 1, kPool, kTopPools, kTopK, d_q_pos, true, false, stream);
        t_leg.start(stream);
        const int leg_iters = 5;
        for (int it = 0; it < leg_iters; ++it)
            indexer_score_and_select(d_iqr, d_wgt, d_pooled_f32, kIdxF32, d_score_ref, d_sel_ref, kMaxPools,
                                     n_live, 1, kPool, kTopPools, kTopK, d_q_pos, true, false, stream);
        const float leg_ms = t_leg.stop(stream) / (float) leg_iters;

        std::vector<float> h_sc_ref((std::size_t) n_live);
        std::vector<int32_t> h_sel_ref((std::size_t) kTopK);
        CUDA_CHECK(cudaMemcpy(h_sc_ref.data(), d_score_ref, (std::size_t) n_live * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_sel_ref.data(), d_sel_ref, (std::size_t) kTopK * sizeof(int32_t), cudaMemcpyDeviceToHost));
        std::set<int> ref_pools;
        for (int i = 0; i < kTopPools; ++i)
            if (h_sel_ref[(std::size_t) i * kPool] >= 0) ref_pools.insert(h_sel_ref[(std::size_t) i * kPool] / kPool);

        std::printf("  --- Depth %6d (%5d pools) | Legacy FP32 score_k+select_k: %.3f ms/layer (12L = %.2f ms) ---\n",
                    depth, n_live, leg_ms, leg_ms * 12.0f);

        struct FmtCase { const char* name; int fmt; const void* ptr; };
        const FmtCase cases[] = {
            {"Fast FP32 (SIMT+Radix)", kIdxF32, d_pooled_f32},
            {"Fast FP16 (TC  +Radix)", kIdxF16, d_pooled_f16},
            {"Fast BF16 (TC  +Radix)", kIdxBF16, d_pooled_bf16},
            {"Fast Q8_0 (TC  +Radix)", kIdxQ8, d_pooled_q8},
        };

        for (const auto& fc : cases) {
            for (int w = 0; w < 10; ++w)
                indexer_score_and_select(d_iqr, d_wgt, fc.ptr, fc.fmt, d_score_cmp, d_sel_cmp, kMaxPools,
                                         n_live, 1, kPool, kTopPools, kTopK, d_q_pos, true, true, stream);
            GpuTimer t;
            t.start(stream);
            const int iters = 30;
            for (int it = 0; it < iters; ++it)
                indexer_score_and_select(d_iqr, d_wgt, fc.ptr, fc.fmt, d_score_cmp, d_sel_cmp, kMaxPools,
                                         n_live, 1, kPool, kTopPools, kTopK, d_q_pos, true, true, stream);
            const float ms = t.stop(stream) / (float) iters;

            std::vector<int32_t> h_sel((std::size_t) kTopK);
            CUDA_CHECK(cudaMemcpy(h_sel.data(), d_sel_cmp, (std::size_t) kTopK * sizeof(int32_t), cudaMemcpyDeviceToHost));
            int overlap = 0;
            std::set<int> fmt_pools;
            for (int i = 0; i < kTopPools; ++i) {
                const int p = h_sel[(std::size_t) i * kPool] / kPool;
                if (h_sel[(std::size_t) i * kPool] >= 0) {
                    fmt_pools.insert(p);
                    if (ref_pools.count(p)) ++overlap;
                }
            }
            const double recall = ref_pools.empty() ? 1.0 : (double) overlap / (double) ref_pools.size();
            const double kl = compute_kl(h_sc_ref, h_sel_ref, h_sel, kTopPools, kPool);

            // Check planted needles within live range
            int n_expect = 0, n_found = 0;
            const int* nlist = (depth == 262144) ? needles_256k : needles_early;
            for (int i = 0; i < 4; ++i) {
                if (nlist[i] < n_live - 1) {
                    ++n_expect;
                    if (fmt_pools.count(nlist[i])) ++n_found;
                }
            }
            std::printf("    %-22s | %.4f ms (%.1fx) | 12L=%.2f ms | Top-511 recall=%.2f%% | Needles=%d/%d | KL=%.4e\n",
                        fc.name, ms, leg_ms / ms, ms * 12.0f, recall * 100.0, n_found, n_expect, kl);
            if (fc.fmt == kIdxF16 && (recall < 0.99 || n_found < n_expect)) all_ok = false;
            if (fc.fmt == kIdxF32 && (recall < 0.999 || n_found < n_expect)) all_ok = false;
        }
    }

    cudaFree(d_pooled_f32); cudaFree(d_pooled_f16); cudaFree(d_pooled_bf16); cudaFree(d_pooled_q8);
    cudaFree(d_iqr); cudaFree(d_wgt); cudaFree(d_score_ref); cudaFree(d_score_cmp);
    cudaFree(d_sel_ref); cudaFree(d_sel_cmp); cudaFree(d_q_pos); cudaFree(d_needle);
    return all_ok;
}

bool run_tiered_dsa_parity_and_bench(cudaStream_t stream) {
    std::printf("\n=== 4. TIERED PAGED DSA KV PARITY & FULL 42-LAYER LATENCY MATRIX (4K..256K) ===\n");
    const int kCtx = 262144;
    const int kR = 512, kP = 64, kSwaH = 64, kDsaH = 32, kW = 512, kSel = 2048;

    // 2 blocks: block 0 = SWA, block 1 = DSA.
    const std::vector<bool> mask = {true, false};
    KvCache kv_vram, kv_tiered;
    std::string err;
    if (!kv_cache_init_hybrid(kv_vram, mask, kW, kR, kP, kCtx, 2048, kKvQ8, err, 0, 0) ||
        !kv_cache_init_hybrid(kv_tiered, mask, kW, kR, kP, kCtx, 2048, kKvQ8, err, 1, 1, 512)) {
        std::fprintf(stderr, "Tiered init failed: %s\n", err.c_str());
        return false;
    }

    // Incrementally populate tokens up to each depth (matches real streaming inference so VRAM recent ring holds [depth-32K..depth)).
    const int chunk = 4096;
    float *d_lat = nullptr, *d_pe = nullptr;
    int32_t* d_kv_pos = nullptr;
    CUDA_CHECK(cudaMalloc(&d_lat, (std::size_t) chunk * kR * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_pe, (std::size_t) chunk * kP * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_kv_pos, (std::size_t) kCtx * sizeof(int32_t)));
    iota_k<<<(kCtx + 255) / 256, 256, 0, stream>>>(d_kv_pos, kCtx);

    const int max_m = 9;
    float *d_q_abs = nullptr, *d_q_rope = nullptr;
    int32_t *d_q_pos = nullptr, *d_sel = nullptr;
    CUDA_CHECK(cudaMalloc(&d_q_abs, (std::size_t) max_m * kSwaH * kR * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_q_rope, (std::size_t) max_m * kSwaH * kP * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_q_pos, (std::size_t) max_m * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_sel, (std::size_t) max_m * kSel * sizeof(int32_t)));
    fill_kv_f32_k<<<256, 256, 0, stream>>>(d_q_abs, d_q_rope, kR, kP, 999, max_m * kSwaH, 0xBEEFu);

    bool all_ok = true;
    const int depths[] = {4096, 65536, 131072, 262144};
    int filled = 0;

    for (int depth : depths) {
        while (filled < depth) {
            const int n = std::min(chunk, depth - filled);
            fill_kv_f32_k<<<512, 256, 0, stream>>>(d_lat, d_pe, kR, kP, filled, n, 0x55AAu);
            if (!kv_cache_append(kv_vram, 0, filled, d_lat, d_pe, n, err, stream) ||
                !kv_cache_append(kv_vram, 1, filled, d_lat, d_pe, n, err, stream) ||
                !kv_cache_append(kv_tiered, 0, filled, d_lat, d_pe, n, err, stream) ||
                !kv_cache_append(kv_tiered, 1, filled, d_lat, d_pe, n, err, stream)) {
                std::fprintf(stderr, "Populate failed: %s\n", err.c_str());
                return false;
            }
            filled += n;
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
        std::printf("\n  --- Depth = %6d ---\n", depth);
        for (int M : {1, 4, 9}) {
            std::vector<int32_t> qpos((std::size_t) M);
            for (int t = 0; t < M; ++t) qpos[(std::size_t) t] = depth - M + t;
            CUDA_CHECK(cudaMemcpy(d_q_pos, qpos.data(), (std::size_t) M * sizeof(int32_t), cudaMemcpyHostToDevice));

            // Realistic mixed sparse selection (2048 tokens = 512 pools of 4):
            // 25% prefix [0..4095], 50% cold mid-context (pinned DDR4), 25% recent tail [depth-32K..depth-1].
            std::vector<int32_t> h_sel((std::size_t) M * kSel, -1);
            for (int t = 0; t < M; ++t) {
                const int qp = qpos[(std::size_t) t];
                const int n_avail = qp + 1;
                if (n_avail <= kSel) {
                    for (int i = 0; i < n_avail; ++i) h_sel[(std::size_t) t * kSel + i] = i;
                } else {
                    int idx = 0;
                    const int n_pref = 512;
                    const int n_recent = 512;
                    const int n_cold = kSel - n_pref - n_recent;  // 1024 cold tokens = 50% DDR4 traffic!
                    for (int i = 0; i < n_pref; ++i) h_sel[(std::size_t) t * kSel + idx++] = i * 4 + (i & 3);
                    const int cold_lo = 4096;
                    const int cold_hi = std::max(cold_lo + n_cold, qp - 32768);
                    const int step = std::max(1, (cold_hi - cold_lo) / n_cold);
                    for (int i = 0; i < n_cold; ++i)
                        h_sel[(std::size_t) t * kSel + idx++] = std::min(qp - n_recent - 1, cold_lo + i * step);
                    for (int i = 0; i < n_recent; ++i)
                        h_sel[(std::size_t) t * kSel + idx++] = qp - n_recent + 1 + i;
                }
            }
            CUDA_CHECK(cudaMemcpy(d_sel, h_sel.data(), h_sel.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

            // 1) SWA timing: Legacy linear scan vs W09 SWA Direct Ring
            float swa_leg_ms = 0.f, swa_ring_ms = 0.f;
            run_mla_block(kv_vram, 0, kSwaH, M, depth, d_q_abs, d_q_rope, d_q_pos, d_kv_pos, kW,
                          nullptr, 0, false, false, kCtx, stream, &swa_leg_ms, 5, 25);
            run_mla_block(kv_tiered, 0, kSwaH, M, depth, d_q_abs, d_q_rope, d_q_pos, d_kv_pos, kW,
                          nullptr, 0, true, false, kCtx, stream, &swa_ring_ms, 5, 25);

            // 2) DSA parity & timing: VRAM Linear vs DsaTiered (50% cold DDR4 gather!)
            float dsa_vram_ms = 0.f, dsa_tiered_ms = 0.f, gather_ms = 0.f;
            auto dsa_ref = run_mla_block(kv_vram, 1, kDsaH, M, depth, d_q_abs, d_q_rope, d_q_pos, d_kv_pos, 0,
                                         d_sel, kSel, false, false, kCtx, stream, &dsa_vram_ms, 5, 25);

            KvAttnView view{};
            if (!kv_cache_prepare_attn(kv_tiered, 1, M, depth, nullptr, d_sel, kSel, view, err, stream)) {
                std::fprintf(stderr, "kv_cache_prepare_attn failed: %s\n", err.c_str());
                return false;
            }
            CUDA_CHECK(cudaStreamSynchronize(stream));
            // Time gather alone
            {
                for (int w = 0; w < 5; ++w)
                    kv_cache_prepare_attn(kv_tiered, 1, M, depth, nullptr, d_sel, kSel, view, err, stream);
                GpuTimer tg;
                tg.start(stream);
                for (int it = 0; it < 25; ++it)
                    kv_cache_prepare_attn(kv_tiered, 1, M, depth, nullptr, d_sel, kSel, view, err, stream);
                gather_ms = tg.stop(stream) / 25.0f;
            }
            auto dsa_tier = run_mla_block(kv_tiered, 1, kDsaH, M, view.n_kv, d_q_abs, d_q_rope, d_q_pos,
                                          nullptr, 0, view.sel, kSel, false, view.gathered, view.kv_stride,
                                          stream, &dsa_tiered_ms, 5, 25, &view);
            const auto st = compare_vecs(dsa_ref, dsa_tier);
            const bool pass = st.max_abs < 1e-4 && st.rel_rms < 1e-5;
            all_ok &= pass;

            const float tot_leg = 30.f * swa_leg_ms + 12.f * dsa_vram_ms;
            const float tot_modeA = 30.f * swa_ring_ms + 12.f * dsa_vram_ms;
            const float tot_modeB = 30.f * swa_ring_ms + 12.f * (gather_ms + dsa_tiered_ms);
            std::printf("    M=%d | SWA: %.3f->%.3f ms (%.1fx) | DSA VRAM=%.3f ms | Tiered=%.3f+%.3f=%.3f ms | parity=%.2e %s | 42L Attn: Leg=%.2f ModeA=%.2f ModeB=%.2f ms\n",
                        M, swa_leg_ms, swa_ring_ms, swa_leg_ms / swa_ring_ms,
                        dsa_vram_ms, gather_ms, dsa_tiered_ms, gather_ms + dsa_tiered_ms,
                        st.max_abs, pass ? "PASS" : "FAIL",
                        tot_leg, tot_modeA, tot_modeB);
        }
    }

    // Explicit Tiered DSA SpecDec Rollback guard-band test at 262K:
    // Append w=9 speculative tokens at [a, a+9), roll back to a+3, then select tokens right at
    // the recent-ring overwrite boundary [a - 32768 .. a - 32752) + cold + recent. Must be bit-exact 0.0!
    {
        const int a = 262130;
        const int w = 9;
        const int accept = 3;
        fill_kv_f32_k<<<64, 256, 0, stream>>>(d_lat, d_pe, kR, kP, a, w, 0xDEADu);
        kv_cache_append(kv_vram, 1, a, d_lat, d_pe, w, err, stream);
        kv_cache_append(kv_tiered, 1, a, d_lat, d_pe, w, err, stream);
        const int new_len = a + accept;
        int32_t qp = new_len - 1;
        CUDA_CHECK(cudaMemcpy(d_q_pos, &qp, sizeof(int32_t), cudaMemcpyHostToDevice));
        std::vector<int32_t> h_sel((std::size_t) kSel, -1);
        int idx = 0;
        // Boundary tokens whose ring slots were just overwritten by speculative [a+3..a+9)
        const int bnd = new_len - kv_tiered.dsa_recent_slots;
        for (int i = 0; i < 64; ++i) h_sel[(std::size_t) idx++] = bnd + i;
        for (int i = 0; i < 960; ++i) h_sel[(std::size_t) idx++] = 8192 + i * 200;
        for (int i = 0; i < 1024; ++i) h_sel[(std::size_t) idx++] = new_len - 1024 + i;
        CUDA_CHECK(cudaMemcpy(d_sel, h_sel.data(), h_sel.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        auto ref = run_mla_block(kv_vram, 1, kDsaH, 1, new_len, d_q_abs, d_q_rope, d_q_pos, d_kv_pos, 0,
                                 d_sel, kSel, false, false, kCtx, stream);
        KvAttnView view{};
        kv_cache_prepare_attn(kv_tiered, 1, 1, new_len, nullptr, d_sel, kSel, view, err, stream);
        auto tier = run_mla_block(kv_tiered, 1, kDsaH, 1, view.n_kv, d_q_abs, d_q_rope, d_q_pos,
                                  nullptr, 0, view.sel, kSel, false, view.gathered, view.kv_stride,
                                  stream, nullptr, 0, 1, &view);
        const auto st = compare_vecs(ref, tier);
        const bool pass = st.max_abs == 0.0;
        all_ok &= pass;
        std::printf("\n  Tiered DSA SpecDec Rollback Guard-Band (a=%d, w=%d, accept=%d, bnd=%d) | max_abs=%.2e | %s\n",
                    a, w, accept, bnd, st.max_abs, pass ? "PASS" : "FAIL");
    }

    // Prefill T=2048 benchmark at depth=262,144 (SWA Direct Ring vs Legacy + DSA VRAM)
    {
        const int T = 2048;
        float *d_qp_abs = nullptr, *d_qp_rope = nullptr;
        int32_t* d_qp_pos = nullptr;
        CUDA_CHECK(cudaMalloc(&d_qp_abs, (std::size_t) T * kSwaH * kR * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_qp_rope, (std::size_t) T * kSwaH * kP * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_qp_pos, (std::size_t) T * sizeof(int32_t)));
        fill_kv_f32_k<<<1024, 256, 0, stream>>>(d_qp_abs, d_qp_rope, kR, kP, 500, T * kSwaH, 0xFACEu);
        std::vector<int32_t> qp((std::size_t) T);
        for (int t = 0; t < T; ++t) qp[(std::size_t) t] = kCtx - T + t;
        CUDA_CHECK(cudaMemcpy(d_qp_pos, qp.data(), (std::size_t) T * sizeof(int32_t), cudaMemcpyHostToDevice));

        float swa_pref_leg = 0.f, swa_pref_ring = 0.f;
        run_mla_block(kv_vram, 0, kSwaH, T, kCtx, d_qp_abs, d_qp_rope, d_qp_pos, d_kv_pos, kW,
                      nullptr, 0, false, false, kCtx, stream, &swa_pref_leg, 1, 3);
        run_mla_block(kv_tiered, 0, kSwaH, T, kCtx, d_qp_abs, d_qp_rope, d_qp_pos, d_kv_pos, kW,
                      nullptr, 0, true, false, kCtx, stream, &swa_pref_ring, 1, 5);
        std::printf("\n  --- Prefill T=2048 at tail depth=262,144 ---\n");
        std::printf("    SWA (64H, W=512): Legacy=%.2f ms -> W09 SWA Direct Ring=%.2f ms (%.1fx speedup! 30L: %.1f -> %.1f ms)\n",
                    swa_pref_leg, swa_pref_ring, swa_pref_leg / swa_pref_ring,
                    30.f * swa_pref_leg, 30.f * swa_pref_ring);

        cudaFree(d_qp_abs); cudaFree(d_qp_rope); cudaFree(d_qp_pos);
    }

    cudaFree(d_lat); cudaFree(d_pe); cudaFree(d_kv_pos);
    cudaFree(d_q_abs); cudaFree(d_q_rope); cudaFree(d_q_pos); cudaFree(d_sel);
    return all_ok;
}

}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 1) {
        std::fprintf(stderr, "No CUDA device available\n");
        return 77;
    }
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("Device: %s (sm_%d%d, %d SMs, %.2f GiB VRAM)\n", prop.name, prop.major, prop.minor,
                prop.multiProcessorCount, (double) prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0));

    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));

    bool ok = true;
    ok &= run_vram_audit();
    ok &= run_swa_ring_parity_and_rollback(stream);
    ok &= run_dsa_indexer_quality_and_speed(stream);
    ok &= run_tiered_dsa_parity_and_bench(stream);

    CUDA_CHECK(cudaStreamDestroy(stream));
    std::printf("\n=== OVERALL W09 256K GATE: %s ===\n", ok ? "ALL PASSED" : "FAILED");
    return ok ? 0 : 1;
}
