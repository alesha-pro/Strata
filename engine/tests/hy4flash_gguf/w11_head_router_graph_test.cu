// W11 verification and sm_86 benchmark suite:
//   1. Exact Q8/Q6/Q4 Bound-and-Recheck LM Head (0-ULP exact greedy & top-K, ties, overflow, multi-step, CUDA Graph)
//   2. Fused Router (512 -> top-16 + vram_slot) & Fused Glue kernels (0-ULP bit-identical)
//   3. Persistent Multi-Bucket End-to-End 42-layer CUDA Graphs (M=1, 4, 8, dynamic vram_slot + device SWA/DSA offsets)

#include "strata/hy4flash_gguf/attention.hpp"
#include "strata/hy4flash_gguf/head_screen.hpp"
#include "strata/hy4flash_gguf/ihc.hpp"
#include "strata/hy4flash_gguf/kv_cache.hpp"
#include "strata/hy4flash_gguf/own.hpp"
#include "strata/hy4flash_gguf/own_decode.hpp"
#include "strata/hy4flash_gguf/sampler.hpp"

#include "../../src/hy4flash_gguf/sharded_head.hpp"
#include "../../src/hy4flash_gguf/peer_reduce.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace strata::hy4_flash;

namespace {

#define CK(expr)                                                                                                  \
    do {                                                                                                          \
        cudaError_t _e = (expr);                                                                                  \
        if (_e != cudaSuccess) {                                                                                  \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e));       \
            std::exit(1);                                                                                         \
        }                                                                                                         \
    } while (0)

#define REQUIRE(cond, ...)                                                                                        \
    do {                                                                                                          \
        if (!(cond)) {                                                                                            \
            std::fprintf(stderr, "FAIL at %s:%d: ", __FILE__, __LINE__);                                          \
            std::fprintf(stderr, __VA_ARGS__);                                                                    \
            std::fprintf(stderr, "\n");                                                                           \
            std::exit(1);                                                                                         \
        }                                                                                                         \
    } while (0)

struct DevBuf {
    void* p = nullptr;
    size_t n = 0;
    explicit DevBuf(size_t bytes = 0) : n(bytes) {
        if (bytes > 0) {
            CK(cudaMalloc(&p, bytes));
            CK(cudaMemset(p, 0, bytes));
        }
    }
    ~DevBuf() { if (p) cudaFree(p); }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    template <class T> T* as() const { return static_cast<T*>(p); }
    template <class T> void put(const std::vector<T>& v) {
        CK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    }
    template <class T> std::vector<T> get(size_t count) const {
        std::vector<T> out(count);
        CK(cudaMemcpy(out.data(), p, count * sizeof(T), cudaMemcpyDeviceToHost));
        return out;
    }
};

// Reference unfused kernels matching attention.cu exactly (for 0-ULP comparison).
__device__ __forceinline__ float ref_warp_sum(float v) {
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m, 32);
    return v;
}

__global__ void ref_f32_matvec_k(const float* __restrict__ w, const float* __restrict__ x, float* __restrict__ y,
                                 int n_in, int n_out, int n_tok) {
    const int ot = blockIdx.x;
    const int o = ot % n_out, t = ot / n_out;
    if (t >= n_tok) return;
    const float* wr = w + (long long) o * n_in;
    const float* xr = x + (long long) t * n_in;
    float acc = 0.f;
    if ((n_in & 1) == 0 && ((uintptr_t) wr & 7) == 0 && ((uintptr_t) xr & 7) == 0) {
        const float2* w2 = (const float2*) wr;
        const float2* x2 = (const float2*) xr;
        for (int i = threadIdx.x; i < n_in / 2; i += 256) {
            const float2 a = w2[i], b = x2[i];
            acc += a.x * b.x;
            acc += a.y * b.y;
        }
    } else {
        for (int i = threadIdx.x; i < n_in; i += 256) acc += wr[i] * xr[i];
    }
    acc = ref_warp_sum(acc);
    __shared__ float part[8];
    if ((threadIdx.x & 31) == 0) part[threadIdx.x / 32] = acc;
    __syncthreads();
    if (threadIdx.x < 32) {
        float v = threadIdx.x < 8 ? part[threadIdx.x] : 0.f;
        v = ref_warp_sum(v);
        if (threadIdx.x == 0) y[(long long) t * n_out + o] = v;
    }
}

__global__ void ref_map_slots_k(const int32_t* ids, const int32_t* slot_of, int32_t* out, int n, int n_expert) {
    for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < n; j += gridDim.x * blockDim.x) {
        const int e = ids[j];
        out[j] = (e >= 0 && e < n_expert) ? slot_of[e] : 0;
    }
}

__global__ void ref_sigmoid_gate_k(float* x, const float* g, long long n) {
    for (long long i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        x[i] *= __fdividef(1.f, 1.f + __expf(-g[i]));
    }
}

// Quantized weight builders for BF16, Q8_0, Q6_K (matching GGUF / FORMAT-SPEC).
uint16_t f32_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7fffu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

uint16_t f32_to_f16(float f) {
    return __half_as_ushort(__float2half_rn(f));
}

std::vector<uint8_t> pack_weights(int wtype, const std::vector<float>& wf, int n_in, int n_out) {
    if (wtype == own::kTypeBF16) {
        std::vector<uint8_t> out((size_t) n_out * n_in * 2);
        auto* p = reinterpret_cast<uint16_t*>(out.data());
        for (size_t i = 0; i < wf.size(); ++i) p[i] = f32_to_bf16(wf[i]);
        return out;
    }
    if (wtype == own::kTypeQ8_0) {
        const int nb = n_in / 32;
        std::vector<uint8_t> out((size_t) n_out * nb * 34);
        for (int r = 0; r < n_out; ++r) {
            for (int b = 0; b < nb; ++b) {
                const float* src = wf.data() + (size_t) r * n_in + b * 32;
                float ma = 0.0f;
                for (int i = 0; i < 32; ++i) ma = std::max(ma, std::fabs(src[i]));
                const uint16_t dh = f32_to_f16(ma / 127.0f);
                const float d = __half2float(__ushort_as_half(dh));
                const float inv = d > 0.0f ? 1.0f / d : 0.0f;
                uint8_t* dst = out.data() + ((size_t) r * nb + b) * 34;
                std::memcpy(dst, &dh, 2);
                for (int i = 0; i < 32; ++i) {
                    int q = static_cast<int>(std::lrint(src[i] * inv));
                    q = std::max(-127, std::min(127, q));
                    dst[2 + i] = static_cast<uint8_t>(static_cast<int8_t>(q));
                }
            }
        }
        return out;
    }
    // kTypeQ6_K (210 bytes per 256 elements)
    const int nsb = n_in / 256;
    std::vector<uint8_t> out((size_t) n_out * nsb * 210, 0);
    for (int r = 0; r < n_out; ++r) {
        for (int sb = 0; sb < nsb; ++sb) {
            const float* src = wf.data() + (size_t) r * n_in + sb * 256;
            uint8_t* bp = out.data() + ((size_t) r * nsb + sb) * 210;
            float sub_max[16];
            float sb_max = 0.0f;
            for (int is = 0; is < 16; ++is) {
                float ma = 0.0f;
                for (int i = 0; i < 16; ++i) ma = std::max(ma, std::fabs(src[is * 16 + i]));
                sub_max[is] = ma;
                sb_max = std::max(sb_max, ma);
            }
            const float d_f = sb_max > 0.0f ? (sb_max / (31.0f * 127.0f)) : 0.0f;
            const uint16_t dh = f32_to_f16(d_f);
            const float d = __half2float(__ushort_as_half(dh));
            std::memcpy(bp + 208, &dh, 2);
            for (int is = 0; is < 16; ++is) {
                int sc = (d > 0.0f) ? static_cast<int>(std::lrint(sub_max[is] / (31.0f * d))) : 0;
                sc = std::max(-127, std::min(127, sc));
                if (sc == 0 && sub_max[is] > 0.0f) sc = 1;
                bp[192 + is] = static_cast<uint8_t>(static_cast<int8_t>(sc));
                const float eff = d * static_cast<float>(sc);
                const float inv = eff > 0.0f ? (1.0f / eff) : 0.0f;
                const int n = is >> 3;
                const int q = (is & 7) >> 1;
                const int sub = is & 1;
                for (int k = 0; k < 16; ++k) {
                    const int l = sub * 16 + k;
                    int qv = static_cast<int>(std::lrint(src[is * 16 + k] * inv));
                    qv = std::max(-31, std::min(31, qv));
                    const unsigned u6 = static_cast<unsigned>(qv + 32);
                    uint8_t& qlb = bp[64 * n + ((q & 1) ? 32 : 0) + l];
                    if (q < 2) qlb = static_cast<uint8_t>((qlb & 0xf0u) | (u6 & 0x0fu));
                    else qlb = static_cast<uint8_t>((qlb & 0x0fu) | ((u6 & 0x0fu) << 4));
                    uint8_t& qhb = bp[128 + 32 * n + l];
                    qhb = static_cast<uint8_t>((qhb & ~(0x03u << (2 * q))) | (((u6 >> 4) & 0x03u) << (2 * q)));
                }
            }
        }
    }
    return out;
}

std::vector<int> exact_topk_order(const float* logits, int V, int K) {
    std::vector<int> idx(V);
    std::iota(idx.begin(), idx.end(), 0);
    auto cmp = [logits](int a, int b) {
        if (logits[a] != logits[b]) return logits[a] > logits[b];
        return a < b;
    };
    std::partial_sort(idx.begin(), idx.begin() + K, idx.end(), cmp);
    idx.resize(K);
    return idx;
}

double bench_ms(cudaStream_t s, int warmup, int iters, const std::function<void()>& fn) {
    for (int i = 0; i < warmup; ++i) fn();
    CK(cudaStreamSynchronize(s));
    cudaEvent_t ev0, ev1;
    CK(cudaEventCreate(&ev0));
    CK(cudaEventCreate(&ev1));
    std::vector<float> times(iters);
    for (int i = 0; i < iters; ++i) {
        CK(cudaEventRecord(ev0, s));
        fn();
        CK(cudaEventRecord(ev1, s));
        CK(cudaEventSynchronize(ev1));
        CK(cudaEventElapsedTime(&times[i], ev0, ev1));
    }
    CK(cudaEventDestroy(ev0));
    CK(cudaEventDestroy(ev1));
    std::sort(times.begin(), times.end());
    return times[iters / 2];
}

// ===========================================================================
// PART 1: Exact Q8/Q6/Q4 Bound-and-Recheck LM Head 0-ULP Verification
// ===========================================================================
void test_sharded_head(cudaStream_t s, int ranks) {
    REQUIRE(ranks == 2 || ranks == 4, "TP head test needs two or four visible ranks");
    peer::Word* probe[4]{};
    for (int g = 0; g < ranks; ++g) {
        CK(cudaSetDevice(g));
        CK(cudaMalloc(&probe[g], sizeof(peer::Word)));
    }
    REQUIRE(peer::connect(ranks, probe), "TP head peer mesh");
    for (int g = ranks - 1; g >= 0; --g) {
        CK(cudaSetDevice(g));
        CK(cudaFree(probe[g]));
    }
    constexpr int D = 3072, V = 120832, type = own::kTypeQ6_K;
    std::mt19937 rng(113);
    std::uniform_real_distribution<float> dist(-1.f, 1.f);
    constexpr int rows = own::ShardedHead::kMaxRows;
    static_assert(rows >= 16);
    std::vector<float> tile(256 * D), x(rows * D);
    for (float& v : x) v = dist(rng);
    DevBuf w(own::mmvq_weight_bytes(type, D, V)), input(x.size() * 4), q(own::act_size(D, rows));
    DevBuf reference(rows * V * 4), result(rows * V * 4);
    // Different tiles on each rank. Repeat the tile to force tied winners.
    for (int g = 0; g < ranks; ++g) {
        for (float& v : tile) v = dist(rng);
        const auto packed = pack_weights(type, tile, D, 256);
        for (size_t i = g * w.n / ranks; i < (g + 1) * w.n / ranks; i += packed.size())
            CK(cudaMemcpy(w.as<char>() + i, packed.data(), packed.size(), cudaMemcpyHostToDevice));
    }
    own::ShardedHead head;
    REQUIRE(head.prepare(ranks, w.p, type, D, V, s), "TP head initialization");
    bool rejected = false;
    try {
        head.run(q.p, result.as<float>(), rows + 1, 1, s);
    } catch (const std::logic_error&) { rejected = true; }
    REQUIRE(rejected, "TP head accepted more rows than allocated");
    for (int m = 1; m <= rows; ++m) {
        for (int k : {0, 1, 2}) {
            cudaGraph_t graph{};
            cudaGraphExec_t exec{};
            CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
            head.run(q.p, result.as<float>(), m, k, s);
            CK(cudaStreamEndCapture(s, &graph));
            size_t nodes = 0;
            CK(cudaGraphGetNodes(graph, nullptr, &nodes));
            REQUIRE(nodes == size_t(1 + 2 * ranks), "TP graph M=%d K=%d nodes=%zu", m, k, nodes);
            CK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
            CK(cudaGraphDestroy(graph));
            for (int pass : {0, 1}) {
                // The second replay creates a vocabulary-wide tie and must
                // overwrite every stale score, including the last partial tile.
                if (!pass) input.put(x);
                else CK(cudaMemsetAsync(input.p, 0, input.n, s));
                own::quantize_act(input.as<float>(), q.p, D, m, s);
                // Use separate, short dense calls to catch incorrect second-tile
                // offsets even if the sharded and dense kernels share code.
                for (int row = 0; row < m; row += 8) {
                    own::mmvq(type, w.p, q.as<char>() + row * own::act_size(D, 1),
                               reference.as<float>() + row * V, D, V, std::min(8, m - row), s);
                }
                CK(cudaMemsetAsync(result.p, 0xff, result.n, s));
                CK(cudaGraphLaunch(exec, s));
                CK(cudaStreamSynchronize(s));
                auto ref = reference.get<float>(m * V);
                auto got = result.get<float>(m * V);
                REQUIRE(std::all_of(got.begin(), got.end(), [](float v) { return std::isfinite(v); }),
                        "TP nonfinite sampler input M=%d K=%d pass=%d", m, k, pass);
                if (!k) {
                    REQUIRE(!std::memcmp(ref.data(), got.data(), got.size() * sizeof(float)),
                            "TP dense rows differ M=%d pass=%d", m, pass);
                } else {
                    for (int t = 0; t < m; ++t) {
                        auto a = ref.begin() + t * V, b = got.begin() + t * V;
                        int excluded = -1;
                        for (int i = 0; i < k; ++i) {
                            auto u = std::max_element(a, a + V);
                            REQUIRE(*u == b[u - a], "TP top%d row=%d M=%d pass=%d", i+1, t, m, pass);
                            SamplerConfig config{};
                            config.temperature = 0.f;
                            config.excluded_token = excluded;
                            Sampler sampler(config);
                            REQUIRE(sampler.pick(got.data() + t * V, V, {}) == u - a,
                                    "TP sampler rejected or misranked row=%d M=%d K=%d pass=%d", t, m, k, pass);
                            excluded = int(u - a);
                            *u = std::numeric_limits<float>::lowest();
                        }
                    }
                }
                if (!pass && (m == 1 || m == 4 || m == 8 || m == 16)) {
                    const double base = bench_ms(s, 3, 19, [&] {
                        own::mmvq(type, w.p, q.p, reference.as<float>(), D, V, m, s);
                    });
                    const double tp = bench_ms(s, 3, 19, [&] { CK(cudaGraphLaunch(exec, s)); });
                    std::printf("Q6_K TP head ranks=%d M=%d K=%d dense_ms=%.4f graph_ms=%.4f nodes=%zu\n",
                                ranks, m, k, base, tp, nodes);
                }
            }
            CK(cudaGraphExecDestroy(exec));
        }
    }
    std::printf("  PASS TP full logits and sparse sampler M=1..%d with %d ranks\n", rows, ranks);
}

// Exercise both ring destinations at a prefix, a wrap and a rewind using
// the same executable graph. The reference stages the two matvecs separately.
void test_compact_mla(cudaStream_t s) {
    constexpr int D = 512, H = 2, M = 8;
    std::mt19937 rng(93);
    std::normal_distribution<float> nd(0.f, 0.08f);
    auto values = [&](int n) {
        std::vector<float> v(n);
        for (auto& x : v) x = nd(rng);
        return v;
    };
    const auto w = pack_weights(own::kTypeQ6_K, values(D * (D + 576)), D, D + 576);
    DevBuf weights(w.size()), x(M * D * 4), q8(own::act_size(D, M)), norm(512 * 4), pos(M * 4);
    weights.put(w);
    x.put(values(M * D));
    norm.put(std::vector<float>(512, 1.f));
    const void* kv = weights.as<char>() + own::mmvq_weight_bytes(own::kTypeQ6_K, D, D);
    const auto size = mla_project_scratch_bytes(D, D, 512, D / H, 64, H, M);
    DevBuf refbuf(size), buf(size);
    const auto wk = pack_weights(own::kTypeQ8_0, values(192 * 512 * H), 192, 512 * H);
    DevBuf key(wk.size()), ref_sc(mla_absorb_scratch_bytes(192, M, H)), got_sc(ref_sc.n);
    DevBuf absorbed(M * H * 512 * 4), check(absorbed.n), ids(M * H * 4);
    key.put(wk);
    std::vector<int> index(M * H);
    for (int i = 0; i < M * H; ++i) index[i] = i / M;
    ids.put(index);
    const MlaPerQuery pq{nullptr, ids.as<int>()};
    std::string err;
    KvCache ref, got;
    for (auto* c : {&ref, &got}) {
        REQUIRE(kv_cache_init_hybrid(*c, {true, false}, 512, 512, 64, 16384, 512, kKvQ8, err, 1, 1, 64),
                "compact KV init: %s", err.c_str());
    }
    const auto input = mat_stage(nullptr, x.as<float>(), q8.p, D, M, s);
    CK(cudaStreamSynchronize(s));
    auto project = [&](MlaProjected& pj, int layer, bool compact) {
        mla_project(x.as<float>(), weights.p, 14, norm.as<float>(), weights.p, 14, kv, 14,
                    norm.as<float>(), D, D, 512, D / H, 64, H, M, pos.as<int>(), 1e-6f, 10000.f,
                    compact ? buf.p : refbuf.p, pj, compact ? input : MatIn{}, s, {},
                    compact ? &got : nullptr, layer, pos.as<int>(), compact ? got_sc.p : nullptr);
        mla_absorb(pj.q, key.p, own::kTypeQ8_0, D / H, 192, 512, H, M,
                   compact ? absorbed.as<float>() : check.as<float>(), compact ? got_sc.p : ref_sc.p,
                   s, &pq, pj.nope_q8);
    };
    auto same = [](const void* a, const void* b, int at, int bytes) {
        std::vector<unsigned char> x(bytes), y(bytes);
        CK(cudaMemcpy(x.data(), static_cast<const char*>(a) + at * bytes, bytes, cudaMemcpyDefault));
        CK(cudaMemcpy(y.data(), static_cast<const char*>(b) + at * bytes, bytes, cudaMemcpyDefault));
        return x == y;
    };
    for (int layer : {0, 1}) {
        MlaProjected pj{};
        cudaGraph_t graph{};
        cudaGraphExec_t exec{};
        CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
        project(pj, layer, true);
        CK(cudaStreamEndCapture(s, &graph));
        REQUIRE(pj.appended && pj.nope_q8, "compact append was not selected");
        CK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        CK(cudaGraphDestroy(graph));
        for (int at : {0, 4093, 4089}) {
            std::vector<int> positions(M);
            std::iota(positions.begin(), positions.end(), at);
            pos.put(positions);
            MlaProjected expected{};
            project(expected, layer, false);
            REQUIRE(kv_cache_append(ref, layer, at, expected.kv_cmpr, expected.k_pe, M, err, s),
                    "compact reference append: %s", err.c_str());
            CK(cudaMemsetAsync(got_sc.p, 0xff, got_sc.n, s));
            CK(cudaGraphLaunch(exec, s));
            CK(cudaStreamSynchronize(s));
            REQUIRE(same(expected.q, pj.q, 0, M * D * 4), "compact query mismatch");
            REQUIRE(same(expected.q_pe, pj.q_pe, 0, M * H * 64 * 4), "compact Q RoPE mismatch");
            REQUIRE(same(check.p, absorbed.p, 0, absorbed.n), "compact Q8 absorption mismatch");
            for (int p : positions) {
                int slot = p & (got.cap_of(layer) - 1);
                REQUIRE(same(ref.kv_cmpr[layer], got.kv_cmpr[layer], slot, 544) &&
                        same(ref.k_pe[layer], got.k_pe[layer], slot, 128), "compact ring layer=%d p=%d", layer, p);
                if (!layer) continue;
                REQUIRE(same(ref.host_kv_cmpr[layer], got.host_kv_cmpr[layer], p, 544) &&
                        same(ref.host_k_pe[layer], got.host_k_pe[layer], p, 128), "compact backing p=%d", p);
                if (p < got.dsa_prefix_slots)
                    REQUIRE(same(ref.dsa_prefix_cmpr[layer], got.dsa_prefix_cmpr[layer], p, 544) &&
                            same(ref.dsa_prefix_pe[layer], got.dsa_prefix_pe[layer], p, 128), "compact prefix p=%d", p);
            }
        }
        CK(cudaGraphExecDestroy(exec));
    }
    std::puts("  PASS compact Q6_K projection and byte-exact Q8 SWA/DSA graph append, wrap and rewind");
}

void test_head_screen_parity(cudaStream_t s) {
    std::printf("=== [W11 Test 1] Exact Bound-and-Recheck LM Head (0-ULP parity) ===\n");
    const int D = 3072;
    const int V = 8192; // fast exhaustive matrix with realistic LLM structure + adversarial rows
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 0.025f);

    std::vector<float> wf((size_t) V * D);
    for (auto& v : wf) v = nd(rng);

    // Plant realistic strong winner rows, near-tie rows, and exact-tie rows!
    for (int c = 0; c < D; ++c) {
        wf[100 * D + c] = wf[100 * D + c] * 2.0f; // strong row
        wf[200 * D + c] = wf[100 * D + c];        // exact tie with row 100 (row 100 must win!)
        wf[300 * D + c] = wf[100 * D + c];        // second exact tie (lowest ID = 100!)
        wf[777 * D + c] = 0.0f;                   // all-zero row
    }

    const int wtypes[] = {own::kTypeBF16, own::kTypeQ8_0, own::kTypeQ6_K};
    const char* wnames[] = {"BF16", "Q8_0", "Q6_K"};
    const own::HeadScreenMode modes[] = {own::HeadScreenMode::Q8Row, own::HeadScreenMode::Q6Blk, own::HeadScreenMode::Q4Blk};
    const char* mnames[] = {"Q8Row", "Q6Blk", "Q4Blk"};

    for (int wi = 0; wi < 3; ++wi) {
        const int wtype = wtypes[wi];
        const auto wbytes = pack_weights(wtype, wf, D, V);
        DevBuf dw(wbytes.size());
        dw.put(wbytes);

        for (int mi = 0; mi < 3; ++mi) {
            own::HeadScreenIndex idx;
            std::string err;
            REQUIRE(own::head_screen_build(idx, modes[mi], wtype, dw.p, D, V, /*max_tokens=*/8,
                                           /*cand_cap=*/1024, /*alloc_topk_hist=*/true, s, err),
                    "build failed (%s / %s): %s", wnames[wi], mnames[mi], err.c_str());

            for (int M : {1, 4, 8}) {
                // Build M diverse activations: sharp, medium, flat, outlier-channel, tie-aligned, all-zero, small, negative.
                std::vector<float> hx((size_t) M * D);
                for (int m = 0; m < M; ++m) {
                    float* xm = hx.data() + (size_t) m * D;
                    if (m == 0) {
                        // Sharp: aligned with row 100 (and ties 200, 300)
                        for (int c = 0; c < D; ++c) xm[c] = wf[100 * D + c] * 25.0f + nd(rng) * 0.5f;
                    } else if (m == 1) {
                        // Outlier channels + moderate peak on row 5123
                        for (int c = 0; c < D; ++c) xm[c] = wf[5123 * D + c] * 14.0f + nd(rng);
                        xm[17] = 18.0f;
                        xm[1029] = -22.5f;
                    } else if (m == 2) {
                        // Flat / adversarial overflow: all-zero input (forces Stage 4 fallback -> tie at row 0!)
                        std::fill(xm, xm + D, 0.0f);
                    } else if (m == 3) {
                        // Random diffuse distribution (no planted winner)
                        for (int c = 0; c < D; ++c) xm[c] = nd(rng) * 40.0f;
                    } else if (m == 4) {
                        // Exact tie on row 100/200/300 with negative perturbation
                        for (int c = 0; c < D; ++c) xm[c] = wf[100 * D + c] * 18.0f;
                    } else {
                        // Planted top-K cluster on rows 400..470
                        for (int c = 0; c < D; ++c) {
                            xm[c] = wf[(400 + m) * D + c] * 16.0f + wf[(410 + m) * D + c] * 11.0f + nd(rng);
                        }
                    }
                }

                DevBuf dx((size_t) M * D * 4);
                DevBuf daq(own::act_size(D, M));
                DevBuf dy_ref((size_t) M * V * 4);
                DevBuf dy_scr((size_t) M * V * 4);
                dx.put(hx);

                // Exact reference
                if (wtype == own::kTypeBF16) {
                    own::bf16_gemv_cols(dx.as<float>(), dw.as<uint16_t>(), dy_ref.as<float>(), D, V, M, s);
                } else {
                    own::quantize_act(dx.as<float>(), daq.p, D, M, s);
                    own::mmvq(wtype, dw.p, daq.p, dy_ref.as<float>(), D, V, M, s);
                }

                for (int top_k : {1, 16, 64}) {
                    CK(cudaMemsetAsync(dy_scr.p, 0, (size_t) M * V * 4, s));
                    REQUIRE(own::head_screen_run(idx, wtype == own::kTypeBF16 ? dx.as<float>() : nullptr,
                                                 wtype == own::kTypeBF16 ? nullptr : daq.p,
                                                 dy_scr.as<float>(), M, top_k, s),
                            "head_screen_run failed");
                    CK(cudaStreamSynchronize(s));

                    const auto ref = dy_ref.get<float>((size_t) M * V);
                    const auto scr = dy_scr.get<float>((size_t) M * V);
                    for (int m = 0; m < M; ++m) {
                        const auto ref_top = exact_topk_order(ref.data() + (size_t) m * V, V, top_k);
                        const auto scr_top = exact_topk_order(scr.data() + (size_t) m * V, V, top_k);
                        for (int k = 0; k < top_k; ++k) {
                            REQUIRE(ref_top[k] == scr_top[k],
                                    "%s/%s M=%d tok=%d K=%d rank=%d: id mismatch ref=%d (%.8g) vs scr=%d (%.8g)",
                                    wnames[wi], mnames[mi], M, m, top_k, k,
                                    ref_top[k], ref[(size_t) m * V + ref_top[k]],
                                    scr_top[k], scr[(size_t) m * V + scr_top[k]]);
                            const float rv = ref[(size_t) m * V + ref_top[k]];
                            const float sv = scr[(size_t) m * V + scr_top[k]];
                            REQUIRE(std::memcmp(&rv, &sv, 4) == 0,
                                    "%s/%s M=%d tok=%d K=%d rank=%d row=%d: ULP mismatch ref=%.9g vs scr=%.9g",
                                    wnames[wi], mnames[mi], M, m, top_k, k, ref_top[k], rv, sv);
                        }
                    }
                }
            }

            // CUDA Graph capture + multi-step replay (including normal -> tie -> overflow -> NaN!)
            {
                DevBuf dx(D * 4), daq(own::act_size(D, 1)), dy_ref(V * 4), dy_scr(V * 4);
                cudaGraph_t graph = nullptr;
                cudaGraphExec_t exec = nullptr;
                CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
                if (wtype != own::kTypeBF16) own::quantize_act(dx.as<float>(), daq.p, D, 1, s);
                own::head_screen_run(idx, wtype == own::kTypeBF16 ? dx.as<float>() : nullptr,
                                     wtype == own::kTypeBF16 ? nullptr : daq.p,
                                     dy_scr.as<float>(), 1, 1, s);
                CK(cudaStreamEndCapture(s, &graph));
                CK(cudaGraphInstantiate(&exec, graph, 0));
                CK(cudaGraphDestroy(graph));

                // 32 sequential steps simulating 2-turn decode + tie + zero + NaN
                for (int step = 0; step < 32; ++step) {
                    std::vector<float> hx(D);
                    if (step == 30) {
                        std::fill(hx.begin(), hx.end(), 0.0f); // overflow fallback inside graph!
                    } else if (step == 31) {
                        std::fill(hx.begin(), hx.end(), 1.0f);
                        hx[123] = std::numeric_limits<float>::quiet_NaN(); // NaN fallback inside graph!
                    } else {
                        const int target_row = (step * 251) % V;
                        for (int c = 0; c < D; ++c) hx[c] = wf[(size_t) target_row * D + c] * 18.0f + nd(rng);
                    }
                    dx.put(hx);
                    if (wtype == own::kTypeBF16) {
                        own::bf16_gemv_cols(dx.as<float>(), dw.as<uint16_t>(), dy_ref.as<float>(), D, V, 1, s);
                    } else {
                        own::quantize_act(dx.as<float>(), daq.p, D, 1, s);
                        own::mmvq(wtype, dw.p, daq.p, dy_ref.as<float>(), D, V, 1, s);
                    }
                    CK(cudaGraphLaunch(exec, s));
                    CK(cudaStreamSynchronize(s));
                    const auto ref = dy_ref.get<float>(V);
                    const auto scr = dy_scr.get<float>(V);
                    if (step == 31) {
                        // NaN case: fallback must write exact NaNs matching reference
                        for (int r = 0; r < V; ++r) {
                            REQUIRE(std::isnan(ref[r]) == std::isnan(scr[r]),
                                    "%s/%s graph NaN fallback mismatch at row %d", wnames[wi], mnames[mi], r);
                        }
                    } else {
                        const auto rt = exact_topk_order(ref.data(), V, 1);
                        const auto st = exact_topk_order(scr.data(), V, 1);
                        REQUIRE(rt[0] == st[0] && std::memcmp(&ref[rt[0]], &scr[st[0]], 4) == 0,
                                "%s/%s graph replay step %d mismatch", wnames[wi], mnames[mi], step);
                    }
                }
                CK(cudaGraphExecDestroy(exec));
            }
        }
        std::printf("  PASS %s x {Q8Row, Q6Blk, Q4Blk} x M={1,4,8} x K={1,16,64} + 32-step CUDA Graph (0 ULP)\n",
                    wnames[wi]);
    }
}

// ===========================================================================
// PART 2: Fused Glue & Fused Router 0-ULP Parity
// ===========================================================================
void test_fused_glue_and_router_parity(cudaStream_t s, bool bench) {
    std::printf("=== [W11 Test 2] Fused Glue & Fused Router 512->top16 (0-ULP parity) ===\n");
    std::mt19937 rng(1234);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    const int D = 3072, hc = 4, hc_w = D * hc;
    const float rms_eps = 1e-6f, hc_eps = 1e-5f, mag = 2.0f;

    // 2a. rms_norm_quantize_act (cols = 96, 128, 1024, 1536, 3072, 12288)
    for (int cols : {96, 128, 1024, 1536, 3072, 12288}) {
        for (int M : {1, 4, 8}) {
            std::vector<float> hx((size_t) M * cols), hw(cols);
            for (auto& v : hx) v = nd(rng);
            for (auto& v : hw) v = 0.5f + 0.5f * nd(rng);
            DevBuf dx((size_t) M * cols * 4), dw(cols * 4);
            DevBuf df_ref((size_t) M * cols * 4), df_fus((size_t) M * cols * 4);
            DevBuf dq_ref(own::act_size(cols, M)), dq_fus(own::act_size(cols, M));
            // Include a flushed block and a width with padded scale arrays.
            std::fill_n(hx.begin(), 32, 0.f);
            dx.put(hx); dw.put(hw);
            CK(cudaMemsetAsync(dq_ref.p, 0, dq_ref.n, s));
            CK(cudaMemsetAsync(dq_fus.p, 0, dq_fus.n, s));

            own::rms_norm_block(dx.as<float>(), dw.as<float>(), df_ref.as<float>(), M, cols, rms_eps, s);
            own::quantize_act(df_ref.as<float>(), dq_ref.p, cols, M, s);

            own::rms_norm_quantize_act(dx.as<float>(), dw.as<float>(), df_fus.as<float>(), dq_fus.p, M, cols, rms_eps, s);
            CK(cudaStreamSynchronize(s));

            const auto rf = df_ref.get<float>((size_t) M * cols), ff = df_fus.get<float>((size_t) M * cols);
            const auto rq = dq_ref.get<uint8_t>(own::act_size(cols, M)), fq = dq_fus.get<uint8_t>(own::act_size(cols, M));
            REQUIRE(std::memcmp(rf.data(), ff.data(), rf.size() * 4) == 0, "rms_norm_quantize f32 mismatch cols=%d M=%d", cols, M);
            REQUIRE(std::memcmp(rq.data(), fq.data(), rq.size()) == 0, "rms_norm_quantize q8 mismatch cols=%d M=%d", cols, M);

            // Also test out_f32 == nullptr
            CK(cudaMemsetAsync(dq_fus.p, 0, own::act_size(cols, M), s));
            own::rms_norm_quantize_act(dx.as<float>(), nullptr, nullptr, dq_fus.p, M, cols, rms_eps, s);
            own::rms_norm_block(dx.as<float>(), nullptr, df_ref.as<float>(), M, cols, rms_eps, s);
            own::quantize_act(df_ref.as<float>(), dq_ref.p, cols, M, s);
            CK(cudaStreamSynchronize(s));
            const auto rq2 = dq_ref.get<uint8_t>(own::act_size(cols, M)), fq2 = dq_fus.get<uint8_t>(own::act_size(cols, M));
            REQUIRE(std::memcmp(rq2.data(), fq2.data(), rq2.size()) == 0, "rms_norm_quantize(null out_f32) mismatch");
        }
    }
    std::printf("  PASS rms_norm_quantize_act cols={96,128,1024,1536,3072,12288} x M={1,4,8} (0 ULP)\n");

    // 2b. hc_reduce_rms_quantize_act & hc_post_flat_rms_quantize_act & sigmoid_gate_quantize_act & embed_tokens_dev
    for (int M : {1, 2, 3, 4, 5, 6, 7, 8, 512}) {
        std::vector<float> hx((size_t) M * hc_w), hmix((size_t) M * 2 * hc), hsc(2), hbase(2 * hc), hnw(D);
        for (auto& v : hx) v = nd(rng);
        for (auto& v : hmix) v = nd(rng);
        hsc = {0.3f, 0.7f};
        for (auto& v : hbase) v = 0.1f * nd(rng);
        for (auto& v : hnw) v = 0.8f + 0.2f * nd(rng);

        DevBuf dx((size_t) M * hc_w * 4), dmix((size_t) M * 2 * hc * 4), dsc(8), dbase(2 * hc * 4), dnw(D * 4);
        dx.put(hx); dmix.put(hmix); dsc.put(hsc); dbase.put(hbase); dnw.put(hnw);

        DevBuf dpre((size_t) M * hc * 4), dpost_ref((size_t) M * hc * 4), dpost_fus((size_t) M * hc * 4);
        DevBuf dred_ref((size_t) M * D * 4), dred_fus((size_t) M * D * 4);
        DevBuf dq_ref(own::act_size(D, M)), dq_fus(own::act_size(D, M));

        hc_gates(dmix.as<float>(), dsc.as<float>(), dbase.as<float>(), hc, M, 2 * hc, hc_eps, mag,
                 dpre.as<float>(), dpost_ref.as<float>(), s);
        hc_reduce(dx.as<float>(), dpre.as<float>(), D, hc, M, dred_ref.as<float>(), s);
        own::rms_norm_weighted_wide(dred_ref.as<float>(), dnw.as<float>(), M, D, rms_eps, s);
        own::quantize_act(dred_ref.as<float>(), dq_ref.p, D, M, s);

        own::hc_reduce_rms_quantize_act(dx.as<float>(), dmix.as<float>(), dsc.as<float>(), dbase.as<float>(),
                                        dnw.as<float>(), D, hc, M, 2 * hc, rms_eps, hc_eps, mag,
                                        dpost_fus.as<float>(), dred_fus.as<float>(), dq_fus.p, s);
        CK(cudaStreamSynchronize(s));

        const auto pr = dpost_ref.get<float>((size_t) M * hc), pf = dpost_fus.get<float>((size_t) M * hc);
        const auto rr = dred_ref.get<float>((size_t) M * D), rf = dred_fus.get<float>((size_t) M * D);
        const auto qr = dq_ref.get<uint8_t>(own::act_size(D, M)), qf = dq_fus.get<uint8_t>(own::act_size(D, M));
        REQUIRE(std::memcmp(pr.data(), pf.data(), pr.size() * 4) == 0, "hc_reduce_rms_quantize post mismatch M=%d", M);
        REQUIRE(std::memcmp(rr.data(), rf.data(), rr.size() * 4) == 0, "hc_reduce_rms_quantize reduced mismatch M=%d", M);
        REQUIRE(std::memcmp(qr.data(), qf.data(), qr.size()) == 0, "hc_reduce_rms_quantize q8 mismatch M=%d", M);

        // hc_post_flat_rms_quantize_act
        DevBuf dy((size_t) M * D * 4), dst_ref((size_t) M * hc_w * 4), dst_fus((size_t) M * hc_w * 4);
        DevBuf dnm_ref((size_t) M * hc_w * 4), dnm_fus((size_t) M * hc_w * 4);
        DevBuf dhq_ref(own::act_size(hc_w, M)), dhq_fus(own::act_size(hc_w, M));
        dy.put(rr);

        hc_post(dy.as<float>(), dx.as<float>(), dpost_ref.as<float>(), D, hc, M, dst_ref.as<float>(), s);
        hc_flat_rms(dst_ref.as<float>(), dnm_ref.as<float>(), hc_w, M, rms_eps, s);
        own::quantize_act(dnm_ref.as<float>(), dhq_ref.p, hc_w, M, s);

        own::hc_post_flat_rms_quantize_act(dy.as<float>(), dx.as<float>(), dpost_ref.as<float>(), D, hc, M, rms_eps,
                                           dst_fus.as<float>(), dnm_fus.as<float>(), dhq_fus.p, s);
        CK(cudaStreamSynchronize(s));

        const auto sr = dst_ref.get<float>((size_t) M * hc_w), sf = dst_fus.get<float>((size_t) M * hc_w);
        const auto nr = dnm_ref.get<float>((size_t) M * hc_w), nf = dnm_fus.get<float>((size_t) M * hc_w);
        const auto hqr = dhq_ref.get<uint8_t>(own::act_size(hc_w, M)), hqf = dhq_fus.get<uint8_t>(own::act_size(hc_w, M));
        REQUIRE(std::memcmp(sr.data(), sf.data(), sr.size() * 4) == 0, "hc_post_flat_rms state mismatch M=%d", M);
        REQUIRE(std::memcmp(nr.data(), nf.data(), nr.size() * 4) == 0, "hc_post_flat_rms norm mismatch M=%d", M);
        REQUIRE(std::memcmp(hqr.data(), hqf.data(), hqr.size()) == 0, "hc_post_flat_rms q8 mismatch M=%d", M);

        // Maya and Q3_K mix matrices are F32. Without a GEMM context the
        // matvec still reads the normalized floats alongside the Q8 image.
        // Select distinct columns of each stream so a stale row cannot pass.
        std::vector<float> select(2 * hc * hc_w);
        for (int j = 0; j < 2 * hc; ++j)
            select[j * hc_w + (j % hc) * D + j] = 1.f;
        DevBuf fn(select.size() * sizeof(float)), scratch(hc_scratch_bytes(hc_w, M));
        fn.put(select);
        for (bool fused : {false, true}) {
            CK(cudaMemsetAsync(scratch.p, 0xff, scratch.n, s));
            if (fused)
                hc_pre_fused_norm_q8(dst_ref.as<float>(), fn.p, dsc.as<float>(), dbase.as<float>(),
                                     dnw.as<float>(), D, hc, M, 2 * hc, rms_eps, hc_eps, mag,
                                     scratch.p, dmix.as<float>(), dpre.as<float>(), dpost_fus.as<float>(),
                                     dred_fus.as<float>(), dq_fus.p, s, nullptr, 0);
            else
                hc_pre(dst_ref.as<float>(), fn.p, dsc.as<float>(), dbase.as<float>(), D, hc, M, 2 * hc,
                       rms_eps, hc_eps, mag, scratch.p, dmix.as<float>(), dpre.as<float>(),
                       dpost_fus.as<float>(), dred_fus.as<float>(), s, nullptr, 0);
            CK(cudaStreamSynchronize(s));
            const auto got = dmix.get<float>(M * 2 * hc);
            for (int t = 0; t < M; ++t)
                for (int j = 0; j < 2 * hc; ++j)
                    REQUIRE(got[t * 2 * hc + j] == nr[t * hc_w + (j % hc) * D + j],
                            "decode F32 HC mix mismatch M=%d fused=%d row=%d mix=%d", M, fused, t, j);
        }

        // Dense weights exercise the full float2 reduction, including all
        // eight warp trees. post is intentionally both an input and output.
        for (float& v : select) v = 0.01f * nd(rng);
        fn.put(select);
        auto reference_pre = [&](float* post) {
            hc_pre(dst_ref.as<float>(), fn.p, dsc.as<float>(), dbase.as<float>(), D, hc, M,
                   post ? 2 * hc : hc, rms_eps, hc_eps, mag, scratch.p, dmix.as<float>(),
                   dpre.as<float>(), post, dred_ref.as<float>(), s, nullptr, 0);
            own::rms_norm_weighted_wide(dred_ref.as<float>(), dnw.as<float>(), M, D, rms_eps, s);
            own::quantize_act(dred_ref.as<float>(), dq_ref.p, D, M, s);
        };
        reference_pre(dpost_fus.as<float>());
        CK(cudaStreamSynchronize(s));
        const auto ref_mix = dmix.get<float>(8 * M);
        CK(cudaMemsetAsync(scratch.p, 0xff, scratch.n, s));
        CK(cudaMemsetAsync(dmix.p, 0xff, dmix.n, s));
        REQUIRE(own::hc_transition(dy.as<float>(), dx.as<float>(), dpost_ref.as<float>(), fn.as<float>(),
                                   dsc.as<float>(), dbase.as<float>(), dnw.as<float>(), M, rms_eps, hc_eps,
                                   mag, dst_fus.as<float>(), scratch.as<float>(), dmix.as<float>(),
                                   dred_fus.as<float>(), dq_fus.p, s), "transition unavailable");
        CK(cudaStreamSynchronize(s));
        REQUIRE(dst_fus.get<float>(sr.size()) == sr, "transition state M=%d", M);
        REQUIRE(scratch.get<float>(nr.size()) == nr, "transition norm M=%d", M);
        REQUIRE(dmix.get<float>(8 * M) == ref_mix, "transition mix M=%d", M);
        REQUIRE(dpost_ref.get<float>(4 * M) == dpost_fus.get<float>(4 * M), "transition post M=%d", M);
        REQUIRE(dred_fus.get<float>(D * M) == dred_ref.get<float>(D * M), "transition reduced M=%d", M);
        REQUIRE(dq_fus.get<uint8_t>(dq_ref.n) == dq_ref.get<uint8_t>(dq_ref.n), "transition Q8 M=%d", M);

        // An embedding or Engram result has no preceding post gate.
        // Poison all outputs, including the post buffer used by the next half.
        for (auto* buf : {&scratch, &dmix, &dpost_fus, &dred_fus, &dq_fus})
            CK(cudaMemsetAsync(buf->p, 0xff, buf->n, s));
        REQUIRE(own::hc_transition(nullptr, dst_ref.as<float>(), dpost_fus.as<float>(), fn.as<float>(),
                                   dsc.as<float>(), dbase.as<float>(), dnw.as<float>(), M, rms_eps, hc_eps,
                                   mag, nullptr, scratch.as<float>(), dmix.as<float>(), dred_fus.as<float>(),
                                   dq_fus.p, s), "initial transition unavailable");
        CK(cudaStreamSynchronize(s));
        REQUIRE(dst_ref.get<float>(sr.size()) == sr, "initial state M=%d", M);
        REQUIRE(scratch.get<float>(nr.size()) == nr, "initial norm M=%d", M);
        REQUIRE(dmix.get<float>(8 * M) == ref_mix, "initial mix M=%d", M);
        REQUIRE(dpost_ref.get<float>(4 * M) == dpost_fus.get<float>(4 * M), "initial post M=%d", M);
        REQUIRE(dred_fus.get<float>(D * M) == dred_ref.get<float>(D * M), "initial reduced M=%d", M);
        REQUIRE(dq_fus.get<uint8_t>(dq_ref.n) == dq_ref.get<uint8_t>(dq_ref.n), "initial Q8 M=%d", M);

        reference_pre(nullptr);
        CK(cudaStreamSynchronize(s));
        const auto head_mix = dmix.get<float>(4 * M);
        CK(cudaMemsetAsync(dmix.p, 0xff, dmix.n, s));
        REQUIRE(own::hc_transition(nullptr, dst_ref.as<float>(), nullptr, fn.as<float>(),
                                   dsc.as<float>(), dbase.as<float>(), dnw.as<float>(), M, rms_eps, hc_eps,
                                   0.f, nullptr, scratch.as<float>(), dmix.as<float>(), dred_fus.as<float>(),
                                   dq_fus.p, s), "head transition unavailable");
        CK(cudaStreamSynchronize(s));
        REQUIRE(dmix.get<float>(4 * M) == head_mix, "head mix M=%d", M);
        REQUIRE(dred_fus.get<float>(D * M) == dred_ref.get<float>(D * M), "head reduced M=%d", M);
        REQUIRE(dq_fus.get<uint8_t>(dq_ref.n) == dq_ref.get<uint8_t>(dq_ref.n), "head Q8 M=%d", M);

        if (bench && (M == 1 || M == 4 || M == 8 || M == 512)) {
            for (bool merged : {false, true}) {
                // Same state and phase order. Each replay updates the post gates.
                CK(cudaMemcpyAsync(dpost_fus.p, dpost_ref.p, dpost_ref.n, cudaMemcpyDeviceToDevice, s));
                cudaGraph_t graph{};
                cudaGraphExec_t exec{};
                CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
                if (merged) {
                    REQUIRE(own::hc_transition(dy.as<float>(), dx.as<float>(), dpost_fus.as<float>(), fn.as<float>(),
                                               dsc.as<float>(), dbase.as<float>(), dnw.as<float>(), M,
                                               rms_eps, hc_eps, mag, dst_fus.as<float>(), scratch.as<float>(),
                                               dmix.as<float>(), dred_fus.as<float>(), dq_fus.p, s), "capture");
                } else {
                    own::hc_post_flat_rms_quantize_act(dy.as<float>(), dx.as<float>(), dpost_fus.as<float>(),
                        D, hc, M, rms_eps, dst_fus.as<float>(), scratch.as<float>(),
                        scratch.as<float>() + M * hc_w, s);
                    hc_pre_fused_norm_q8(dst_fus.as<float>(), fn.p, dsc.as<float>(), dbase.as<float>(),
                        dnw.as<float>(), D, hc, M, 2 * hc, rms_eps, hc_eps, mag, scratch.p, dmix.as<float>(),
                        dpre.as<float>(), dpost_fus.as<float>(), dred_fus.as<float>(), dq_fus.p, s, nullptr, 0, true);
                }
                CK(cudaStreamEndCapture(s, &graph));
                size_t count = 0;
                CK(cudaGraphGetNodes(graph, nullptr, &count));
                REQUIRE(count == (merged ? 1 : 3), "transition graph nodes=%zu", count);
                CK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
                CK(cudaGraphDestroy(graph));
                const double ms = bench_ms(s, 5, 31, [&] { CK(cudaGraphLaunch(exec, s)); });
                std::printf("  transition M=%d nodes=%zu median_us=%.3f (warm F32 weights)\n", M, count, ms * 1000);
                CK(cudaGraphExecDestroy(exec));
            }
        }

        // Reference the separate output normalization, with an independent
        // shared expert for the MoE path. Each call overwrites the post gates.
        DevBuf yref(dy.n);
        for (bool with_shared : {false, true}) {
            auto sum = rr;
            if (with_shared)
                for (size_t i = 0; i < sum.size(); ++i) sum[i] += hx[i];
            yref.put(sum);
            own::rms_norm_weighted_wide(yref.as<float>(), dnw.as<float>(), M, D, rms_eps, s);
            hc_post(yref.as<float>(), dx.as<float>(), dpost_ref.as<float>(), D, hc, M, dst_ref.as<float>(), s);
            reference_pre(dpost_fus.as<float>());
            CK(cudaMemsetAsync(scratch.p, 0xff, scratch.n, s));
            REQUIRE(own::hc_transition(dy.as<float>(), dx.as<float>(), dpost_ref.as<float>(), fn.as<float>(),
                                       dsc.as<float>(), dbase.as<float>(), dnw.as<float>(), M, rms_eps, hc_eps,
                                       mag, dst_fus.as<float>(), scratch.as<float>(), dmix.as<float>(),
                                       dred_fus.as<float>(), dq_fus.p, s, dnw.as<float>(),
                                       with_shared ? dx.as<float>() : nullptr), "output transition unavailable");
            CK(cudaStreamSynchronize(s));
            REQUIRE(dst_fus.get<float>(M * hc_w) == dst_ref.get<float>(M * hc_w), "output state M=%d", M);
            REQUIRE(dpost_ref.get<float>(4 * M) == dpost_fus.get<float>(4 * M), "output post M=%d", M);
            REQUIRE(dred_ref.get<float>(M * D) == dred_fus.get<float>(M * D), "output RMS M=%d", M);
            REQUIRE(dq_ref.get<uint8_t>(dq_ref.n) == dq_fus.get<uint8_t>(dq_fus.n), "output Q8 M=%d", M);
        }

        // sigmoid_gate_quantize_act
        const int aw = 2048;
        std::vector<float> hkqv((size_t) M * aw), hgate((size_t) M * aw);
        for (auto& v : hkqv) v = nd(rng);
        for (auto& v : hgate) v = nd(rng);
        DevBuf dk_ref((size_t) M * aw * 4), dk_fus((size_t) M * aw * 4), dg((size_t) M * aw * 4);
        DevBuf dsq_ref(own::act_size(aw, M)), dsq_fus(own::act_size(aw, M));
        dk_ref.put(hkqv); dk_fus.put(hkqv); dg.put(hgate);

        ref_sigmoid_gate_k<<<((long long) M * aw + 255) / 256, 256, 0, s>>>(dk_ref.as<float>(), dg.as<float>(), (long long) M * aw);
        own::quantize_act(dk_ref.as<float>(), dsq_ref.p, aw, M, s);
        own::sigmoid_gate_quantize_act(dk_fus.as<float>(), dg.as<float>(), dsq_fus.p, aw, M, s);
        CK(cudaStreamSynchronize(s));
        const auto kr = dk_ref.get<float>((size_t) M * aw), kf = dk_fus.get<float>((size_t) M * aw);
        const auto sqr = dsq_ref.get<uint8_t>(own::act_size(aw, M)), sqf = dsq_fus.get<uint8_t>(own::act_size(aw, M));
        REQUIRE(std::memcmp(kr.data(), kf.data(), kr.size() * 4) == 0, "sigmoid_gate_quantize f32 mismatch");
        REQUIRE(std::memcmp(sqr.data(), sqf.data(), sqr.size()) == 0, "sigmoid_gate_quantize q8 mismatch");
    }
    std::printf("  PASS hc_reduce_rms_quantize + hc_post_flat_rms_quantize + transition + sigmoid_gate_quantize x M={1..8,512} (0 ULP)\n");

    // 2c. embed_tokens_dev parity (Q8_0, BF16, Q6_K)
    {
        const int Vemb = 64, M = 8;
        std::vector<float> ef((size_t) Vemb * D);
        for (auto& v : ef) v = nd(rng) * 0.1f;
        std::vector<int32_t> toks = {0, 7, 15, 63, 12, 0, 41, 3};
        DevBuf dtoks(M * 4); dtoks.put(toks);
        DevBuf dsc(embed_tokens_scratch_bytes(D, M));
        DevBuf dout_ref((size_t) M * hc_w * 4), dout_dev((size_t) M * hc_w * 4);
        for (int wt : {own::kTypeQ8_0, own::kTypeBF16, own::kTypeQ6_K}) {
            const auto eb = pack_weights(wt, ef, D, Vemb);
            DevBuf demb(eb.size()); demb.put(eb);
            embed_tokens(demb.p, wt, toks.data(), D, hc, M, dout_ref.as<float>(), dsc.p, s);
            embed_tokens_dev(demb.p, wt, dtoks.as<int32_t>(), D, hc, M, dout_dev.as<float>(), s);
            CK(cudaStreamSynchronize(s));
            const auto er = dout_ref.get<float>((size_t) M * hc_w);
            const auto ed = dout_dev.get<float>((size_t) M * hc_w);
            REQUIRE(std::memcmp(er.data(), ed.data(), er.size() * 4) == 0, "embed_tokens_dev mismatch type=%d", wt);
        }
        std::printf("  PASS embed_tokens_dev (Q8_0, BF16, Q6_K) x M=8 (0 ULP)\n");
    }

    // 2d. Fused Router (512 -> top-16 + vram_slot) 0-ULP parity + ties + 50x CUDA Graph replay
    {
        const int E = 512, K = 16;
        std::vector<float> hw((size_t) E * D), hbias(E);
        for (auto& v : hw) v = nd(rng) * 0.05f;
        for (auto& v : hbias) v = nd(rng) * 0.02f;
        // Plant exact tie rows (rows 5, 17, 100, 300 identical + identical bias!)
        for (int c = 0; c < D; ++c) {
            hw[17 * D + c] = hw[5 * D + c];
            hw[100 * D + c] = hw[5 * D + c];
            hw[300 * D + c] = hw[5 * D + c];
        }
        hbias[17] = hbias[100] = hbias[300] = hbias[5];

        std::vector<int32_t> hslot(E);
        for (int e = 0; e < E; ++e) hslot[e] = (e * 37 + 11) % E;

        DevBuf dw((size_t) E * D * 4), dbias(E * 4), dslot(E * 4);
        dw.put(hw); dbias.put(hbias); dslot.put(hslot);
        DevBuf drsc(own::router_fused_scratch_bytes(E, 8));

        for (int M : {1, 2, 4, 8}) {
            std::vector<float> hx((size_t) M * D);
            for (int m = 0; m < M; ++m) {
                for (int c = 0; c < D; ++c) {
                    if (m == 1) hx[m * D + c] = 0.0f; // all-zero -> exact tie across non-biased or equal rows!
                    else if (m == 2) hx[m * D + c] = hw[5 * D + c] * 30.0f; // forces tie rows 5,17,100,300 to top!
                    else hx[m * D + c] = nd(rng);
                }
            }
            DevBuf dx((size_t) M * D * 4); dx.put(hx);
            DevBuf dlg_ref((size_t) M * E * 4), dlg_fus((size_t) M * E * 4);
            DevBuf did_ref((size_t) M * K * 4), did_fus((size_t) M * K * 4);
            DevBuf dwt_ref((size_t) M * K * 4), dwt_fus((size_t) M * K * 4);
            DevBuf dsl_ref((size_t) M * K * 4), dsl_fus((size_t) M * K * 4);

            const float scale = 2.5f;
            ref_f32_matvec_k<<<(unsigned) (E * M), 256, 0, s>>>(dw.as<float>(), dx.as<float>(), dlg_ref.as<float>(), D, E, M);
            own::router_sigmoid(dlg_ref.as<float>(), dbias.as<float>(), did_ref.as<int32_t>(), dwt_ref.as<float>(), E, K, M, scale, s);
            ref_map_slots_k<<<1, 256, 0, s>>>(did_ref.as<int32_t>(), dslot.as<int32_t>(), dsl_ref.as<int32_t>(), M * K, E);

            own::router_gemv_top16_fused(dw.as<float>(), dx.as<float>(), dbias.as<float>(), dslot.as<int32_t>(),
                                         dlg_fus.as<float>(), did_fus.as<int32_t>(), dwt_fus.as<float>(), dsl_fus.as<int32_t>(),
                                         drsc.p, D, E, M, scale, s);
            CK(cudaStreamSynchronize(s));

            const auto lr = dlg_ref.get<float>((size_t) M * E), lf = dlg_fus.get<float>((size_t) M * E);
            const auto ir = did_ref.get<int32_t>((size_t) M * K), ifu = did_fus.get<int32_t>((size_t) M * K);
            const auto wr = dwt_ref.get<float>((size_t) M * K), wf2 = dwt_fus.get<float>((size_t) M * K);
            const auto sr = dsl_ref.get<int32_t>((size_t) M * K), sf2 = dsl_fus.get<int32_t>((size_t) M * K);
            REQUIRE(std::memcmp(lr.data(), lf.data(), lr.size() * 4) == 0, "router logits ULP mismatch M=%d", M);
            REQUIRE(std::memcmp(ir.data(), ifu.data(), ir.size() * 4) == 0, "router ids mismatch M=%d", M);
            REQUIRE(std::memcmp(wr.data(), wf2.data(), wr.size() * 4) == 0, "router weights ULP mismatch M=%d", M);
            REQUIRE(std::memcmp(sr.data(), sf2.data(), sr.size() * 4) == 0, "router vram_slot mismatch M=%d", M);
        }

        // Capture fused router in CUDA Graph and replay 50 times with mutated x AND mutated dynamic vram_slot!
        const int M = 8;
        DevBuf dx((size_t) M * D * 4), dlg_ref((size_t) M * E * 4);
        DevBuf did_ref((size_t) M * K * 4), did_fus((size_t) M * K * 4);
        DevBuf dwt_ref((size_t) M * K * 4), dwt_fus((size_t) M * K * 4);
        DevBuf dsl_ref((size_t) M * K * 4), dsl_fus((size_t) M * K * 4);

        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
        own::router_gemv_top16_fused(dw.as<float>(), dx.as<float>(), dbias.as<float>(), dslot.as<int32_t>(),
                                     nullptr, did_fus.as<int32_t>(), dwt_fus.as<float>(), dsl_fus.as<int32_t>(),
                                     drsc.p, D, E, M, 1.0f, s);
        CK(cudaStreamEndCapture(s, &graph));
        CK(cudaGraphInstantiate(&exec, graph, 0));
        CK(cudaGraphDestroy(graph));

        for (int rep = 0; rep < 50; ++rep) {
            std::vector<float> hx((size_t) M * D);
            for (auto& v : hx) v = nd(rng);
            for (int e = 0; e < E; ++e) hslot[e] = (e * (rep * 2 + 3) + rep) % E; // dynamic W06 slot mutation!
            dx.put(hx);
            dslot.put(hslot);

            ref_f32_matvec_k<<<(unsigned) (E * M), 256, 0, s>>>(dw.as<float>(), dx.as<float>(), dlg_ref.as<float>(), D, E, M);
            own::router_sigmoid(dlg_ref.as<float>(), dbias.as<float>(), did_ref.as<int32_t>(), dwt_ref.as<float>(), E, K, M, 1.0f, s);
            ref_map_slots_k<<<1, 256, 0, s>>>(did_ref.as<int32_t>(), dslot.as<int32_t>(), dsl_ref.as<int32_t>(), M * K, E);
            CK(cudaGraphLaunch(exec, s));
            CK(cudaStreamSynchronize(s));

            const auto ir = did_ref.get<int32_t>((size_t) M * K), ifu = did_fus.get<int32_t>((size_t) M * K);
            const auto wr = dwt_ref.get<float>((size_t) M * K), wf2 = dwt_fus.get<float>((size_t) M * K);
            const auto sr = dsl_ref.get<int32_t>((size_t) M * K), sf2 = dsl_fus.get<int32_t>((size_t) M * K);
            REQUIRE(std::memcmp(ir.data(), ifu.data(), ir.size() * 4) == 0, "router graph replay %d id mismatch", rep);
            REQUIRE(std::memcmp(wr.data(), wf2.data(), wr.size() * 4) == 0, "router graph replay %d weight mismatch", rep);
            REQUIRE(std::memcmp(sr.data(), sf2.data(), sr.size() * 4) == 0, "router graph replay %d slot mismatch", rep);
        }
        CK(cudaGraphExecDestroy(exec));
        // Force all winners to come from a different 64-expert group on
        // each row. Check against the known IDs independently of router_sigmoid,
        // which can itself use the same parallel merge tree.
        std::fill(hw.begin(), hw.end(), 0.f);
        std::vector<float> select(M * D, 0.f);
        for (int t = 0; t < M; ++t) {
            select[t * D + t] = 1.f;
            for (int j = 0; j < K; ++j) hw[(64 * t + 3 * j) * D + t] = 2.f;
        }
        dw.put(hw);
        dx.put(select);
        for (int rows : {1, 8}) {
            own::router_gemv_top16_fused(dw.as<float>(), dx.as<float>(), nullptr, nullptr, nullptr,
                                         did_fus.as<int32_t>(), dwt_fus.as<float>(), nullptr,
                                         drsc.p, D, E, rows, 1.f, s);
            CK(cudaStreamSynchronize(s));
            const auto ids = did_fus.get<int32_t>(rows * K);
            for (int t = 0; t < rows; ++t)
                for (int j = 0; j < K; ++j)
                    REQUIRE(ids[t * K + j] == 64 * t + 3 * j, "router merge lost winner t=%d j=%d", t, j);
        }
        std::printf("  PASS router_gemv_top16_fused x M={1,2,4,8} + ties + 50x CUDA Graph dynamic-slot replay (0 ULP)\n");
    }
}

// ===========================================================================
// PART 3: RTX 3090 (sm_86) Full Hy4.1-Flash Geometry Benchmarks
// ===========================================================================
void bench_w11_sm86(cudaStream_t s) {
    std::printf("\n=== [W11 Bench] RTX 3090 Full Hy4.1-Flash Geometry (D=3072, V=120832, E=512, 42 layers) ===\n");
    const int D = 3072, V = 120832, E = 512, K = 16, hc = 4, hc_w = D * hc, n_blocks = 42, n_moe = 41;
    std::mt19937 rng(777);
    std::normal_distribution<float> nd(0.0f, 0.022f);

    // ---- 3a. Full [120832, 3072] LM Head Benchmark (BF16, Q8_0, Q6_K) ----
    std::vector<float> wf((size_t) V * D);
    for (auto& v : wf) v = nd(rng);

    // Build realistic LLM hidden states (margin ~8..12 logit units like trained Hy4.1-flash).
    std::vector<float> hx8((size_t) 8 * D);
    for (int m = 0; m < 8; ++m) {
        const int win = 1000 + m * 11111;
        const int alt = 2000 + m * 7777;
        for (int c = 0; c < D; ++c) {
            hx8[(size_t) m * D + c] = wf[(size_t) win * D + c] * 18.0f + wf[(size_t) alt * D + c] * 8.0f + nd(rng) * 3.0f;
        }
    }
    DevBuf dx8((size_t) 8 * D * 4), daq8(own::act_size(D, 8)), dlogits((size_t) 8 * V * 4), dlogits_ref((size_t) 8 * V * 4);
    dx8.put(hx8);
    own::quantize_act(dx8.as<float>(), daq8.p, D, 8, s);

    std::printf("\n--- Pillar 1: Exact Bound-and-Recheck LM Head [120832 x 3072] ---\n");
    std::printf("%-6s %-8s %-3s %-5s | %8s %8s %7s | %9s %9s\n",
                "WType", "Screen", "M", "TopK", "Base(ms)", "W11(ms)", "Speedup", "AvgCands", "Fallbacks");
    const int wtypes[] = {own::kTypeBF16, own::kTypeQ8_0, own::kTypeQ6_K};
    const char* wnames[] = {"BF16", "Q8_0", "Q6_K"};
    const own::HeadScreenMode modes[] = {own::HeadScreenMode::Q8Row, own::HeadScreenMode::Q6Blk, own::HeadScreenMode::Q4Blk};
    const char* mnames[] = {"Q8Row", "Q6Blk", "Q4Blk"};

    for (int wi = 0; wi < 3; ++wi) {
        const int wtype = wtypes[wi];
        const auto wbytes = pack_weights(wtype, wf, D, V);
        DevBuf dw(wbytes.size());
        dw.put(wbytes);

        double base_ms[9] = {};
        for (int M : {1, 4, 8}) {
            base_ms[M] = bench_ms(s, 5, 25, [&] {
                if (wtype == own::kTypeBF16) {
                    own::bf16_gemv_cols(dx8.as<float>(), dw.as<uint16_t>(), dlogits_ref.as<float>(), D, V, M, s);
                } else {
                    own::mmvq(wtype, dw.p, daq8.p, dlogits_ref.as<float>(), D, V, M, s);
                }
            });
        }

        for (int mi = 0; mi < 3; ++mi) {
            own::HeadScreenIndex idx;
            std::string err;
            REQUIRE(own::head_screen_build(idx, modes[mi], wtype, dw.p, D, V, 8, 2048, true, s, err),
                    "bench build failed: %s", err.c_str());
            CK(cudaStreamSynchronize(s));

            for (int M : {1, 4, 8}) {
                for (int topk : {1, 40}) {
                    if (M != 1 && topk != 1) continue;
                    // Verify 0-ULP parity on full 120,832 vocab first!
                    if (wtype == own::kTypeBF16)
                        own::bf16_gemv_cols(dx8.as<float>(), dw.as<uint16_t>(), dlogits_ref.as<float>(), D, V, M, s);
                    else
                        own::mmvq(wtype, dw.p, daq8.p, dlogits_ref.as<float>(), D, V, M, s);

                    CK(cudaMemsetAsync(idx.d_stat_calls, 0, sizeof(uint64_t), s));
                    CK(cudaMemsetAsync(idx.d_stat_cands, 0, sizeof(uint64_t), s));
                    CK(cudaMemsetAsync(idx.d_stat_fallbacks, 0, sizeof(uint64_t), s));

                    own::head_screen_run(idx, wtype == own::kTypeBF16 ? dx8.as<float>() : nullptr,
                                         wtype == own::kTypeBF16 ? nullptr : daq8.p,
                                         dlogits.as<float>(), M, topk, s);
                    CK(cudaStreamSynchronize(s));

                    const auto ref = dlogits_ref.get<float>((size_t) M * V);
                    const auto scr = dlogits.get<float>((size_t) M * V);
                    for (int m = 0; m < M; ++m) {
                        const auto rt = exact_topk_order(ref.data() + (size_t) m * V, V, topk);
                        const auto st = exact_topk_order(scr.data() + (size_t) m * V, V, topk);
                        for (int k = 0; k < topk; ++k) {
                            REQUIRE(rt[k] == st[k] && std::memcmp(&ref[(size_t) m * V + rt[k]], &scr[(size_t) m * V + st[k]], 4) == 0,
                                    "FULL 120832 parity fail %s/%s M=%d K=%d!", wnames[wi], mnames[mi], M, topk);
                        }
                    }

                    const auto st_one = own::head_screen_read_stats(idx, s);
                    const double avg_cands = st_one.calls ? (double) st_one.candidates / (double) st_one.calls : 0.0;

                    const double w11_ms = bench_ms(s, 5, 25, [&] {
                        own::head_screen_run(idx, wtype == own::kTypeBF16 ? dx8.as<float>() : nullptr,
                                             wtype == own::kTypeBF16 ? nullptr : daq8.p,
                                             dlogits.as<float>(), M, topk, s);
                    });
                    std::printf("%-6s %-8s %-3d %-5d | %8.3f %8.3f %6.2fx | %9.1f %9llu\n",
                                wnames[wi], mnames[mi], M, topk, base_ms[M], w11_ms, base_ms[M] / w11_ms,
                                avg_cands, (unsigned long long) st_one.fallbacks);
                }
            }
        }
    }

    // ---- 3b. 41-Layer Router Benchmark (Baseline 3-kernel vs Fused 1-kernel, M=1,4,8) ----
    std::printf("\n--- Pillar 2a: 41-Layer Router (3072 -> 512 -> top-16 + vram_slot) ---\n");
    std::printf("%-3s | %10s %10s %8s | %10s\n", "M", "Base41(ms)", "Fused41(ms)", "Speedup", "Saved(ms)");
    {
        // Use 8 distinct 6 MiB router matrices (48 MiB > 6 MiB L2) cycled across 41 layers to prevent L2 caching artifacts!
        const int n_mat = 8;
        std::vector<float> rw((size_t) n_mat * E * D);
        for (auto& v : rw) v = nd(rng);
        std::vector<float> rb(E, 0.01f);
        std::vector<int32_t> rsl(E);
        std::iota(rsl.begin(), rsl.end(), 0);
        DevBuf drw(rw.size() * 4), drb(E * 4), drsl(E * 4);
        drw.put(rw); drb.put(rb); drsl.put(rsl);
        DevBuf drsc(own::router_fused_scratch_bytes(E, 8));
        DevBuf dlg((size_t) 8 * E * 4), did((size_t) 8 * K * 4), dwt((size_t) 8 * K * 4), dsl((size_t) 8 * K * 4);

        for (int M : {1, 4, 8}) {
            const double base41 = bench_ms(s, 3, 15, [&] {
                for (int l = 0; l < n_moe; ++l) {
                    const float* wl = drw.as<float>() + (size_t) (l % n_mat) * E * D;
                    ref_f32_matvec_k<<<(unsigned) (E * M), 256, 0, s>>>(wl, dx8.as<float>(), dlg.as<float>(), D, E, M);
                    own::router_sigmoid(dlg.as<float>(), drb.as<float>(), did.as<int32_t>(), dwt.as<float>(), E, K, M, 1.0f, s);
                    ref_map_slots_k<<<1, 256, 0, s>>>(did.as<int32_t>(), drsl.as<int32_t>(), dsl.as<int32_t>(), M * K, E);
                }
            });
            const double fused41 = bench_ms(s, 3, 15, [&] {
                for (int l = 0; l < n_moe; ++l) {
                    const float* wl = drw.as<float>() + (size_t) (l % n_mat) * E * D;
                    own::router_gemv_top16_fused(wl, dx8.as<float>(), drb.as<float>(), drsl.as<int32_t>(),
                                                 nullptr, did.as<int32_t>(), dwt.as<float>(), dsl.as<int32_t>(),
                                                 drsc.p, D, E, M, 1.0f, s);
                }
            });
            std::printf("%-3d | %10.3f %10.3f %7.2fx | %+10.3f\n", M, base41, fused41, base41 / fused41, base41 - fused41);
        }
    }

    // ---- 3c. 42-Layer Glue + Multi-Bucket Persistent CUDA Graph Benchmark (M=1,4,8) ----
    std::printf("\n--- Pillar 2b & Pillar 3: 42-Layer Glue + Persistent Multi-Bucket CUDA Graphs ---\n");
    std::printf("%-3s | %12s %12s %12s | %11s %11s\n",
                "M", "Unfused(ms)", "FusedEag(ms)", "FusedGrf(ms)", "GlueSave", "TotalSave");
    {
        DevBuf dstate((size_t) 8 * hc_w * 4), dnext((size_t) 8 * hc_w * 4), dnorm((size_t) 8 * hc_w * 4);
        DevBuf dmix((size_t) 8 * 2 * hc * 4), dsc(8), dbase(2 * hc * 4), dpre((size_t) 8 * hc * 4), dpost((size_t) 8 * hc * 4);
        DevBuf dred((size_t) 8 * D * 4), dnw(D * 4), dq_hc(own::act_size(hc_w, 8)), dq_d(own::act_size(D, 8));
        DevBuf dq_r((size_t) 8 * 1536 * 4), dqn(1536 * 4), dq_rq(own::act_size(1536, 8));
        DevBuf dkqv((size_t) 8 * 2048 * 4), dgate((size_t) 8 * 2048 * 4), dq_kqv(own::act_size(2048, 8));
        DevBuf dik((size_t) 8 * 128 * 4), dikn(128 * 4), dq_ik(own::act_size(128, 8));

        // Populate non-zero realistic inputs
        std::vector<float> ones(D, 1.0f);
        dnw.put(ones);
        std::vector<float> scv = {0.5f, 0.5f};
        dsc.put(scv);

        // Multi-bucket persistent graph array for M={1,4,8}
        cudaGraphExec_t bucket[9] = {};

        for (int M : {1, 4, 8}) {
            auto run_unfused = [&] {
                for (int il = 0; il < n_blocks; ++il) {
                    // Attn pre + norm + q8
                    hc_flat_rms(dstate.as<float>(), dnorm.as<float>(), hc_w, M, 1e-6f, s);
                    own::quantize_act(dnorm.as<float>(), dq_hc.p, hc_w, M, s);
                    hc_gates(dmix.as<float>(), dsc.as<float>(), dbase.as<float>(), hc, M, 2 * hc, 1e-5f, 2.f,
                             dpre.as<float>(), dpost.as<float>(), s);
                    hc_reduce(dstate.as<float>(), dpre.as<float>(), D, hc, M, dred.as<float>(), s);
                    own::rms_norm_weighted_wide(dred.as<float>(), dnw.as<float>(), M, D, 1e-6f, s);
                    own::quantize_act(dred.as<float>(), dq_d.p, D, M, s);
                    // mla_project q_resid norm + q8
                    own::rms_norm_weighted_wide(dq_r.as<float>(), dqn.as<float>(), M, 1536, 1e-6f, s);
                    own::quantize_act(dq_r.as<float>(), dq_rq.p, 1536, M, s);
                    // indexer ik norm + q8 (21 sparse layers)
                    if ((il & 1) == 1) {
                        own::rms_norm_weighted_wide(dik.as<float>(), dikn.as<float>(), M, 128, 1e-6f, s);
                        own::quantize_act(dik.as<float>(), dq_ik.p, 128, M, s);
                    }
                    // mla_output sigmoid_gate + q8
                    ref_sigmoid_gate_k<<<((long long) M * 2048 + 255) / 256, 256, 0, s>>>(dkqv.as<float>(), dgate.as<float>(), (long long) M * 2048);
                    own::quantize_act(dkqv.as<float>(), dq_kqv.p, 2048, M, s);
                    // Attn hc_post
                    hc_post(dred.as<float>(), dstate.as<float>(), dpost.as<float>(), D, hc, M, dnext.as<float>(), s);
                    // FFN pre + norm + q8
                    hc_flat_rms(dnext.as<float>(), dnorm.as<float>(), hc_w, M, 1e-6f, s);
                    own::quantize_act(dnorm.as<float>(), dq_hc.p, hc_w, M, s);
                    hc_gates(dmix.as<float>(), dsc.as<float>(), dbase.as<float>(), hc, M, 2 * hc, 1e-5f, 2.f,
                             dpre.as<float>(), dpost.as<float>(), s);
                    hc_reduce(dnext.as<float>(), dpre.as<float>(), D, hc, M, dred.as<float>(), s);
                    own::rms_norm_weighted_wide(dred.as<float>(), dnw.as<float>(), M, D, 1e-6f, s);
                    own::quantize_act(dred.as<float>(), dq_d.p, D, M, s);
                    // FFN hc_post
                    hc_post(dred.as<float>(), dnext.as<float>(), dpost.as<float>(), D, hc, M, dstate.as<float>(), s);
                }
            };

            auto run_fused = [&] {
                bool staged = false;
                for (int il = 0; il < n_blocks; ++il) {
                    if (!staged) own::rms_norm_quantize_act(dstate.as<float>(), nullptr, nullptr, dq_hc.p, M, hc_w, 1e-6f, s);
                    own::hc_reduce_rms_quantize_act(dstate.as<float>(), dmix.as<float>(), dsc.as<float>(), dbase.as<float>(),
                                                    dnw.as<float>(), D, hc, M, 2 * hc, 1e-6f, 1e-5f, 2.f,
                                                    dpost.as<float>(), dred.as<float>(), dq_d.p, s);
                    own::rms_norm_quantize_act(dq_r.as<float>(), dqn.as<float>(), dq_r.as<float>(), dq_rq.p, M, 1536, 1e-6f, s);
                    if ((il & 1) == 1) {
                        own::rms_norm_quantize_act(dik.as<float>(), dikn.as<float>(), nullptr, dq_ik.p, M, 128, 1e-6f, s);
                    }
                    own::sigmoid_gate_quantize_act(dkqv.as<float>(), dgate.as<float>(), dq_kqv.p, 2048, M, s);
                    own::hc_post_flat_rms_quantize_act(dred.as<float>(), dstate.as<float>(), dpost.as<float>(),
                                                       D, hc, M, 1e-6f, dnext.as<float>(), nullptr, dq_hc.p, s);
                    own::hc_reduce_rms_quantize_act(dnext.as<float>(), dmix.as<float>(), dsc.as<float>(), dbase.as<float>(),
                                                    dnw.as<float>(), D, hc, M, 2 * hc, 1e-6f, 1e-5f, 2.f,
                                                    dpost.as<float>(), dred.as<float>(), dq_d.p, s);
                    const bool is_engram_next = (il + 1 == 1 || il + 1 == 11 || il + 1 == 21 || il + 1 == 31);
                    if (il + 1 < n_blocks && !is_engram_next) {
                        own::hc_post_flat_rms_quantize_act(dred.as<float>(), dnext.as<float>(), dpost.as<float>(),
                                                           D, hc, M, 1e-6f, dstate.as<float>(), nullptr, dq_hc.p, s);
                        staged = true;
                    } else {
                        hc_post(dred.as<float>(), dnext.as<float>(), dpost.as<float>(), D, hc, M, dstate.as<float>(), s);
                        staged = false;
                    }
                }
            };

            // Warm and capture bucket[M]
            run_fused();
            CK(cudaStreamSynchronize(s));
            cudaGraph_t g = nullptr;
            CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
            run_fused();
            CK(cudaStreamEndCapture(s, &g));
            size_t nodes = 0;
            CK(cudaGraphGetNodes(g, nullptr, &nodes));
            CK(cudaGraphInstantiate(&bucket[M], g, 0));
            CK(cudaGraphDestroy(g));

            const double t_unfused = bench_ms(s, 3, 20, run_unfused);
            const double t_fused_eager = bench_ms(s, 3, 20, run_fused);
            const double t_fused_graph = bench_ms(s, 3, 20, [&] { CK(cudaGraphLaunch(bucket[M], s)); });

            std::printf("%-3d | %12.3f %12.3f %12.3f | %+10.3fms %+10.3fms (nodes=%zu)\n",
                        M, t_unfused, t_fused_eager, t_fused_graph,
                        t_unfused - t_fused_eager, t_unfused - t_fused_graph, nodes);
        }

        // Verify zero-recapture interleaved multi-bucket replay: M=1 -> M=4 -> M=8 -> M=1 -> M=4 -> M=8
        for (int round = 0; round < 5; ++round) {
            for (int M : {1, 4, 8}) {
                CK(cudaGraphLaunch(bucket[M], s));
            }
        }
        CK(cudaStreamSynchronize(s));
        for (int M : {1, 4, 8}) CK(cudaGraphExecDestroy(bucket[M]));
        std::printf("  PASS interleaved multi-bucket CUDA Graph replay (M=1->4->8 x 5 rounds, 0 recaptures)\n");
    }
}

}  // namespace

int main(int argc, char** argv) {
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count == 0) return 77;
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, 0));
    std::printf("W11 test/bench on %s (sm_%d%d, %d SMs, %.1f GiB)\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                (double) prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0));

    cudaStream_t stream = nullptr;
    CK(cudaStreamCreate(&stream));

    bool do_bench = true;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--no-bench") == 0) do_bench = false;
    }

    if (const char* v = std::getenv("STRATA_HY41_COMPACT_MLA"); v && std::atoi(v))
        test_compact_mla(stream);
    if (own::ShardedHead::mode() == 1) test_sharded_head(stream, dev_count);
    test_head_screen_parity(stream);
    test_fused_glue_and_router_parity(stream, do_bench);
    if (do_bench) bench_w11_sm86(stream);

    CK(cudaStreamDestroy(stream));
    std::printf("\nALL W11 CHECKS PASSED.\n");
    return 0;
}
