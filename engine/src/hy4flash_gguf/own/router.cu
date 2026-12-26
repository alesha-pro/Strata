// Hy4-Flash router: sigmoid gate + selection bias, top-16, plus fused multi-token
// F32 GEMV + Sigmoid + 8-Warp Parallel Tree-Bitonic Top-16 + Normalization + vram_slot lookup.
// Clean-room MIT implementation, from the model's definition (see own.hpp).
#include "strata/hy4flash_gguf/own.hpp"

#include <cuda_runtime.h>

#include <climits>
#include <cstdlib>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace strata::hy4_flash::own {
namespace {

#include "../gpu_pick.cuh"

constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;
constexpr int kTopK = 16;
constexpr int kMaxExperts = 4096;
constexpr int kMaxFusedTok = 8;

struct Cand {
    float v;
    int i;
};

/// a beats b: larger value, or an equal value at the lower index.
__device__ __forceinline__ bool better(const Cand& a, const Cand& b) {
    return a.v > b.v || (a.v == b.v && a.i < b.i);
}

__device__ __forceinline__ float warp_sum_f32(float v) {
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m, 32);
    return v;
}

/// Uniform-mask compare-exchange across the warp (all 32 lanes execute __shfl_xor_sync).
__device__ __forceinline__ Cand bitonic_cmp_swap(Cand c, int lane, int dist, bool want_desc) {
    Cand other;
    other.v = __shfl_xor_sync(0xffffffffu, c.v, dist, 32);
    other.i = __shfl_xor_sync(0xffffffffu, c.i, dist, 32);
    const bool upper = (lane & dist) != 0;
    const bool keep_better = want_desc ? !upper : upper;
    if (keep_better ? better(other, c) : better(c, other)) c = other;
    return c;
}

/// Sort all 32 lanes of a warp descending (`desc == true`) or ascending (`desc == false`).
__device__ __forceinline__ void warp_bitonic_sort32(Cand& c, int lane, bool desc) {
#pragma unroll
    for (int k = 2; k <= 32; k <<= 1) {
        const bool d = ((lane & k) == 0) ? desc : !desc;
#pragma unroll
        for (int j = k >> 1; j > 0; j >>= 1) {
            c = bitonic_cmp_swap(c, lane, j, d);
        }
    }
}

/// Merge descending lanes 0..15 with ascending lanes 16..31 -> exact top-16 descending in lanes 0..15.
__device__ __forceinline__ void warp_bitonic_merge32_desc(Cand& c, int lane) {
#pragma unroll
    for (int j = 16; j > 0; j >>= 1) {
        c = bitonic_cmp_swap(c, lane, j, true);
    }
}

__device__ __forceinline__ float ld_cg_f32(const float* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    float v;
    asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(p));
    return v;
#else
    return *reinterpret_cast<const volatile float*>(p);
#endif
}

/// 256-thread (8-warp) parallel tree-bitonic exact top-16 + normalization + optional vram_slot lookup.
/// - Zero serial top-k passes (only 3 __syncthreads across 8->4->2->1 tree reduction).
/// - Exact lowest-ID tie-break and exact serial 0..15 probability sum order (0-ULP identical to router_kernel).
/// - Supports 16 <= n_expert <= 4096 (single chunk, zero loop for n_expert == 512).
__device__ __forceinline__ void block_tree_top16(
    const float* logits_or_rank, const float* bias_or_null, const float* prob_or_null,
    bool use_cg, int n_expert, float scale,
    int32_t* __restrict__ ids_row, float* __restrict__ weights_row,
    const int32_t* __restrict__ slot_of, int32_t* __restrict__ slots_row,
    Cand sh_top[kWarps][kTopK]) {
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;

    auto load_cand = [&](int e) -> Cand {
        if (e >= n_expert) return Cand{-INFINITY, 0x7fffffff};
        float r;
        if (prob_or_null != nullptr) {
            r = use_cg ? ld_cg_f32(logits_or_rank + e) : __ldg(logits_or_rank + e);
        } else {
            const float lg = use_cg ? ld_cg_f32(logits_or_rank + e) : __ldg(logits_or_rank + e);
            const float p = 1.0f / (1.0f + expf(-lg));
            r = p + (bias_or_null != nullptr ? __ldg(bias_or_null + e) : 0.0f);
        }
        return Cand{r, e};
    };

    // First 512 elements: 8 warps in parallel, 64 elements per warp (2 per lane).
    Cand lo = load_cand(warp * 64 + lane);
    Cand hi = load_cand(warp * 64 + 32 + lane);
    warp_bitonic_sort32(lo, lane, /*desc=*/true);
    warp_bitonic_sort32(hi, lane, /*desc=*/false);
    if (better(hi, lo)) lo = hi;
    warp_bitonic_merge32_desc(lo, lane);

    // Extra 512-expert chunks when n_expert > 512 (skipped completely for n_expert == 512).
    for (int base = 512; base < n_expert; base += 512) {
        Cand a = load_cand(base + warp * 64 + lane);
        Cand b = load_cand(base + warp * 64 + 32 + lane);
        warp_bitonic_sort32(a, lane, /*desc=*/true);
        warp_bitonic_sort32(b, lane, /*desc=*/false);
        if (better(b, a)) a = b;
        warp_bitonic_merge32_desc(a, lane);
        Cand rev;
        rev.v = __shfl_sync(0xffffffffu, a.v, 31 - lane);
        rev.i = __shfl_sync(0xffffffffu, a.i, 31 - lane);
        if (lane >= 16) lo = rev;
        warp_bitonic_merge32_desc(lo, lane);
    }

    if (lane < kTopK) sh_top[warp][lane] = lo;
    __syncthreads();

    // Each warp writes its own left input. Compacting into consecutive rows
    // here could overwrite another warp's input before that warp loads it.
#pragma unroll
    for (int stride = 1; stride < kWarps / 2; stride *= 2) {
        const int left = 2 * stride * warp;
        if (left < kWarps) {
            Cand c = lane < 16 ? sh_top[left][lane] : sh_top[left + stride][31 - lane];
            warp_bitonic_merge32_desc(c, lane);
            if (lane < kTopK) sh_top[left][lane] = c;
        }
        __syncthreads();
    }

    if (warp == 0) {
        Cand c = (lane < 16) ? sh_top[0][lane] : sh_top[kWarps / 2][31 - lane];
        warp_bitonic_merge32_desc(c, lane);

        float my_p = 0.0f;
        if (lane < kTopK && c.i < n_expert) {
            if (prob_or_null != nullptr) {
                my_p = use_cg ? ld_cg_f32(prob_or_null + c.i) : __ldg(prob_or_null + c.i);
            } else {
                const float lg = use_cg ? ld_cg_f32(logits_or_rank + c.i) : __ldg(logits_or_rank + c.i);
                my_p = 1.0f / (1.0f + expf(-lg));
            }
        }
        float sum = 0.0f;
#pragma unroll
        for (int r = 0; r < kTopK; ++r) {
            sum += __shfl_sync(0xffffffffu, my_p, r);
        }
        const float denom = fmaxf(sum, 6.103515625e-5f);
        const float s = (scale != 0.0f) ? scale : 1.0f;
        if (lane < kTopK) {
            const int id = c.i;
            ids_row[lane] = id;
            weights_row[lane] = my_p / denom * s;
            if (slot_of != nullptr && slots_row != nullptr) {
                slots_row[lane] = (id >= 0 && id < n_expert) ? __ldg(slot_of + id) : 0;
            }
        }
    }
}

/// Baseline router kernel (preserved byte-identical when fused router is off).
__global__ void __launch_bounds__(kThreads)
    router_kernel(const float* logits, const float* bias, int* ids, float* weights, int n_expert, float scale) {
    extern __shared__ float smem[];
    float* rank = smem;
    float* prob = smem + n_expert;
    __shared__ Cand warp_best[kWarps];
    __shared__ int chosen[kTopK];

    const int row = blockIdx.x;
    const float* lg = logits + (long long) row * n_expert;
    for (int e = threadIdx.x; e < n_expert; e += kThreads) {
        const float p = 1.0f / (1.0f + expf(-lg[e]));
        prob[e] = p;
        rank[e] = p + (bias != nullptr ? bias[e] : 0.0f);
    }
    __syncthreads();

    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    for (int r = 0; r < kTopK; ++r) {
        Cand best{-INFINITY, 0x7fffffff};
        for (int e = threadIdx.x; e < n_expert; e += kThreads) {
            const Cand c{rank[e], e};
            if (better(c, best)) best = c;
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            Cand other;
            other.v = __shfl_xor_sync(0xffffffffu, best.v, o, 32);
            other.i = __shfl_xor_sync(0xffffffffu, best.i, o, 32);
            if (better(other, best)) best = other;
        }
        if (lane == 0) warp_best[warp] = best;
        __syncthreads();
        if (threadIdx.x == 0) {
            Cand b = warp_best[0];
            for (int w = 1; w < kWarps; ++w)
                if (better(warp_best[w], b)) b = warp_best[w];
            // NaNs never win a comparison. When no usable rank remains,
            // neither the reduction sentinel nor a masked -inf can be used
            // as the next id. Pick the first unused id (k <= n_expert).
            // Keep the original probabilities so a NaN is still observable.
            if (static_cast<unsigned>(b.i) >= static_cast<unsigned>(n_expert) || b.v == -INFINITY) {
                unsigned mask = 0;
                for (int j = 0; j < r; ++j)
                    if (chosen[j] < kTopK) mask |= 1u << chosen[j];
                b.i = __ffs(~mask) - 1;
            }
            chosen[r] = b.i;
            rank[b.i] = -INFINITY;
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        float sum = 0.0f;
        for (int r = 0; r < kTopK; ++r) sum += prob[chosen[r]];
        const float denom = fmaxf(sum, 6.103515625e-5f);
        const float s = scale != 0.0f ? scale : 1.0f;
        for (int r = 0; r < kTopK; ++r) {
            ids[(long long) row * kTopK + r] = chosen[r];
            weights[(long long) row * kTopK + r] = prob[chosen[r]] / denom * s;
        }
    }
}

/// Fast 8-warp parallel tree-bitonic router kernel (1 block per token, fuses sigmoid + bias + top-16 + norm + slots).
__global__ void __launch_bounds__(kThreads) router_tree_bitonic_slots_k(
    const float* __restrict__ logits, const float* __restrict__ bias, const int32_t* __restrict__ slot_of,
    int32_t* __restrict__ ids, float* __restrict__ weights, int32_t* __restrict__ slots,
    int n_expert, float scale) {
    __shared__ Cand sh_top[kWarps][kTopK];
    const int row = static_cast<int>(blockIdx.x);
    block_tree_top16(logits + static_cast<long long>(row) * n_expert, bias, nullptr, /*use_cg=*/false,
                     n_expert, scale,
                     ids + static_cast<long long>(row) * kTopK,
                     weights + static_cast<long long>(row) * kTopK,
                     slot_of, slots ? (slots + static_cast<long long>(row) * kTopK) : nullptr,
                     sh_top);
}

/// Single-launch fused M=1 router (GEMV + sigmoid + bias + 8-warp tree-bitonic top-16 + norm + vram_slot).
/// 100% occupancy (grid = n_expert), exact float2 accumulation order (0-ULP identical to f32_matvec_k).
__global__ void __launch_bounds__(kThreads) router_gemv_top16_fused_1tok_k(
    const float* __restrict__ w, const float* __restrict__ x, const float* __restrict__ bias,
    const int32_t* __restrict__ slot_of,
    float* __restrict__ logits_out, int32_t* __restrict__ ids_out, float* __restrict__ weights_out,
    int32_t* __restrict__ slots_out,
    int* __restrict__ done_cnt, float* __restrict__ s_rank, float* __restrict__ s_prob,
    int n_in, int n_expert, float scale) {
    const int o = static_cast<int>(blockIdx.x);
    if (o >= n_expert) return;

    const float* wr = w + static_cast<long long>(o) * n_in;
    float acc = 0.0f;
    const bool vec = ((n_in & 1) == 0) && ((reinterpret_cast<std::uintptr_t>(wr) & 7u) == 0) &&
                     ((reinterpret_cast<std::uintptr_t>(x) & 7u) == 0);
    if (vec) {
        const float2* w2 = reinterpret_cast<const float2*>(wr);
        const float2* x2 = reinterpret_cast<const float2*>(x);
        const int half_in = n_in >> 1;
        for (int i = static_cast<int>(threadIdx.x); i < half_in; i += kThreads) {
            const float2 a = __ldg(w2 + i);
            const float2 b = __ldg(x2 + i);
            acc += a.x * b.x;
            acc += a.y * b.y;
        }
    } else {
        for (int i = static_cast<int>(threadIdx.x); i < n_in; i += kThreads) {
            acc += __ldg(wr + i) * __ldg(x + i);
        }
    }

    __shared__ float part[kWarps];
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    acc = warp_sum_f32(acc);
    if (lane == 0) part[warp] = acc;
    __syncthreads();

    __shared__ int is_last;
    if (threadIdx.x < 32) {
        float v = (threadIdx.x < kWarps) ? part[threadIdx.x] : 0.0f;
        v = warp_sum_f32(v);
        if (threadIdx.x == 0) {
            if (logits_out != nullptr) logits_out[o] = v;
            const float p = 1.0f / (1.0f + expf(-v));
            const float bo = (bias != nullptr) ? __ldg(bias + o) : 0.0f;
            s_prob[o] = p;
            s_rank[o] = p + bo;
            __threadfence();
            is_last = (atomicAdd(done_cnt, 1) == n_expert - 1) ? 1 : 0;
        }
    }
    __syncthreads();

    if (!is_last) return;
    if (threadIdx.x == 0) *done_cnt = 0;

    __shared__ Cand sh_top[kWarps][kTopK];
    block_tree_top16(s_rank, nullptr, s_prob, /*use_cg=*/true, n_expert, scale,
                     ids_out, weights_out, slot_of, slots_out, sh_top);
}

/// Multi-token weight-reusing F32 GEMV for M=2..8 (reads weight matrix ONCE across all M tokens,
/// exact float2 reduction order, zero __threadfence, full occupancy; followed by parallel M-block tree-bitonic).
template <int NC>
__global__ void __launch_bounds__(kThreads) router_gemv_multi_k(
    const float* __restrict__ w, const float* __restrict__ x, float* __restrict__ y,
    int n_in, int n_out, int n_tok) {
    const int o = static_cast<int>(blockIdx.x);
    if (o >= n_out) return;

    const float* wr = w + static_cast<long long>(o) * n_in;
    float acc[NC];
#pragma unroll
    for (int j = 0; j < NC; ++j) acc[j] = 0.0f;

    const bool vec = ((n_in & 1) == 0) && ((reinterpret_cast<std::uintptr_t>(wr) & 7u) == 0) &&
                     ((reinterpret_cast<std::uintptr_t>(x) & 7u) == 0);
    if (vec) {
        const float2* w2 = reinterpret_cast<const float2*>(wr);
        const int half_in = n_in >> 1;
        for (int i = static_cast<int>(threadIdx.x); i < half_in; i += kThreads) {
            const float2 a = __ldg(w2 + i);
#pragma unroll
            for (int j = 0; j < NC; ++j) {
                if (j < n_tok) {
                    const float2 b = __ldg(reinterpret_cast<const float2*>(x + static_cast<long long>(j) * n_in) + i);
                    acc[j] += a.x * b.x;
                    acc[j] += a.y * b.y;
                }
            }
        }
    } else {
        for (int i = static_cast<int>(threadIdx.x); i < n_in; i += kThreads) {
            const float a = __ldg(wr + i);
#pragma unroll
            for (int j = 0; j < NC; ++j) {
                if (j < n_tok) acc[j] += a * __ldg(x + static_cast<long long>(j) * n_in + i);
            }
        }
    }

    __shared__ float part[NC][kWarps];
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
#pragma unroll
    for (int j = 0; j < NC; ++j) {
        if (j < n_tok) {
            const float ws = warp_sum_f32(acc[j]);
            if (lane == 0) part[j][warp] = ws;
        }
    }
    __syncthreads();

    if (threadIdx.x < 32) {
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            if (j < n_tok) {
                float v = (threadIdx.x < kWarps) ? part[j][threadIdx.x] : 0.0f;
                v = warp_sum_f32(v);
                if (threadIdx.x == 0) y[static_cast<long long>(j) * n_out + o] = v;
            }
        }
    }
}

}  // namespace

bool router_sigmoid_supported(int n_expert, int k) { return k == kTopK && n_expert >= k && n_expert <= kMaxExperts; }

void router_sigmoid(const float* logits, const float* bias, std::int32_t* ids, float* weights, int n_expert, int k,
                    int n_tok, float scale, void* stream) {
    if (logits == nullptr || ids == nullptr || weights == nullptr || stream == nullptr || n_tok <= 0 ||
        !router_sigmoid_supported(n_expert, k))
        throw std::invalid_argument("router_sigmoid: a stream, non-null buffers, k == 16 and 16 <= n_expert <= 4096");
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    if (fused_router_enabled()) {
        router_tree_bitonic_slots_k<<<static_cast<unsigned>(n_tok), kThreads, 0, s>>>(
            logits, bias, nullptr, ids, weights, nullptr, n_expert, scale);
    } else {
        const std::size_t smem = static_cast<std::size_t>(2 * n_expert) * sizeof(float);
        router_kernel<<<static_cast<unsigned>(n_tok), kThreads, smem, s>>>(logits, bias, ids, weights, n_expert, scale);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("router_sigmoid: ") + cudaGetErrorString(e));
}

std::size_t router_fused_scratch_bytes(int n_expert, int max_tok) {
    if (n_expert < 1 || max_tok < 1) return 0;
    // 16 bytes for self-resetting atomic counter + rank/logits[max_tok * n_expert] + prob[max_tok * n_expert]
    return 16u + 2u * static_cast<std::size_t>(max_tok) * static_cast<std::size_t>(n_expert) * sizeof(float);
}

void router_gemv_top16_fused(const float* w, const float* x, const float* bias, const std::int32_t* slot_of,
                             float* logits_out, std::int32_t* ids_out, float* weights_out, std::int32_t* slots_out,
                             void* scratch, int n_in, int n_expert, int n_tok, float scale, void* stream) {
    if (w == nullptr || x == nullptr || ids_out == nullptr || weights_out == nullptr || scratch == nullptr ||
        stream == nullptr || n_in < 1 || n_tok < 1 || n_tok > kMaxFusedTok ||
        !router_sigmoid_supported(n_expert, kTopK)) {
        throw std::invalid_argument("router_gemv_top16_fused: invalid arguments");
    }
    char* base = static_cast<char*>(scratch);
    int* done_cnt = reinterpret_cast<int*>(base);
    float* s_rank = reinterpret_cast<float*>(base + 16);
    float* s_prob = s_rank + static_cast<std::size_t>(n_tok) * n_expert;

    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    const unsigned grid = static_cast<unsigned>(n_expert);
    static const bool tile=[] {
        const char* flag=std::getenv("STRATA_HY41_ROUTER_TILE");
        return flag && std::atoi(flag)==1;
    }();
    if (tile && n_in==3072 && n_expert==512 &&
        ((reinterpret_cast<std::uintptr_t>(w)|reinterpret_cast<std::uintptr_t>(x))&7u)==0) {
        float* lg=logits_out ? logits_out : s_rank;
        const auto* gate=reinterpret_cast<const float2*>(w);
        const auto* input=reinterpret_cast<const float2*>(x);
        switch (n_tok) {
        case 1: router_tile_k<1><<<512,256,0,s>>>(gate,input,lg); break;
        case 2: router_tile_k<2><<<512,256,0,s>>>(gate,input,lg); break;
        case 3: router_tile_k<3><<<512,256,0,s>>>(gate,input,lg); break;
        case 4: router_tile_k<4><<<512,256,0,s>>>(gate,input,lg); break;
        case 5: router_tile_k<5><<<512,256,0,s>>>(gate,input,lg); break;
        case 6: router_tile_k<6><<<512,256,0,s>>>(gate,input,lg); break;
        case 7: router_tile_k<7><<<512,256,0,s>>>(gate,input,lg); break;
        case 8: router_tile_k<8><<<512,256,0,s>>>(gate,input,lg); break;
        }
        router_pick_k<512><<<n_tok,512,0,s>>>(lg,bias,slot_of,ids_out,weights_out,slots_out,scale);
    } else if (n_tok == 1) {
        // M=1: single-launch fused GEMV + sigmoid + 8-warp tree-bitonic top-16 + norm + vram_slot.
        router_gemv_top16_fused_1tok_k<<<grid, kThreads, 0, s>>>(
            w, x, bias, slot_of, logits_out, ids_out, weights_out, slots_out,
            done_cnt, s_rank, s_prob, n_in, n_expert, scale);
    } else {
        // M=2..8: single-pass multi-token GEMV (reads 6 MiB weights ONCE) + M parallel 8-warp tree-bitonic blocks.
        float* lg_buf = (logits_out != nullptr) ? logits_out : s_rank;
        if (n_tok == 2) {
            router_gemv_multi_k<2><<<grid, kThreads, 0, s>>>(w, x, lg_buf, n_in, n_expert, n_tok);
        } else if (n_tok <= 4) {
            router_gemv_multi_k<4><<<grid, kThreads, 0, s>>>(w, x, lg_buf, n_in, n_expert, n_tok);
        } else {
            router_gemv_multi_k<8><<<grid, kThreads, 0, s>>>(w, x, lg_buf, n_in, n_expert, n_tok);
        }
        router_tree_bitonic_slots_k<<<static_cast<unsigned>(n_tok), kThreads, 0, s>>>(
            lg_buf, bias, slot_of, ids_out, weights_out, slots_out, n_expert, scale);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("router_gemv_top16_fused: ") + cudaGetErrorString(e));
}

}  // namespace strata::hy4_flash::own
