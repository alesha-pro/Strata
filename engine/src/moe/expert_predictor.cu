// SPDX-License-Identifier: MIT
// Fused sm_86 CUDA kernels for ExpertNet (Variant A Cross-Layer MLP & Variant B SpecDec Union)
// and dedicated DMA-stream async lookahead prefetcher.
#include "expert_predictor.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>

namespace strata::moe {

namespace {

constexpr int kWarpSize = 32;
constexpr int kMaxExperts = 512;
constexpr int kMaxRank = 512;

__device__ __forceinline__ float warp_reduce_max(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, offset));
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ int warp_reduce_sum_i32(int v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ int8_t quant_i8(float x, float inv_scale) {
    int v = __float2int_rn(x * inv_scale);
    v = max(-127, min(127, v));
    return static_cast<int8_t>(v);
}

__device__ __forceinline__ uint32_t hash_token_id(int32_t tok, uint32_t buckets) {
    uint32_t x = static_cast<uint32_t>(tok) * 2654435761u;
    x ^= x >> 16;
    x *= 0x45d9f3bu;
    x ^= x >> 16;
    return buckets > 0 ? (x % buckets) : 0u;
}

// Fast fused Stage 1 for Variant A (INT8 dp4a): quantizes hidden_state[3072] into shared memory
// inside each block (100% L2 hit on 12 KB hidden -> eliminates separate quantize kernel launch!)
// and computes 4 output rows per block using 128-bit int4 vectorized loads + 4x __dp4a per step.
// Grid: (ceil(rank / 4), n_tok), Block: 128 (4 warps, 1 warp per output row).
__global__ void __launch_bounds__(128, 6)
variant_a_stage1_fused_i8_k(const float* __restrict__ x,
                            const int8_t* __restrict__ w1,
                            const __half* __restrict__ s1,
                            const __half* __restrict__ b1,
                            const int8_t* __restrict__ whist,
                            const __half* __restrict__ shist,
                            const int32_t* __restrict__ hist_ids,
                            float* __restrict__ z_f32,
                            int hidden_dim,
                            int rank,
                            int n_experts,
                            int hist_k) {
    __shared__ int8_t sm_qx[4096]; // supports hidden_dim <= 4096
    __shared__ float  sm_warp_max[4];
    __shared__ float  sm_sx;

    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float* xrow = x + static_cast<size_t>(t) * hidden_dim;
    const float4* x4 = reinterpret_cast<const float4*>(xrow);
    const int n4 = hidden_dim >> 2;

    // 1) Cooperative L2 -> smem quantization of hidden_dim floats into int8[hidden_dim].
    float amax = 0.0f;
    for (int i = tid; i < n4; i += 128) {
        float4 v = x4[i];
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
    amax = warp_reduce_max(amax);
    if (lane == 0) sm_warp_max[warp] = amax;
    __syncthreads();
    if (tid == 0) {
        float g = fmaxf(fmaxf(sm_warp_max[0], sm_warp_max[1]), fmaxf(sm_warp_max[2], sm_warp_max[3]));
        sm_sx = g > 1e-8f ? (g / 127.0f) : 1.0f;
    }
    __syncthreads();

    const float sx = sm_sx;
    const float inv_s = 1.0f / sx;
    char4* q4 = reinterpret_cast<char4*>(sm_qx);
    for (int i = tid; i < n4; i += 128) {
        float4 v = x4[i];
        char4 c;
        c.x = quant_i8(v.x, inv_s);
        c.y = quant_i8(v.y, inv_s);
        c.z = quant_i8(v.z, inv_s);
        c.w = quant_i8(v.w, inv_s);
        q4[i] = c;
    }
    __syncthreads();

    // 2) Vectorized int4 (16 bytes = 4x dp4a) dot product per warp.
    const int r = blockIdx.x * 4 + warp;
    if (r >= rank) return;

    const int4* w1_v4 = reinterpret_cast<const int4*>(w1 + static_cast<size_t>(r) * hidden_dim);
    const int4* qx_v4 = reinterpret_cast<const int4*>(sm_qx);
    const int n_v4 = hidden_dim >> 4; // 3072 / 16 = 192 -> 6 iters/thread!

    int acc = 0;
#pragma unroll 6
    for (int i = lane; i < n_v4; i += kWarpSize) {
        int4 wv = w1_v4[i];
        int4 qv = qx_v4[i];
        acc = __dp4a(wv.x, qv.x, acc);
        acc = __dp4a(wv.y, qv.y, acc);
        acc = __dp4a(wv.z, qv.z, acc);
        acc = __dp4a(wv.w, qv.w, acc);
    }
    acc = warp_reduce_sum_i32(acc);

    // Parallelize routing history embedding gather across lanes 0..hist_k-1 (1 clock instead of 16 serial reads!).
    float hterm = 0.0f;
    if (whist != nullptr && hist_ids != nullptr && lane < hist_k) {
        int e = hist_ids[static_cast<size_t>(t) * hist_k + lane];
        if (e >= 0 && e < n_experts) {
            float sc = shist ? __half2float(shist[e]) : (1.0f / 127.0f);
            hterm = static_cast<float>(whist[static_cast<size_t>(e) * rank + r]) * sc;
        }
    }
    if (whist != nullptr && hist_ids != nullptr && hist_k > 0) {
        hterm = warp_reduce_sum(hterm);
    }

    if (lane == 0) {
        float val = static_cast<float>(acc) * __half2float(s1[r]) * sx + __half2float(b1[r]) + hterm;
        val = val / (1.0f + expf(-val));
        z_f32[static_cast<size_t>(t) * rank + r] = val;
    }
}

// Variant A Stage 1 (FP16 weights). Grid: (ceil(rank / 4), n_tok), Block: 128.
__global__ void __launch_bounds__(128)
variant_a_stage1_f16_k(const float* __restrict__ x,
                       const __half* __restrict__ w1,
                       const __half* __restrict__ b1,
                       const __half* __restrict__ whist,
                       const int32_t* __restrict__ hist_ids,
                       float* __restrict__ z_f32,
                       int hidden_dim,
                       int rank,
                       int n_experts,
                       int hist_k) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.x * 4 + warp;
    const int t = blockIdx.y;
    if (r >= rank) return;

    const float2* xrow2 = reinterpret_cast<const float2*>(x + static_cast<size_t>(t) * hidden_dim);
    const __half2* wrow2 = reinterpret_cast<const __half2*>(w1 + static_cast<size_t>(r) * hidden_dim);
    const int n2 = hidden_dim >> 1;

    float acc = 0.0f;
    for (int i = lane; i < n2; i += kWarpSize) {
        float2 xv = xrow2[i];
        float2 wv = __half22float2(wrow2[i]);
        acc = fmaf(xv.x, wv.x, acc);
        acc = fmaf(xv.y, wv.y, acc);
    }
    acc = warp_reduce_sum(acc);

    if (lane == 0) {
        float val = acc + __half2float(b1[r]);
        if (whist != nullptr && hist_ids != nullptr && hist_k > 0) {
            const int32_t* hrow = hist_ids + static_cast<size_t>(t) * hist_k;
            for (int k = 0; k < hist_k; ++k) {
                int e = hrow[k];
                if (e >= 0 && e < n_experts) {
                    val += __half2float(whist[static_cast<size_t>(e) * rank + r]);
                }
            }
        }
        val = val / (1.0f + expf(-val));
        z_f32[static_cast<size_t>(t) * rank + r] = val;
    }
}

// Variant B Shared Encoder Stage 1 (fused quantize + int4 dp4a + optional token hash).
// Grid: (ceil(enc_rank / 4), n_tok), Block: 128.
__global__ void __launch_bounds__(128, 6)
variant_b_encode_fused_i8_k(const float* __restrict__ x,
                            const int8_t* __restrict__ w_enc,
                            const __half* __restrict__ s_enc,
                            const __half* __restrict__ b_enc,
                            const int8_t* __restrict__ w_tok,
                            const __half* __restrict__ s_tok,
                            const int32_t* __restrict__ tok_ids,
                            uint32_t tok_buckets,
                            float* __restrict__ z_f32,
                            int hidden_dim,
                            int enc_rank) {
    __shared__ int8_t sm_qx[4096];
    __shared__ float  sm_warp_max[4];
    __shared__ float  sm_sx;

    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float4* x4 = reinterpret_cast<const float4*>(x + static_cast<size_t>(t) * hidden_dim);
    const int n4 = hidden_dim >> 2;

    float amax = 0.0f;
    for (int i = tid; i < n4; i += 128) {
        float4 v = x4[i];
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
    amax = warp_reduce_max(amax);
    if (lane == 0) sm_warp_max[warp] = amax;
    __syncthreads();
    if (tid == 0) {
        float g = fmaxf(fmaxf(sm_warp_max[0], sm_warp_max[1]), fmaxf(sm_warp_max[2], sm_warp_max[3]));
        sm_sx = g > 1e-8f ? (g / 127.0f) : 1.0f;
    }
    __syncthreads();

    const float sx = sm_sx;
    const float inv_s = 1.0f / sx;
    char4* q4 = reinterpret_cast<char4*>(sm_qx);
    for (int i = tid; i < n4; i += 128) {
        float4 v = x4[i];
        char4 c;
        c.x = quant_i8(v.x, inv_s);
        c.y = quant_i8(v.y, inv_s);
        c.z = quant_i8(v.z, inv_s);
        c.w = quant_i8(v.w, inv_s);
        q4[i] = c;
    }
    __syncthreads();

    const int r = blockIdx.x * 4 + warp;
    if (r >= enc_rank) return;

    const int4* w_v4 = reinterpret_cast<const int4*>(w_enc + static_cast<size_t>(r) * hidden_dim);
    const int4* qx_v4 = reinterpret_cast<const int4*>(sm_qx);
    const int n_v4 = hidden_dim >> 4;
    int acc = 0;
#pragma unroll 6
    for (int i = lane; i < n_v4; i += kWarpSize) {
        int4 wv = w_v4[i];
        int4 qv = qx_v4[i];
        acc = __dp4a(wv.x, qv.x, acc);
        acc = __dp4a(wv.y, qv.y, acc);
        acc = __dp4a(wv.z, qv.z, acc);
        acc = __dp4a(wv.w, qv.w, acc);
    }
    acc = warp_reduce_sum_i32(acc);

    if (lane == 0) {
        float val = static_cast<float>(acc) * __half2float(s_enc[r]) * sx + __half2float(b_enc[r]);
        if (w_tok != nullptr && tok_ids != nullptr && tok_buckets > 0) {
            uint32_t bucket = hash_token_id(tok_ids[t], tok_buckets);
            float sc = s_tok ? __half2float(s_tok[bucket]) : (1.0f / 127.0f);
            val += static_cast<float>(w_tok[static_cast<size_t>(bucket) * enc_rank + r]) * sc;
        }
        val = val / (1.0f + expf(-val));
        z_f32[static_cast<size_t>(t) * enc_rank + r] = val;
    }
}

__device__ __forceinline__ uint64_t pack_cand_u64(float p, int e) {
    uint32_t pb = __float_as_uint(fmaxf(p, 0.0f));
    return (static_cast<uint64_t>(pb) << 16) | static_cast<uint32_t>(0xFFFFu - static_cast<uint32_t>(e));
}

__device__ __forceinline__ int unpack_cand_e(uint64_t k) {
    return static_cast<int>(0xFFFFu - static_cast<uint32_t>(k & 0xFFFFu));
}

__device__ __forceinline__ float unpack_cand_p(uint64_t k) {
    return __uint_as_float(static_cast<uint32_t>(k >> 16));
}

__device__ __forceinline__ uint64_t warp_bitonic_merge_desc_u64(uint64_t v, int lane) {
#pragma unroll
    for (int stride = 16; stride > 0; stride >>= 1) {
        uint64_t other = __shfl_xor_sync(0xffffffffu, v, stride);
        const bool keep_max = ((lane & stride) == 0);
        v = keep_max ? (v > other ? v : other) : (v < other ? v : other);
    }
    return v;
}

__device__ __forceinline__ uint64_t warp_bitonic_sort_desc_u64(uint64_t v, int lane) {
#pragma unroll
    for (int size = 2; size <= 32; size <<= 1) {
        const bool dir_asc = ((lane & size) != 0);
#pragma unroll
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            uint64_t other = __shfl_xor_sync(0xffffffffu, v, stride);
            const bool is_upper = ((lane & stride) != 0);
            const bool keep_max = (is_upper == dir_asc);
            v = keep_max ? (v > other ? v : other) : (v < other ? v : other);
        }
    }
    return v;
}

// Ultra-fast 100% exact Batcher Bitonic Tournament Top-K (K <= 32) on 512 elements (512 threads = 16 warps):
//   1) Each of 16 warps sorts 32 packed uint64 keys in registers (0 syncs).
//   2) Half-cleaner tournament merges 16 -> 8 -> 4 -> 2 -> 1 sorted 32-element lists (4 syncs, ~1.5 us total!).
__device__ __forceinline__ void fast_exact_topk_512(float my_prob,
                                                    int e,
                                                    int n_experts,
                                                    int top_k,
                                                    int32_t* sm_out_ids,
                                                    float* sm_out_probs) {
    __shared__ uint64_t sm_k[16][32];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    uint64_t v = (e < n_experts) ? pack_cand_u64(my_prob, e) : 0ull;
    v = warp_bitonic_sort_desc_u64(v, lane);
    sm_k[warp][lane] = v;
    __syncthreads();

#pragma unroll
    for (int active = 8; active >= 1; active >>= 1) {
        if (warp < active) {
            uint64_t a = sm_k[2 * warp][lane];
            uint64_t b = sm_k[2 * warp + 1][31 - lane];
            uint64_t m = a > b ? a : b;
            m = warp_bitonic_merge_desc_u64(m, lane);
            sm_k[warp][lane] = m;
        }
        __syncthreads();
    }

    if (warp == 0 && lane < top_k) {
        uint64_t best = sm_k[0][lane];
        sm_out_ids[lane] = unpack_cand_e(best);
        sm_out_probs[lane] = unpack_cand_p(best);
    }
}

// Fast coalesced Stage 2 + 16-way Bitonic Merge Top-K for Variant A (INT8 dp4a).
// Templated on SingleTok (T=1 decode fast path uses 1-warp z quantize + register unroll -> < 5 us!).
template <bool SingleTok>
__global__ void __launch_bounds__(512)
stage2_topk_i8_coalesced_k(const float* __restrict__ z_f32,
                           const int32_t* __restrict__ w2_packed, // [rank/4, n_experts]
                           const __half* __restrict__ s2,
                           const __half* __restrict__ b2,
                           ExpertNetMailboxSlot* __restrict__ mailbox_dev,
                           ExpertNetMailboxSlot* __restrict__ mailbox_mapped,
                           uint32_t* __restrict__ d_epoch,
                           int dst_block,
                           int rank,
                           int n_experts,
                           int n_tok,
                           int top_k,
                           bool publish_mapped) {
    __shared__ int32_t sm_qz_i32[SingleTok ? (kMaxRank / 4) : (kExpertNetMaxWindowT * (kMaxRank / 4))];
    __shared__ float   sm_sz[SingleTok ? 1 : kExpertNetMaxWindowT];
    __shared__ float   sm_wmax[16];
    __shared__ int32_t sm_ids[kExpertNetMaxTopK];
    __shared__ float   sm_topp[kExpertNetMaxTopK];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_i32 = rank >> 2;

    // 1) Quantize z_f32 into sm_qz_i32 (1 warp in 1 step for T=1 & rank<=128!).
    if constexpr (SingleTok) {
        if (warp == 0) {
            float amax = 0.0f;
            for (int i = lane; i < n_i32; i += 32) {
                float4 v = reinterpret_cast<const float4*>(z_f32)[i];
                amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
            }
            amax = warp_reduce_max(amax);
            float sc = amax > 1e-8f ? (amax / 127.0f) : 1.0f;
            if (lane == 0) sm_sz[0] = sc;
            float inv_s = 1.0f / sc;
            for (int i = lane; i < n_i32; i += 32) {
                float4 v = reinterpret_cast<const float4*>(z_f32)[i];
                uint32_t b0 = static_cast<uint8_t>(quant_i8(v.x, inv_s));
                uint32_t b1 = static_cast<uint8_t>(quant_i8(v.y, inv_s));
                uint32_t b2 = static_cast<uint8_t>(quant_i8(v.z, inv_s));
                uint32_t b3 = static_cast<uint8_t>(quant_i8(v.w, inv_s));
                sm_qz_i32[i] = static_cast<int32_t>(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
            }
        }
        __syncthreads();
    } else {
        for (int t = 0; t < n_tok; ++t) {
            const float* zr = z_f32 + static_cast<size_t>(t) * rank;
            float amax = tid < rank ? fabsf(zr[tid]) : 0.0f;
            amax = warp_reduce_max(amax);
            if (lane == 0) sm_wmax[warp] = amax;
            __syncthreads();
            if (warp == 0) {
                float v = lane < 16 ? sm_wmax[lane] : 0.0f;
                v = warp_reduce_max(v);
                if (lane == 0) sm_sz[t] = v > 1e-8f ? (v / 127.0f) : 1.0f;
            }
            __syncthreads();
            const float inv_s = 1.0f / sm_sz[t];
            int8_t* qbytes = reinterpret_cast<int8_t*>(sm_qz_i32) + t * rank;
            if (tid < rank) qbytes[tid] = quant_i8(zr[tid], inv_s);
            __syncthreads();
        }
    }

    // 2) Fully coalesced W2_packed[i * n_experts + e] dot product (1 thread = 1 expert!).
    float my_prob = -1.0f;
    if (tid < n_experts) {
        const float wsc = __half2float(s2[tid]);
        const float bias = __half2float(b2[tid]);
        const int32_t* wptr = w2_packed + tid;
        if constexpr (SingleTok) {
            int acc = 0;
#pragma unroll 8
            for (int i = 0; i < n_i32; ++i) {
                acc = __dp4a(wptr[i * n_experts], sm_qz_i32[i], acc);
            }
            const float logit = static_cast<float>(acc) * wsc * sm_sz[0] + bias;
            my_prob = 1.0f / (1.0f + expf(-logit));
        } else {
            float prod_miss = 1.0f;
            for (int t = 0; t < n_tok; ++t) {
                const int32_t* qrow = sm_qz_i32 + t * n_i32;
                int acc = 0;
#pragma unroll 8
                for (int i = 0; i < n_i32; ++i) {
                    acc = __dp4a(wptr[i * n_experts], qrow[i], acc);
                }
                const float logit = static_cast<float>(acc) * wsc * sm_sz[t] + bias;
                const float p = 1.0f / (1.0f + expf(-logit));
                prod_miss *= (1.0f - p);
            }
            my_prob = 1.0f - prod_miss;
        }
    }

    // 3) Fast exact 16-way warp-merge Top-K (1 __syncthreads()).
    const int k_clamped = min(top_k, min(n_experts, kExpertNetMaxTopK));
    fast_exact_topk_512(my_prob, tid, n_experts, k_clamped, sm_ids, sm_topp);
    __syncthreads();

    // 4) Publish to fast VRAM mailbox and mapped host mailbox.
    if (tid < k_clamped) {
        mailbox_dev->ids[tid] = sm_ids[tid];
        mailbox_dev->probs[tid] = sm_topp[tid];
        if (publish_mapped && mailbox_mapped) {
            mailbox_mapped->ids[tid] = sm_ids[tid];
            mailbox_mapped->probs[tid] = sm_topp[tid];
        }
    }
    if (tid == 0) {
        const uint32_t next_ep = d_epoch[dst_block] + 1u;
        d_epoch[dst_block] = next_ep;
        mailbox_dev->dst_block = dst_block;
        mailbox_dev->count = k_clamped;
        mailbox_dev->epoch = next_ep;
        if (publish_mapped && mailbox_mapped) {
            mailbox_mapped->dst_block = dst_block;
            mailbox_mapped->count = k_clamped;
            __threadfence_system();
            mailbox_mapped->epoch = next_ep;
        }
    }
}

// Variant A Stage 2 (FP16 weights). Grid: (1), Block: 512.
__global__ void __launch_bounds__(512)
stage2_topk_f16_single_k(const float* __restrict__ z_f32,
                         const __half* __restrict__ w2,
                         const __half* __restrict__ b2,
                         ExpertNetMailboxSlot* __restrict__ mailbox_dev,
                         ExpertNetMailboxSlot* __restrict__ mailbox_mapped,
                         uint32_t* __restrict__ d_epoch,
                         int dst_block,
                         int rank,
                         int n_experts,
                         int n_tok,
                         int top_k,
                         bool publish_mapped) {
    __shared__ float   sm_z[kExpertNetMaxWindowT * kMaxRank];
    __shared__ int32_t sm_ids[kExpertNetMaxTopK];
    __shared__ float   sm_topp[kExpertNetMaxTopK];

    const int tid = threadIdx.x;
    const int total_z = n_tok * rank;
    for (int i = tid; i < total_z; i += blockDim.x) sm_z[i] = z_f32[i];
    __syncthreads();

    float my_prob = -1.0f;
    if (tid < n_experts) {
        const __half2* wrow2 = reinterpret_cast<const __half2*>(w2 + static_cast<size_t>(tid) * rank);
        const float bias = __half2float(b2[tid]);
        const int n2 = rank >> 1;
        float prod_miss = 1.0f;
        for (int t = 0; t < n_tok; ++t) {
            const float2* zrow2 = reinterpret_cast<const float2*>(sm_z + t * rank);
            float acc = bias;
            for (int i = 0; i < n2; ++i) {
                float2 wv = __half22float2(wrow2[i]);
                float2 zv = zrow2[i];
                acc = fmaf(wv.x, zv.x, acc);
                acc = fmaf(wv.y, zv.y, acc);
            }
            const float p = 1.0f / (1.0f + expf(-acc));
            prod_miss *= (1.0f - p);
        }
        my_prob = 1.0f - prod_miss;
    }

    const int k_clamped = min(top_k, min(n_experts, kExpertNetMaxTopK));
    fast_exact_topk_512(my_prob, tid, n_experts, k_clamped, sm_ids, sm_topp);
    __syncthreads();

    if (tid < k_clamped) {
        mailbox_dev->ids[tid] = sm_ids[tid];
        mailbox_dev->probs[tid] = sm_topp[tid];
        if (publish_mapped && mailbox_mapped) {
            mailbox_mapped->ids[tid] = sm_ids[tid];
            mailbox_mapped->probs[tid] = sm_topp[tid];
        }
    }
    if (tid == 0) {
        const uint32_t next_ep = d_epoch[dst_block] + 1u;
        d_epoch[dst_block] = next_ep;
        mailbox_dev->dst_block = dst_block;
        mailbox_dev->count = k_clamped;
        mailbox_dev->epoch = next_ep;
        if (publish_mapped && mailbox_mapped) {
            mailbox_mapped->dst_block = dst_block;
            mailbox_mapped->count = k_clamped;
            __threadfence_system();
            mailbox_mapped->epoch = next_ep;
        }
    }
}

struct VariantBLayerParam {
    int32_t dst_block;
    int32_t rank;
    const void* w2_packed; // Coalesced [rank/4, n_experts] int32
    const void* s2;
    const void* b2;
};

// Variant B All-Layers Batched Stage 2 (INT8 dp4a, coalesced W2, histogram Top-K):
// Predicts ALL 41 target layers' union expert sets in ONE single kernel launch!
// Grid: (n_target_layers), Block: 512.
__global__ void __launch_bounds__(512)
variant_b_all_layers_i8_k(const float* __restrict__ z_f32,
                          const VariantBLayerParam* __restrict__ params,
                          ExpertNetMailboxSlot* __restrict__ mailboxes_dev,
                          ExpertNetMailboxSlot* __restrict__ mailboxes_mapped,
                          uint32_t* __restrict__ d_epochs,
                          int enc_rank,
                          int n_experts,
                          int n_tok,
                          int top_k,
                          bool publish_mapped) {
    const VariantBLayerParam p = params[blockIdx.x];
    const int dst_block = p.dst_block;
    const int rank = p.rank;
    const int32_t* w2_packed = static_cast<const int32_t*>(p.w2_packed);
    const __half* s2 = static_cast<const __half*>(p.s2);
    const __half* b2 = static_cast<const __half*>(p.b2);
    ExpertNetMailboxSlot* mb_dev = mailboxes_dev + dst_block;
    ExpertNetMailboxSlot* mb_map = mailboxes_mapped ? (mailboxes_mapped + dst_block) : nullptr;

    __shared__ int32_t sm_qz_i32[kExpertNetMaxWindowT * (kMaxRank / 4)];
    __shared__ float   sm_sz[kExpertNetMaxWindowT];
    __shared__ float   sm_wmax[16];
    __shared__ int32_t sm_ids[kExpertNetMaxTopK];
    __shared__ float   sm_topp[kExpertNetMaxTopK];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    for (int t = 0; t < n_tok; ++t) {
        const float* zr = z_f32 + static_cast<size_t>(t) * enc_rank;
        float amax = tid < rank ? fabsf(zr[tid]) : 0.0f;
        amax = warp_reduce_max(amax);
        if (lane == 0) sm_wmax[warp] = amax;
        __syncthreads();
        if (warp == 0) {
            float v = lane < 16 ? sm_wmax[lane] : 0.0f;
            v = warp_reduce_max(v);
            if (lane == 0) sm_sz[t] = v > 1e-8f ? (v / 127.0f) : 1.0f;
        }
        __syncthreads();
        const float inv_s = 1.0f / sm_sz[t];
        int8_t* qbytes = reinterpret_cast<int8_t*>(sm_qz_i32) + t * rank;
        if (tid < rank) qbytes[tid] = quant_i8(zr[tid], inv_s);
        __syncthreads();
    }

    float my_prob = -1.0f;
    if (tid < n_experts) {
        const int n_i32 = rank >> 2;
        const float wsc = __half2float(s2[tid]);
        const float bias = __half2float(b2[tid]);
        float prod_miss = 1.0f;
        for (int t = 0; t < n_tok; ++t) {
            const int32_t* qrow = sm_qz_i32 + t * n_i32;
            int acc = 0;
            const int32_t* wptr = w2_packed + tid;
#pragma unroll 8
            for (int i = 0; i < n_i32; ++i) {
                acc = __dp4a(wptr[i * n_experts], qrow[i], acc);
            }
            const float logit = static_cast<float>(acc) * wsc * sm_sz[t] + bias;
            const float prob = 1.0f / (1.0f + expf(-logit));
            prod_miss *= (1.0f - prob);
        }
        my_prob = 1.0f - prod_miss;
    }

    const int k_clamped = min(top_k, min(n_experts, kExpertNetMaxTopK));
    fast_exact_topk_512(my_prob, tid, n_experts, k_clamped, sm_ids, sm_topp);
    __syncthreads();

    if (tid < k_clamped) {
        mb_dev->ids[tid] = sm_ids[tid];
        mb_dev->probs[tid] = sm_topp[tid];
        if (publish_mapped && mb_map) {
            mb_map->ids[tid] = sm_ids[tid];
            mb_map->probs[tid] = sm_topp[tid];
        }
    }
    if (tid == 0) {
        const uint32_t next_ep = d_epochs[dst_block] + 1u;
        d_epochs[dst_block] = next_ep;
        mb_dev->dst_block = dst_block;
        mb_dev->count = k_clamped;
        mb_dev->epoch = next_ep;
        if (publish_mapped && mb_map) {
            mb_map->dst_block = dst_block;
            mb_map->count = k_clamped;
            __threadfence_system();
            mb_map->epoch = next_ep;
        }
    }
}

uint16_t float_to_fp16_host(float f) {
    __half h = __float2half(f);
    uint16_t bits = 0;
    std::memcpy(&bits, &h, sizeof(bits));
    return bits;
}

// Repack row-major INT8 W2 [n_experts, rank] -> coalesced [rank/4, n_experts] int32 for 100% coalesced warp reads.
void repack_w2_i8(const int8_t* src, int32_t* dst, int n_experts, int rank) {
    const int n_i32 = rank >> 2;
    for (int e = 0; e < n_experts; ++e) {
        const int32_t* srow = reinterpret_cast<const int32_t*>(src + static_cast<size_t>(e) * rank);
        for (int i = 0; i < n_i32; ++i) {
            dst[static_cast<size_t>(i) * n_experts + e] = srow[i];
        }
    }
}

}  // namespace

ExpertPredictor::~ExpertPredictor() {
    unload();
}

bool ExpertPredictor::config_from_env(PredictorConfig& out) {
    const char* path = std::getenv("STRATA_HY4_EXPERTNET_PATH");
    if (!path || path[0] == '\0') return false;
    out.weights_path = path;
    if (const char* v = std::getenv("STRATA_HY4_EXPERTNET_TOPK")) {
        int k = std::atoi(v);
        if (k >= 1 && k <= kExpertNetMaxTopK) out.top_k = k;
    }
    if (const char* v = std::getenv("STRATA_HY4_EXPERTNET_THRESH")) {
        out.prob_threshold = static_cast<float>(std::atof(v));
    }
    if (const char* v = std::getenv("STRATA_HY4_EXPERTNET_MAX_PREFETCH")) {
        int m = std::atoi(v);
        if (m >= 0 && m <= kExpertNetMaxTopK) out.max_prefetch_per_layer = m;
    }
    if (const char* v = std::getenv("STRATA_HY4_EXPERTNET_PREFETCH")) {
        out.enable_prefetch = std::atoi(v) != 0;
    }
    return true;
}

bool ExpertPredictor::load(const std::string& path, const PredictorConfig& cfg, std::string& err) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        err = "ExpertPredictor: failed to open " + path;
        return false;
    }
    const std::streamsize sz = f.tellg();
    if (sz < static_cast<std::streamsize>(sizeof(ExpertNetHeader))) {
        err = "ExpertPredictor: file too small: " + path;
        return false;
    }
    std::vector<uint8_t> buf(static_cast<std::size_t>(sz));
    f.seekg(0, std::ios::beg);
    if (!f.read(reinterpret_cast<char*>(buf.data()), sz)) {
        err = "ExpertPredictor: failed to read " + path;
        return false;
    }
    return load_from_memory(buf.data(), buf.size(), cfg, err);
}

bool ExpertPredictor::load_from_memory(const uint8_t* data, std::size_t size, const PredictorConfig& cfg, std::string& err) {
    unload();
    if (!data || size < sizeof(ExpertNetHeader)) {
        err = "ExpertPredictor: invalid buffer";
        return false;
    }
    std::memcpy(&header_, data, sizeof(ExpertNetHeader));
    if (std::memcmp(header_.magic, kExpertNetMagic, 4) != 0) {
        err = "ExpertPredictor: bad magic";
        return false;
    }
    if (header_.version != kExpertNetVersion) {
        err = "ExpertPredictor: unsupported version " + std::to_string(header_.version);
        return false;
    }
    if (header_.n_blocks == 0 || header_.n_blocks > kExpertNetMaxBlocks ||
        header_.hidden_dim == 0 || (header_.hidden_dim % 16) != 0 ||
        header_.n_experts == 0 || header_.n_experts > kMaxExperts ||
        header_.bottleneck_dim == 0 || header_.bottleneck_dim > kMaxRank ||
        (header_.bottleneck_dim % 4) != 0) {
        err = "ExpertPredictor: invalid geometry in header";
        return false;
    }

    std::size_t cursor = sizeof(ExpertNetHeader);
    ExpertNetSharedEncDesc shared_desc{};
    const bool has_shared = (header_.flags & kFlagSharedEncoder) != 0;
    if (has_shared) {
        if (cursor + sizeof(ExpertNetSharedEncDesc) > size) {
            err = "ExpertPredictor: truncated shared encoder descriptor";
            return false;
        }
        std::memcpy(&shared_desc, data + cursor, sizeof(ExpertNetSharedEncDesc));
        cursor += sizeof(ExpertNetSharedEncDesc);
    }

    const std::size_t table_bytes = static_cast<std::size_t>(header_.n_entries) * sizeof(ExpertNetLayerDesc);
    if (cursor + table_bytes > size) {
        err = "ExpertPredictor: truncated layer descriptor table";
        return false;
    }
    std::vector<ExpertNetLayerDesc> descs(header_.n_entries);
    if (header_.n_entries > 0) {
        std::memcpy(descs.data(), data + cursor, table_bytes);
    }

    if (cudaGetDevice(&device_id_) != cudaSuccess) {
        err = "ExpertPredictor: cudaGetDevice failed";
        return false;
    }

    // For INT8 dtype, repack W2 in-place on a host copy to coalesced [rank/4, n_experts] int32 layout
    // before a single contiguous upload to VRAM (zero extra VRAM overhead!).
    std::vector<uint8_t> packed_blob(data, data + size);
    const bool is_i8 = header_.dtype == static_cast<uint32_t>(PredictorDtype::Int8);
    if (is_i8) {
        std::vector<int32_t> tmp;
        for (uint32_t i = 0; i < header_.n_entries; ++i) {
            const auto& d = descs[i];
            const std::size_t w2_bytes = static_cast<std::size_t>(header_.n_experts) * d.rank;
            if (d.w2_offset > 0 && d.w2_offset + w2_bytes <= size) {
                tmp.resize(w2_bytes / 4);
                repack_w2_i8(reinterpret_cast<const int8_t*>(data + d.w2_offset), tmp.data(),
                             static_cast<int>(header_.n_experts), static_cast<int>(d.rank));
                std::memcpy(packed_blob.data() + d.w2_offset, tmp.data(), w2_bytes);
            }
        }
    }

    if (cudaMalloc(&d_weights_, size) != cudaSuccess ||
        cudaMemcpy(d_weights_, packed_blob.data(), size, cudaMemcpyHostToDevice) != cudaSuccess) {
        err = "ExpertPredictor: failed to upload weights (" + std::to_string(size) + " bytes)";
        unload();
        return false;
    }
    vram_bytes_ = size;
    const auto dev_ptr = [&](uint64_t off) -> const void* {
        if (off == 0 || off >= size) return nullptr;
        return static_cast<const uint8_t*>(d_weights_) + off;
    };

    if (has_shared) {
        d_w_enc_ = dev_ptr(shared_desc.w_enc_offset);
        d_w_enc_scale_ = dev_ptr(shared_desc.w_enc_scale_offset);
        d_b_enc_ = dev_ptr(shared_desc.b_enc_offset);
        d_w_tok_ = dev_ptr(shared_desc.w_tok_offset);
        d_w_tok_scale_ = dev_ptr(shared_desc.w_tok_scale_offset);
    }

    for (int i = 0; i < kExpertNetMaxBlocks; ++i) src_to_variant_a_[i] = -1;
    layers_.clear();
    variant_b_indices_.clear();
    uint32_t max_rank = std::max(header_.bottleneck_dim, header_.enc_rank);

    std::vector<VariantBLayerParam> vb_params;
    for (uint32_t i = 0; i < header_.n_entries; ++i) {
        const auto& d = descs[i];
        if (d.dst_block < 0 || d.dst_block >= static_cast<int32_t>(header_.n_blocks) ||
            d.rank == 0 || d.rank > kMaxRank || (d.rank % 4) != 0) {
            err = "ExpertPredictor: invalid layer descriptor at index " + std::to_string(i);
            unload();
            return false;
        }
        DeviceLayer dl{};
        dl.src_block = d.src_block;
        dl.dst_block = d.dst_block;
        dl.mode = d.mode;
        dl.rank = d.rank;
        dl.w1 = dev_ptr(d.w1_offset);
        dl.w1_scale = dev_ptr(d.w1_scale_offset);
        dl.b1 = dev_ptr(d.b1_offset);
        dl.w2 = dev_ptr(d.w2_offset);
        dl.w2_scale = dev_ptr(d.w2_scale_offset);
        dl.b2 = dev_ptr(d.b2_offset);
        dl.whist = dev_ptr(d.whist_offset);
        dl.whist_scale = dev_ptr(d.whist_scale_offset);
        max_rank = std::max(max_rank, d.rank);
        const int idx = static_cast<int>(layers_.size());
        layers_.push_back(dl);
        if (d.mode == 1 && d.src_block >= 0 && d.src_block < kExpertNetMaxBlocks) {
            src_to_variant_a_[d.src_block] = idx;
        } else if (d.mode == 2) {
            variant_b_indices_.push_back(idx);
            vb_params.push_back({d.dst_block, static_cast<int32_t>(d.rank), dl.w2, dl.w2_scale, dl.b2});
        }
    }

    if (!vb_params.empty()) {
        const std::size_t pb = vb_params.size() * sizeof(VariantBLayerParam);
        if (cudaMalloc(reinterpret_cast<void**>(&d_variant_b_layers_), pb) != cudaSuccess ||
            cudaMemcpy(d_variant_b_layers_, vb_params.data(), pb, cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "ExpertPredictor: failed to allocate Variant B descriptor array";
            unload();
            return false;
        }
        vram_bytes_ += pb;
    }

    const std::size_t mid_b = static_cast<std::size_t>(kExpertNetMaxWindowT) * max_rank * sizeof(float);
    const std::size_t ep_b = static_cast<std::size_t>(header_.n_blocks) * sizeof(uint32_t);
    const std::size_t mb_bytes = static_cast<std::size_t>(header_.n_blocks) * sizeof(ExpertNetMailboxSlot);

    if (cudaMalloc(&d_mid_f32_, mid_b) != cudaSuccess ||
        cudaMalloc(&d_epochs_, ep_b) != cudaSuccess ||
        cudaMemset(d_epochs_, 0, ep_b) != cudaSuccess ||
        cudaMalloc(&d_mailbox_dev_, mb_bytes) != cudaSuccess ||
        cudaMemset(d_mailbox_dev_, 0, mb_bytes) != cudaSuccess) {
        err = "ExpertPredictor: failed to allocate device scratch";
        unload();
        return false;
    }
    vram_bytes_ += mid_b + ep_b + mb_bytes;

    if (cudaHostAlloc(reinterpret_cast<void**>(&h_mailbox_), mb_bytes, cudaHostAllocMapped) != cudaSuccess ||
        cudaHostGetDevicePointer(reinterpret_cast<void**>(&d_mailbox_), h_mailbox_, 0) != cudaSuccess) {
        err = "ExpertPredictor: failed to allocate mapped mailbox";
        unload();
        return false;
    }
    std::memset(h_mailbox_, 0, mb_bytes);
    for (uint32_t b = 0; b < header_.n_blocks; ++b) h_mailbox_[b].dst_block = static_cast<int32_t>(b);
    seen_epochs_.assign(header_.n_blocks, 0u);

    cfg_ = cfg;
    if (cfg_.top_k < 1) cfg_.top_k = 1;
    if (cfg_.top_k > kExpertNetMaxTopK) cfg_.top_k = kExpertNetMaxTopK;
    loaded_ = true;
    return true;
}

void ExpertPredictor::unload() {
    stop_prefetch_worker();
    if (d_weights_) { cudaFree(d_weights_); d_weights_ = nullptr; }
    if (d_q8_in_) { cudaFree(d_q8_in_); d_q8_in_ = nullptr; }
    if (d_in_scale_) { cudaFree(d_in_scale_); d_in_scale_ = nullptr; }
    if (d_q8_mid_) { cudaFree(d_q8_mid_); d_q8_mid_ = nullptr; }
    if (d_mid_scale_) { cudaFree(d_mid_scale_); d_mid_scale_ = nullptr; }
    if (d_mid_f32_) { cudaFree(d_mid_f32_); d_mid_f32_ = nullptr; }
    if (d_tok_buf_) { cudaFree(d_tok_buf_); d_tok_buf_ = nullptr; }
    if (d_epochs_) { cudaFree(d_epochs_); d_epochs_ = nullptr; }
    if (d_mailbox_dev_) { cudaFree(d_mailbox_dev_); d_mailbox_dev_ = nullptr; }
    if (d_w2_packed_) { cudaFree(d_w2_packed_); d_w2_packed_ = nullptr; }
    if (d_variant_b_layers_) { cudaFree(d_variant_b_layers_); d_variant_b_layers_ = nullptr; }
    if (h_mailbox_) { cudaFreeHost(h_mailbox_); h_mailbox_ = nullptr; d_mailbox_ = nullptr; }
    layers_.clear();
    variant_b_indices_.clear();
    vram_bytes_ = 0;
    loaded_ = false;
}

int ExpertPredictor::predict_cross_layer(int src_block,
                                         const float* d_hidden,
                                         int n_tok,
                                         const int32_t* d_hist_ids,
                                         void* compute_stream) {
    if (!loaded_ || !d_hidden || src_block < 0 || src_block >= kExpertNetMaxBlocks) return -1;
    const int idx = src_to_variant_a_[src_block];
    if (idx < 0) return -1;
    const DeviceLayer& L = layers_[static_cast<std::size_t>(idx)];
    const int nt = std::min(std::max(1, n_tok), kExpertNetMaxWindowT);
    const cudaStream_t st = static_cast<cudaStream_t>(compute_stream);
    // Direct zero-copy write to mapped host mailbox (no extra D2H memcpy launch on compute stream!).
    const bool pub_map = true;

    if (header_.dtype == static_cast<uint32_t>(PredictorDtype::Int8)) {
        dim3 grid1((L.rank + 3u) / 4u, static_cast<unsigned>(nt));
        variant_a_stage1_fused_i8_k<<<grid1, 128, 0, st>>>(
            d_hidden,
            static_cast<const int8_t*>(L.w1),
            static_cast<const __half*>(L.w1_scale),
            static_cast<const __half*>(L.b1),
            static_cast<const int8_t*>(L.whist),
            static_cast<const __half*>(L.whist_scale),
            d_hist_ids,
            d_mid_f32_,
            static_cast<int>(header_.hidden_dim),
            static_cast<int>(L.rank),
            static_cast<int>(header_.n_experts),
            d_hist_ids ? kExpertNetHistoryK : 0);
        if (nt == 1) {
            stage2_topk_i8_coalesced_k<true><<<1, 512, 0, st>>>(
                d_mid_f32_,
                static_cast<const int32_t*>(L.w2),
                static_cast<const __half*>(L.w2_scale),
                static_cast<const __half*>(L.b2),
                d_mailbox_dev_ + L.dst_block,
                d_mailbox_ + L.dst_block,
                d_epochs_,
                L.dst_block,
                static_cast<int>(L.rank),
                static_cast<int>(header_.n_experts),
                1,
                cfg_.top_k,
                pub_map);
        } else {
            stage2_topk_i8_coalesced_k<false><<<1, 512, 0, st>>>(
                d_mid_f32_,
                static_cast<const int32_t*>(L.w2),
                static_cast<const __half*>(L.w2_scale),
                static_cast<const __half*>(L.b2),
                d_mailbox_dev_ + L.dst_block,
                d_mailbox_ + L.dst_block,
                d_epochs_,
                L.dst_block,
                static_cast<int>(L.rank),
                static_cast<int>(header_.n_experts),
                nt,
                cfg_.top_k,
                pub_map);
        }
    } else {
        dim3 grid1((L.rank + 3u) / 4u, static_cast<unsigned>(nt));
        variant_a_stage1_f16_k<<<grid1, 128, 0, st>>>(
            d_hidden,
            static_cast<const __half*>(L.w1),
            static_cast<const __half*>(L.b1),
            static_cast<const __half*>(L.whist),
            d_hist_ids,
            d_mid_f32_,
            static_cast<int>(header_.hidden_dim),
            static_cast<int>(L.rank),
            static_cast<int>(header_.n_experts),
            d_hist_ids ? kExpertNetHistoryK : 0);
        stage2_topk_f16_single_k<<<1, 512, 0, st>>>(
            d_mid_f32_,
            static_cast<const __half*>(L.w2),
            static_cast<const __half*>(L.b2),
            d_mailbox_dev_ + L.dst_block,
            d_mailbox_ + L.dst_block,
            d_epochs_,
            L.dst_block,
            static_cast<int>(L.rank),
            static_cast<int>(header_.n_experts),
            nt,
            cfg_.top_k,
            pub_map);
    }
    return L.dst_block;
}

const int32_t* ExpertPredictor::upload_draft_tokens(const int32_t* h_tokens, int n_tok, void* compute_stream) {
    if (!loaded_ || !h_tokens || !d_tok_buf_ || n_tok <= 0) return nullptr;
    const int nt = std::min(n_tok, kExpertNetMaxWindowT);
    const cudaStream_t st = static_cast<cudaStream_t>(compute_stream);
    if (cudaMemcpyAsync(d_tok_buf_, h_tokens, static_cast<std::size_t>(nt) * sizeof(int32_t),
                        cudaMemcpyHostToDevice, st) != cudaSuccess) {
        return nullptr;
    }
    return d_tok_buf_;
}

bool ExpertPredictor::predict_specdec_window(const float* d_early_hidden,
                                             const int32_t* d_draft_tokens,
                                             int n_tok,
                                             void* compute_stream) {
    if (!loaded_ || !d_early_hidden || !d_w_enc_ || variant_b_indices_.empty() || !d_variant_b_layers_) {
        return false;
    }
    const int nt = std::min(std::max(1, n_tok), kExpertNetMaxWindowT);
    const cudaStream_t st = static_cast<cudaStream_t>(compute_stream);
    const int enc_rank = static_cast<int>(header_.enc_rank > 0 ? header_.enc_rank : header_.bottleneck_dim);
    // Direct zero-copy write to mapped host mailbox (no extra D2H memcpy launch on compute stream!).
    const bool pub_map = true;

    dim3 grid1((static_cast<unsigned>(enc_rank) + 3u) / 4u, static_cast<unsigned>(nt));
    variant_b_encode_fused_i8_k<<<grid1, 128, 0, st>>>(
        d_early_hidden,
        static_cast<const int8_t*>(d_w_enc_),
        static_cast<const __half*>(d_w_enc_scale_),
        static_cast<const __half*>(d_b_enc_),
        static_cast<const int8_t*>(d_w_tok_),
        static_cast<const __half*>(d_w_tok_scale_),
        d_draft_tokens,
        header_.token_hash_buckets,
        d_mid_f32_,
        static_cast<int>(header_.hidden_dim),
        enc_rank);

    variant_b_all_layers_i8_k<<<static_cast<unsigned>(variant_b_indices_.size()), 512, 0, st>>>(
        d_mid_f32_,
        reinterpret_cast<const VariantBLayerParam*>(d_variant_b_layers_),
        d_mailbox_dev_,
        d_mailbox_,
        d_epochs_,
        enc_rank,
        static_cast<int>(header_.n_experts),
        nt,
        cfg_.top_k,
        pub_map);
    return true;
}

bool ExpertPredictor::poll_prediction(int dst_block,
                                      uint32_t last_seen_epoch,
                                      uint32_t& out_epoch,
                                      int& out_count,
                                      int32_t* out_ids,
                                      float* out_probs) const {
    if (!loaded_ || !h_mailbox_ || dst_block < 0 || dst_block >= static_cast<int>(header_.n_blocks)) return false;
    const ExpertNetMailboxSlot& slot = h_mailbox_[dst_block];
    const uint32_t ep = __atomic_load_n(&slot.epoch, __ATOMIC_ACQUIRE);
    if (ep == 0 || ep == last_seen_epoch) return false;
    const int c = std::min(std::max(0, static_cast<int>(slot.count)), kExpertNetMaxTopK);
    out_epoch = ep;
    out_count = c;
    if (out_ids) {
        for (int i = 0; i < c; ++i) out_ids[i] = slot.ids[i];
    }
    if (out_probs) {
        for (int i = 0; i < c; ++i) out_probs[i] = slot.probs[i];
    }
    return true;
}

const ExpertNetMailboxSlot* ExpertPredictor::mailbox_host(int dst_block) const {
    if (!h_mailbox_ || dst_block < 0 || dst_block >= static_cast<int>(header_.n_blocks)) return nullptr;
    return h_mailbox_ + dst_block;
}

ExpertNetMailboxSlot* ExpertPredictor::mailbox_device(int dst_block) const {
    if (!d_mailbox_ || dst_block < 0 || dst_block >= static_cast<int>(header_.n_blocks)) return nullptr;
    return d_mailbox_ + dst_block;
}

bool ExpertPredictor::start_prefetch_worker(PrefetchTarget target, std::string& err) {
    if (!loaded_) {
        err = "ExpertPredictor: load weights before starting prefetch worker";
        return false;
    }
    stop_prefetch_worker();
    target_ = std::move(target);

    cudaStream_t st = nullptr;
    if (cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) != cudaSuccess) {
        err = "ExpertPredictor: failed to create non-blocking DMA stream";
        return false;
    }
    prefetch_stream_ = st;

    constexpr int kEventPoolSize = 128;
    event_pool_.resize(kEventPoolSize, nullptr);
    for (int i = 0; i < kEventPoolSize; ++i) {
        cudaEvent_t ev = nullptr;
        if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess) {
            err = "ExpertPredictor: failed to create DMA event pool";
            stop_prefetch_worker();
            return false;
        }
        event_pool_[static_cast<std::size_t>(i)] = ev;
    }
    event_cursor_ = 0;
    stop_worker_.store(false, std::memory_order_release);
    worker_running_.store(true, std::memory_order_release);
    worker_ = std::thread(&ExpertPredictor::prefetch_loop, this);
    return true;
}

void ExpertPredictor::stop_prefetch_worker() {
    stop_worker_.store(true, std::memory_order_release);
    if (worker_.joinable()) worker_.join();
    worker_running_.store(false, std::memory_order_release);
    if (prefetch_stream_) {
        cudaStreamSynchronize(static_cast<cudaStream_t>(prefetch_stream_));
        cudaStreamDestroy(static_cast<cudaStream_t>(prefetch_stream_));
        prefetch_stream_ = nullptr;
    }
    for (void* p : event_pool_) {
        if (p) cudaEventDestroy(static_cast<cudaEvent_t>(p));
    }
    event_pool_.clear();
    std::lock_guard<std::mutex> lk(inflight_mu_);
    inflight_.clear();
}

void ExpertPredictor::process_mailbox_slot(int dst_block, const ExpertNetMailboxSlot& snap) {
    {
        std::lock_guard<std::mutex> lk(stats_mu_);
        ++stats_.predictions_issued;
    }
    if (!cfg_.enable_prefetch) return;
    if (target_.advise) {
        target_.advise(dst_block, snap);
        return;
    }
    if (!target_.enqueue_dma) return;

    int enqueued = 0;
    const int n = std::min(snap.count, kExpertNetMaxTopK);
    for (int i = 0; i < n && enqueued < cfg_.max_prefetch_per_layer; ++i) {
        const int expert = snap.ids[i];
        const float prob = snap.probs[i];
        {
            std::lock_guard<std::mutex> lk(stats_mu_);
            ++stats_.candidates_evaluated;
        }
        if (expert < 0 || expert >= static_cast<int>(header_.n_experts)) continue;
        if (prob < cfg_.prob_threshold) {
            std::lock_guard<std::mutex> lk(stats_mu_);
            ++stats_.skipped_low_conf;
            continue;
        }
        if (target_.is_resident && target_.is_resident(dst_block, expert)) {
            std::lock_guard<std::mutex> lk(stats_mu_);
            ++stats_.skipped_resident;
            continue;
        }
        bool already = false;
        {
            std::lock_guard<std::mutex> lk(inflight_mu_);
            for (const auto& e : inflight_) {
                if (e.block == dst_block && e.expert == expert && !e.consumed) {
                    already = true;
                    break;
                }
            }
        }
        if (already) {
            std::lock_guard<std::mutex> lk(stats_mu_);
            ++stats_.skipped_inflight;
            continue;
        }

        void* ev = event_pool_[event_cursor_ % event_pool_.size()];
        ++event_cursor_;
        const std::size_t bytes = target_.enqueue_dma(dst_block, expert, prob, prefetch_stream_, ev);
        if (bytes > 0) {
            cudaEventRecord(static_cast<cudaEvent_t>(ev), static_cast<cudaStream_t>(prefetch_stream_));
            {
                std::lock_guard<std::mutex> lk(inflight_mu_);
                if (inflight_.size() >= 256) inflight_.erase(inflight_.begin());
                inflight_.push_back({dst_block, expert, ev, false, false, false});
            }
            {
                std::lock_guard<std::mutex> lk(stats_mu_);
                ++stats_.prefetch_enqueued;
                stats_.prefetch_bytes_h2d += bytes;
            }
            ++enqueued;
        }
    }
}

void ExpertPredictor::prefetch_loop() {
    cudaSetDevice(device_id_);
    unsigned spins = 0;
    while (!stop_worker_.load(std::memory_order_acquire)) {
        bool any = false;
        for (uint32_t b = 0; b < header_.n_blocks; ++b) {
            ExpertNetMailboxSlot snap{};
            uint32_t ep = 0;
            int cnt = 0;
            if (poll_prediction(static_cast<int>(b), seen_epochs_[b], ep, cnt, snap.ids, snap.probs)) {
                seen_epochs_[b] = ep;
                snap.epoch = ep;
                snap.dst_block = static_cast<int32_t>(b);
                snap.count = cnt;
                process_mailbox_slot(static_cast<int>(b), snap);
                any = true;
            }
        }
        {
            std::lock_guard<std::mutex> lk(inflight_mu_);
            for (auto& e : inflight_) {
                if (!e.landed && e.event && cudaEventQuery(static_cast<cudaEvent_t>(e.event)) == cudaSuccess) {
                    e.landed = true;
                    if (target_.on_landed) target_.on_landed(e.block, e.expert);
                }
            }
        }
        if (any) {
            spins = 0;
        } else if (++spins < 2048u) {
#if defined(__x86_64__) || defined(__i386__)
            __builtin_ia32_pause();
#endif
        } else {
            spins = 0;
            std::this_thread::yield();
        }
    }
}

int ExpertPredictor::query_prefetch_status(int dst_block, int expert, bool wait_if_inflight) {
    void* ev_to_wait = nullptr;
    {
        std::lock_guard<std::mutex> lk(inflight_mu_);
        for (auto& e : inflight_) {
            if (e.block == dst_block && e.expert == expert && !e.consumed) {
                if (e.landed || (e.event && cudaEventQuery(static_cast<cudaEvent_t>(e.event)) == cudaSuccess)) {
                    e.landed = true;
                    e.consumed = true;
                    e.hit_was_ready = true;
                    return 2;
                }
                if (wait_if_inflight) {
                    ev_to_wait = e.event;
                    e.consumed = true;
                    e.hit_was_ready = false;
                    break;
                }
                return 1;
            }
        }
    }
    if (ev_to_wait) {
        cudaEventSynchronize(static_cast<cudaEvent_t>(ev_to_wait));
        return 1;
    }
    return 0;
}

void ExpertPredictor::observe_real_routing(int dst_block, const int32_t* true_ids, int n_true) {
    if (!loaded_ || !true_ids || n_true <= 0 || dst_block < 0 || dst_block >= static_cast<int>(header_.n_blocks)) {
        return;
    }
    int pred_ids[kExpertNetMaxTopK] = {};
    int pred_cnt = 0;
    if (h_mailbox_) {
        const ExpertNetMailboxSlot& slot = h_mailbox_[dst_block];
        if (__atomic_load_n(&slot.epoch, __ATOMIC_ACQUIRE) > 0) {
            pred_cnt = std::min(static_cast<int>(slot.count), kExpertNetMaxTopK);
            for (int i = 0; i < pred_cnt; ++i) pred_ids[i] = slot.ids[i];
        }
    }

    uint64_t hits = 0;
    for (int j = 0; j < n_true; ++j) {
        const int e = true_ids[j];
        for (int p = 0; p < pred_cnt; ++p) {
            if (pred_ids[p] == e) { ++hits; break; }
        }
        // If caller hasn't queried this expert yet, consume it now for accurate telemetry.
        query_prefetch_status(dst_block, e, true);
    }

    uint64_t ready = 0;
    uint64_t inflight_hits = 0;
    uint64_t unused = 0;
    {
        std::lock_guard<std::mutex> lk(inflight_mu_);
        auto it = inflight_.begin();
        while (it != inflight_.end()) {
            if (it->block == dst_block) {
                if (it->consumed) {
                    if (it->hit_was_ready) ++ready;
                    else ++inflight_hits;
                } else {
                    ++unused;
                }
                it = inflight_.erase(it);
            } else {
                ++it;
            }
        }
    }

    std::lock_guard<std::mutex> lk(stats_mu_);
    stats_.online_true_picks += static_cast<uint64_t>(n_true);
    stats_.online_predicted_hits += hits;
    stats_.prefetch_hits_ready += ready;
    stats_.prefetch_hits_inflight += inflight_hits;
    stats_.prefetch_unused += unused;
}

PredictorStats ExpertPredictor::stats() const {
    std::lock_guard<std::mutex> lk(stats_mu_);
    return stats_;
}

std::string ExpertPredictor::report() const {
    const PredictorStats s = stats();
    const double recall = s.online_true_picks > 0
        ? 100.0 * static_cast<double>(s.online_predicted_hits) / static_cast<double>(s.online_true_picks)
        : 0.0;
    std::ostringstream oss;
    oss << "HY4_FLASH_EXPERTNET"
        << " variant=" << header_.variant
        << " vram_mb=" << (static_cast<double>(vram_bytes_) / (1024.0 * 1024.0))
        << " topk=" << cfg_.top_k
        << " issued=" << s.predictions_issued
        << " enqueued=" << s.prefetch_enqueued
        << " skip_res=" << s.skipped_resident
        << " skip_conf=" << s.skipped_low_conf
        << " hit_ready=" << s.prefetch_hits_ready
        << " hit_inflight=" << s.prefetch_hits_inflight
        << " unused=" << s.prefetch_unused
        << " h2d_mb=" << (static_cast<double>(s.prefetch_bytes_h2d) / (1024.0 * 1024.0))
        << " recall_pct=" << recall;
    return oss.str();
}

// --- ExpertTraceDumper ---

ExpertTraceDumper::~ExpertTraceDumper() {
    close();
}

bool ExpertTraceDumper::open(const std::string& path, int max_tokens) {
    std::lock_guard<std::mutex> lk(mu_);
    if (fp_) { std::fclose(static_cast<std::FILE*>(fp_)); fp_ = nullptr; }
    fp_ = std::fopen(path.c_str(), "wb");
    max_tokens_ = max_tokens > 0 ? max_tokens : 20000;
    recorded_positions_ = 0;
    last_pos_counted_ = -1;
    return fp_ != nullptr;
}

void ExpertTraceDumper::close() {
    std::lock_guard<std::mutex> lk(mu_);
    if (fp_) {
        std::fflush(static_cast<std::FILE*>(fp_));
        std::fclose(static_cast<std::FILE*>(fp_));
        fp_ = nullptr;
    }
}

void ExpertTraceDumper::record_block(int block_id,
                                     int base_pos,
                                     const int32_t* host_tokens,
                                     int n_tok,
                                     uint32_t phase,
                                     const float* d_hidden,
                                     int hidden_dim,
                                     const int32_t* d_ids,
                                     int top_k,
                                     void* stream) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!fp_ || !d_hidden || n_tok <= 0 || hidden_dim <= 0) return;
    if (recorded_positions_ >= max_tokens_) return;

    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    h_hidden_f32_.resize(static_cast<std::size_t>(n_tok) * hidden_dim);
    h_hidden_f16_.resize(static_cast<std::size_t>(hidden_dim));
    if (cudaMemcpyAsync(h_hidden_f32_.data(), d_hidden, h_hidden_f32_.size() * sizeof(float),
                        cudaMemcpyDeviceToHost, st) != cudaSuccess) {
        return;
    }
    const bool has_ids = (d_ids != nullptr && top_k > 0);
    if (has_ids) {
        h_ids_.resize(static_cast<std::size_t>(n_tok) * top_k);
        if (cudaMemcpyAsync(h_ids_.data(), d_ids, h_ids_.size() * sizeof(int32_t),
                            cudaMemcpyDeviceToHost, st) != cudaSuccess) {
            return;
        }
    }
    if (cudaStreamSynchronize(st) != cudaSuccess) return;

    std::FILE* f = static_cast<std::FILE*>(fp_);
    for (int t = 0; t < n_tok; ++t) {
        const int pos = base_pos + t;
        if (block_id == 0 && pos != last_pos_counted_) {
            ++recorded_positions_;
            last_pos_counted_ = pos;
        }
        if (recorded_positions_ > max_tokens_) break;

        TraceRecordHeader hdr{};
        hdr.magic = 0x54524331u;
        hdr.block_id = block_id;
        hdr.pos = pos;
        hdr.token_id = host_tokens ? host_tokens[t] : -1;
        hdr.phase = phase;
        hdr.hidden_dim = static_cast<uint32_t>(hidden_dim);
        hdr.top_k = has_ids ? static_cast<uint32_t>(top_k) : 0u;
        hdr.flags = 1u;

        const float* src = h_hidden_f32_.data() + static_cast<std::size_t>(t) * hidden_dim;
        for (int d = 0; d < hidden_dim; ++d) h_hidden_f16_[static_cast<std::size_t>(d)] = float_to_fp16_host(src[d]);

        std::fwrite(&hdr, sizeof(hdr), 1, f);
        std::fwrite(h_hidden_f16_.data(), sizeof(uint16_t), static_cast<std::size_t>(hidden_dim), f);
        if (has_ids) {
            std::fwrite(h_ids_.data() + static_cast<std::size_t>(t) * top_k,
                        sizeof(int32_t), static_cast<std::size_t>(top_k), f);
        }
    }
}

ExpertTraceDumper* ExpertTraceDumper::global_from_env() {
    static std::unique_ptr<ExpertTraceDumper> inst = []() -> std::unique_ptr<ExpertTraceDumper> {
        const char* path = std::getenv("STRATA_HY4_EXPERTNET_TRACE_OUT");
        if (!path || path[0] == '\0') return nullptr;
        int max_tok = 20000;
        if (const char* m = std::getenv("STRATA_HY4_EXPERTNET_TRACE_MAX_TOKENS")) {
            int v = std::atoi(m);
            if (v > 0) max_tok = v;
        }
        auto d = std::make_unique<ExpertTraceDumper>();
        if (!d->open(path, max_tok)) {
            std::fprintf(stderr, "HY4_FLASH_EXPERTNET_TRACE failed to open %s\n", path);
            return nullptr;
        }
        std::fprintf(stderr, "HY4_FLASH_EXPERTNET_TRACE recording to %s (max_tokens=%d)\n", path, max_tok);
        return d;
    }();
    return inst.get();
}

}  // namespace strata::moe
