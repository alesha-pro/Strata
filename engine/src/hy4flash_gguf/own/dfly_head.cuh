// SPDX-License-Identifier: MIT
#pragma once
#include "strata/hy4flash_gguf/own_decode.hpp"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cub/block/block_scan.cuh>
#include <cfloat>
#include <stdexcept>
#include <vector>

namespace strata::hy4_flash::sm86::head {

constexpr int D = 3072, V = 120832, N = 512;
constexpr int group = 128, words = D / 16, pitch = own::act_size(D);

__device__ inline float sum32(float x) {
    #pragma unroll
    for (int step = 16; step; step >>= 1) x += __shfl_xor_sync(0xffffffff, x, step);
    return x;
}

// Fit {-3,-1,1,3} * d independently for each 128 weights. One warp
// compresses 32 float4s. Interleave four pairs of bits per byte so a
// mask and shift recover four adjacent channels in dp4a order.
static __global__ void encode(const float4* x, unsigned* q, half* scale) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x, lane = t % 32;
    const auto a = x[t];
    const float f[4] = {a.x, a.y, a.z, a.w};
    float mag = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) mag += fabsf(f[i]);
    float d = sum32(mag) * (0.625f / group);
    #pragma unroll
    for (int it = 0; it < 3; ++it) {
        float xy = 0, yy = 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float y = fabsf(f[i]) > 2*d ? 3.f : 1.f;
            xy += fabsf(f[i]) * y;
            yy += y*y;
        }
        d = sum32(xy) / sum32(yy);
    }
    if (!lane) scale[t / 32] = __float2half_rn(d);
    unsigned code = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        unsigned c = fabsf(f[i]) > 2*d ? 3 : 2;
        code |= (f[i] < 0 ? 3 - c : c) << (8*i + 2*(lane%4));
    }
    code |= __shfl_xor_sync(0xffffffff, code, 1);
    code |= __shfl_xor_sync(0xffffffff, code, 2);
    if (lane % 4 == 0) q[t / 4] = code;
}

template<int C>
static __global__ void project(const unsigned* q, const half* scale, const char* x, float* scores) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x, row = t / 32, lane = t % 32;
    float sum[C] = {};
    #pragma unroll 2
    for (int j = lane; j < words; j += 32) {
        unsigned b = q[row * words + j];
        float d = __half2float(scale[(row * words + j) / 8]);
        int w[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            unsigned c = (b >> (2*i)) & 0x03030303u;
            w[i] = int((c * 2 + 0x7d7d7d7du) ^ 0x80808080u);
        }
        #pragma unroll
        for (int c = 0; c < C; ++c) {
            const char* a = x + c * pitch;
            const int4 v = reinterpret_cast<const int4*>(a)[j];
            int dot = __dp4a(v.x, w[0], 0);
            dot = __dp4a(v.y, w[1], dot);
            dot = __dp4a(v.z, w[2], dot);
            dot = __dp4a(v.w, w[3], dot);
            sum[c] += float(dot) * (d * reinterpret_cast<const float*>(a + D)[j / 2]);
        }
    }
    #pragma unroll
    for (int c = 0; c < C; ++c) {
        float s = sum32(sum[c]);
        if (!lane) scores[c * V + row] = s;
    }
}

static __global__ void gather_bf16(const int4* w, const int* ids, int4* out) {
    for (int i = threadIdx.x; i < D/8; i += blockDim.x)
        out[blockIdx.x * (D/8) + i] = w[ids[blockIdx.x] * (D/8) + i];
}

// Keep nonfinite values visible to the existing per-slot health check.
static __global__ void clear_scores(float* scores) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (isfinite(scores[i])) scores[i] = -FLT_MAX;
}
static __global__ void scatter(const int* ids, const float* exact, const float* lc, float* scores) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (isfinite(scores[ids[i]])) scores[ids[i]] = __fadd_rn(exact[i], lc[ids[i]]);
}

// Select the Nth largest binary32 key, then compact its superlevel set.
// This avoids four whole-vocabulary CUB sort-and-scatter passes per slot.
// All sizes, including the tie path, stay fixed under graph replay.
constexpr int tiles = V / 256;
static_assert(V % 256 == 0 && tiles <= 512);
struct Threshold {
    unsigned prefix;
    int rank, written;
    int hist[2048], ties[tiles], tied_ids[V];
};

__device__ inline unsigned key(float x) {
    unsigned b = x == 0.f ? 0u : __float_as_uint(x);
    return b ^ (b >> 31 ? 0xffffffffu : 0x80000000u);
}

template<int Shift, int Bits>
static __global__ void histogram(const float* scores, Threshold* t) {
    const unsigned u = key(scores[blockIdx.x * 256 + threadIdx.x]);
    constexpr unsigned mask = (1u << Bits) - 1;
    if constexpr (Shift + Bits < 32) {
        if ((u & (~0u << (Shift + Bits))) != t->prefix) return;
    }
    int digit = (u >> Shift) & mask;
    const unsigned peers = __match_any_sync(__activemask(), digit);
    if ((threadIdx.x % 32) == __ffs(peers) - 1) atomicAdd(t->hist + digit, __popc(peers));
}

template<int Shift, int Bits>
static __global__ void refine(Threshold* t) {
    using Scan = cub::BlockScan<int, 512>;
    __shared__ typename Scan::TempStorage tmp;
    constexpr int items = (1 << Bits) / 512;
    const int first = (1 << Bits) - 1 - threadIdx.x * items;
    const int target = Shift + Bits == 32 ? N : t->rank;
    int counts[items];
    int sum = 0, base;
    #pragma unroll
    for (int i = 0; i < items; ++i) {
        counts[i] = t->hist[first - i];
        t->hist[first - i] = 0;
        sum += counts[i];
    }
    Scan(tmp).ExclusiveSum(sum, base);
    // Every thread has read the old rank before the winner updates it.
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < items; ++i) {
        if (base < target && target <= base + counts[i]) {
            unsigned bits = unsigned(first - i) << Shift;
            t->prefix = Shift + Bits == 32 ? bits : t->prefix | bits;
            t->rank = target - base;
            t->written = 0;
        }
        base += counts[i];
    }
}

static __global__ void compact(const float* scores, Threshold* t, int* ids) {
    using Scan = cub::BlockScan<int, 256>;
    __shared__ typename Scan::TempStorage tmp;
    __shared__ int offset;
    int i = blockIdx.x * 256 + threadIdx.x;
    unsigned u = key(scores[i]), cut = t->prefix;
    int pos, total;
    Scan(tmp).ExclusiveSum((int(u > cut) << 16) + int(u == cut), pos, total);
    if (!threadIdx.x) {
        offset = total >> 16 ? atomicAdd(&t->written, total >> 16) : 0;
        t->ties[blockIdx.x] = total & 65535;
    }
    __syncthreads();
    if (u > cut) ids[offset + (pos >> 16)] = i;
    if (u == cut) t->tied_ids[blockIdx.x * 256 + (pos & 65535)] = i;
}

static __global__ void finish_ties(const Threshold* t, int* ids) {
    using Scan = cub::BlockScan<int, 512>;
    __shared__ typename Scan::TempStorage tmp;
    const int b = threadIdx.x;
    const int count = b < tiles ? t->ties[b] : 0;
    int offset;
    Scan(tmp).ExclusiveSum(count, offset);
    // Ties at the threshold consume the final slots in ascending token ID.
    for (int i = 0; i < count && i + offset < t->rank; ++i)
        ids[N - t->rank + offset + i] = t->tied_ids[b * 256 + i];
}

inline void select(const float* scores, Threshold* t, int* ids, cudaStream_t s) {
    histogram<21,11><<<tiles,256,0,s>>>(scores, t);
    refine<21,11><<<1,512,0,s>>>(t);
    histogram<10,11><<<tiles,256,0,s>>>(scores, t);
    refine<10,11><<<1,512,0,s>>>(t);
    histogram<0,10><<<tiles,256,0,s>>>(scores, t);
    refine<0,10><<<1,512,0,s>>>(t);
    compact<<<tiles,256,0,s>>>(scores, t, ids);
    finish_ties<<<1,512,0,s>>>(t, ids);
}

struct Head {
    unsigned* q = nullptr;
    half* scales = nullptr;
    int *selected = nullptr, *reference = nullptr;
    float *keys = nullptr, *shadow = nullptr;
    void* bf16 = nullptr;
    Threshold* threshold = nullptr;

    void reserve(std::vector<std::pair<void**, size_t>>& plan, int type, int slots, bool audit) {
        plan.push_back({(void**)&q, V * words * sizeof(unsigned)});
        plan.push_back({(void**)&scales, V * (D/group) * sizeof(half)});
        plan.push_back({(void**)&selected, N * sizeof(int)});
        plan.push_back({(void**)&keys, N * sizeof(float)});
        plan.push_back({(void**)&threshold, sizeof(Threshold)});
        if (type == own::kTypeBF16) plan.push_back({&bf16, N * D * sizeof(uint16_t)});
        if (audit) {
            plan.push_back({(void**)&shadow, V * slots * sizeof(float)});
            plan.push_back({(void**)&reference, slots * sizeof(int)});
        }
    }

    void build(int type, const void* w, float* scratch, cudaStream_t s) {
        // Reuse the idle logits buffer. Never materialize a full float matrix.
        if (cudaMemsetAsync(threshold, 0, sizeof(Threshold), s) != cudaSuccess)
            throw std::runtime_error("cannot initialize the draft shortlist");
        constexpr int tile = 256;
        static_assert(tile * D <= V * 8 && V % tile == 0);
        for (int row = 0; row < V; row += tile) {
            if (!own::dequant_f32(type, w, row, tile, D, scratch, s))
                throw std::runtime_error("unsupported draft screen input");
            encode<<<tile * D / (4 * 128), 128, 0, s>>>(reinterpret_cast<const float4*>(scratch),
                q + row * words, scales + row * (D/group));
        }
    }

    void screen(int k, const void* x, float* scores, cudaStream_t s) const {
        auto a = static_cast<const char*>(x);
        switch (k) {
            case 1: return project<1><<<V/4,128,0,s>>>(q, scales, a, scores);
            case 2: return project<2><<<V/4,128,0,s>>>(q, scales, a, scores);
            case 3: return project<3><<<V/4,128,0,s>>>(q, scales, a, scores);
            case 4: return project<4><<<V/4,128,0,s>>>(q, scales, a, scores);
            case 5: return project<5><<<V/4,128,0,s>>>(q, scales, a, scores);
            case 6: return project<6><<<V/4,128,0,s>>>(q, scales, a, scores);
            case 7: return project<7><<<V/4,128,0,s>>>(q, scales, a, scores);
            default: throw std::invalid_argument("invalid draft screen width");
        }
    }

    // Select corrected scores, ties by token ID. Only N rows of the original
    // output matrix are revisited, using the same matvec as the full head.
    void rescore(int type, const void* w, const float* h, const void* x, const float* lc,
                 float* scores, cudaStream_t s) {
        select(scores, threshold, selected, s);
        if (bf16) {
            gather_bf16<<<N,128,0,s>>>(static_cast<const int4*>(w), selected, static_cast<int4*>(bf16));
            own::bf16_gemv_cols(h, static_cast<const uint16_t*>(bf16), keys, D, N, 1, s);
        } else {
            own::mmvq_grouped(type, w, own::mmvq_weight_bytes(type, D, 1), x, 0, keys, D, 1, N, s, selected);
        }
        clear_scores<<<V/256,256,0,s>>>(scores);
        scatter<<<N/256,256,0,s>>>(selected, keys, lc, scores);
    }
};
} // namespace strata::hy4_flash::sm86::head
