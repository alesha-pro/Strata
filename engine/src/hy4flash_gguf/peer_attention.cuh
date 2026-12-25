// SPDX-License-Identifier: MIT
#pragma once
#include "peer_attention.hpp"
#include "peer_reduce.cuh"
#include "strata/hy4flash_gguf/kv_cache.hpp"

namespace strata::hy4_flash::peer {

// Each rank receives its own [token][head][channel] slice. Keep all 32
// bits through the scatter and return. No output-channel reduction here.
template<int R>
struct HeadPackets {
    float* q[R];
    float* rope[R];
    char* ring[R];
};

template<int R>
static __global__ void scatter_queries(HeadPackets<R> packet, const float4* q, const float4* rope,
                                        int heads, int rows) {
    const int id = blockIdx.x * blockDim.x + threadIdx.x;
    const int h = id / 64;
    if (h >= rows * heads) return;
    const int width = heads / R;
    const int rank = (h % heads) / width;
    const int local = h / heads * width + h % width;
    reinterpret_cast<float4*>(packet.q[rank])[local*64 + id%64] = q[id];
    if (id%64 < 16)
        reinterpret_cast<float4*>(packet.rope[rank])[local*16 + id%64] = rope[h*16 + id%64];
}

// Copy exactly the union of active sliding windows, even on the first
// graph replay after a deep rewind. The live position is device-resident.
template<int R>
static __global__ void scatter_window(HeadPackets<R> packet, const uint4* lat, const uint4* pe,
                                       const int32_t* pos, int window, int rows, int mask) {
    constexpr int lat4 = 544/16, pe4 = 128/16;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = i / (lat4 + pe4);
    const int from = max(0, pos[0] - window + 1);
    if (t >= rows + pos[0] - from) return;
    const int slot = (from + t) & mask;
    const int j = i % (lat4 + pe4);
    const int off = j < lat4 ? slot*lat4 + j : slot*pe4 + j - lat4;
    const uint4 data = j < lat4 ? lat[off] : pe[off];
    const int dest = off + (j < lat4 ? 0 : (mask + 1)*lat4);
    #pragma unroll
    for (int g = 1; g < R; ++g) reinterpret_cast<uint4*>(packet.ring[g])[dest] = data;
}

static __global__ void gather_heads(float4* out, const float4* in, int rank, int ranks, int width, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[(i / width * ranks + rank) * width + i % width] = in[i];
}

} // namespace strata::hy4_flash::peer
