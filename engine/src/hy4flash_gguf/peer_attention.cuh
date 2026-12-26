// SPDX-License-Identifier: MIT
#pragma once
#include "peer_attention.hpp"
#include "peer_reduce.cuh"
#include "strata/hy4flash_gguf/kv_cache.hpp"

namespace strata::hy4_flash::peer {

static __global__ void sequence_image(const float* x, uint16_t* out, int n) {
    const int i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i < n) out[i] = __half_as_ushort(__float2half_rn(x[i]));
}

// Preserve the gate's FP32 arithmetic and the single FP16 rounding at
// the input to WO. Each rank owns complete rows, including all heads.
static __global__ void gate_sequence(const float* y, const float* gate, uint16_t* out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        out[i] = __half_as_ushort(__float2half_rn(y[i] * __fdividef(1.f, 1.f + __expf(-gate[i]))));
}

// Each rank receives its own [token][head][channel] slice. Keep all 32
// bits through the scatter and return. No output-channel reduction here.
template<int R>
struct HeadPackets {
    float* q[R];
    float* rope[R];
    char* ring[R];
    int32_t* selections[R];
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

// Each CTA owns the same stripes on every launch, including graph
// replay. Its cursor is the start of the last speculative window. Reload
// from there so that rejected proposals are always replaced. A rewind
// beyond that window, or a reset prefix, refreshes every visible row.
constexpr int kMirrorCtas = 32;
struct MirrorSeeds { int end[128]; };
static __global__ void seed_mirrors(int* cursors, MirrorSeeds seeds) {
    cursors[blockIdx.x*kMirrorCtas+threadIdx.x] = seeds.end[blockIdx.x];
}

template<int R>
static __global__ void append_visible(HeadPackets<R> packet, const uint4* lat, const uint4* pe,
                                       const int32_t* pos, int rows, int stride, int ring, int window,
                                       int* cursors, const int32_t* sel, int cells) {
    __shared__ int begin, end;
    if (!threadIdx.x) {
        const int base = pos[0], old = cursors[blockIdx.x];
        begin = max(ring ? max(0,base-window+1) : 0,old > base ? 0 : old);
        end = base+rows;
        cursors[blockIdx.x] = base;
    }
    __syncthreads();
    const int id = int(blockIdx.x*blockDim.x+threadIdx.x);
    const int step = int(gridDim.x*blockDim.x);
    for (int i=id; i<cells; i+=step) {
        const int slot = sel[i];
        #pragma unroll
        for (int g=1; g<R; ++g) packet.selections[g][i] = slot;
    }
    for (int i=id; i<42*(end-begin); i+=step) {
        const int t = begin+i/42;
        const int slot = ring ? t&ring : t;
        const int j = i%42;
        const int offset = j<34 ? slot*34+j : slot*8+j-34;
        const uint4 value = j<34 ? lat[offset] : pe[offset];
        const int dest = offset + (j<34 ? 0 : stride*34);
        #pragma unroll
        for (int g=1; g<R; ++g) {
            reinterpret_cast<uint4*>(packet.ring[g])[dest] = value;
            if (!ring && !j)
                reinterpret_cast<int32_t*>(packet.ring[g]+size_t(stride)*672)[t] = t;
        }
    }
}

// A direct read of a sparse key on another device is repeated for every
// query and head group. Copy each selected slot once instead. Keep the
// physical offsets, list order and rotary positions used by sel_slots_k.
// Deduplication is per launch, so rollbacks need no mirror invalidation.
template<int R>
static __global__ void scatter_visible(HeadPackets<R> packets, const uint4* lat, const uint4* pe,
                                      const int32_t* keys, const int32_t* sel, int cells,
                                      const int32_t* lengths, bool per_query, int live,
                                      int rows, int stride, unsigned* seen) {
    constexpr int lat4 = 544/16, pe4 = 128/16;
    const int lane = threadIdx.x%32;
    const int first = (blockIdx.x*blockDim.x+threadIdx.x)/32;
    const int total = sel ? rows*cells : lengths ? lengths[per_query ? rows-1 : 0] : live;
    for (int i = first; i < total; i += gridDim.x*blockDim.x/32) {
        int slot = i;
        if (sel) {
            if (!lane) {
                const int end = lengths ? lengths[per_query ? i/cells : 0] : live;
                const int pos = sel[i];
                slot = -1;
                if (pos >= 0) {
                    if (pos < end && keys[pos] == pos) slot = pos;
                    else for (int j = 0; j < end; ++j)
                        if (keys[j] == pos) { slot = j; break; }
                }
                if (slot >= 0 && slot < stride) {
                    const unsigned bit = 1u << (slot & 31);
                    if (atomicOr(seen+(slot>>5),bit) & bit) slot = -1;
                }
            }
            slot = __shfl_sync(~0u,slot,0);
        }
        if (unsigned(slot) >= unsigned(stride)) continue;
        #pragma unroll
        for (int j = lane; j < lat4+pe4; j += 32) {
            const int off = j < lat4 ? slot*lat4+j : slot*pe4+j-lat4;
            const uint4 data = j < lat4 ? lat[off] : pe[off];
            const int dst = off + (j < lat4 ? 0 : stride*lat4);
            #pragma unroll
            for (int g = 1; g < R; ++g) reinterpret_cast<uint4*>(packets.ring[g])[dst] = data;
        }
    }
}

static __global__ void gather_heads(float4* out, const float4* in, int rank, int ranks, int width, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[(i / width * ranks + rank) * width + i % width] = in[i];
}

} // namespace strata::hy4_flash::peer
