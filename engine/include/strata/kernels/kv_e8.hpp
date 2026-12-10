// include/strata/kernels/kv_e8.hpp - Resident compressed E8 lattice KV storage with Walsh-Hadamard
// 256-pt rotation and exact FP16 attention sinks (`--kv e8` uniform 3-bit, `--kv e8_asym` K3b/V2b L0..L-3).
//
// Format summary (head_dim = 256, 4 tiles x 64 dims):
//   - 3-bit E8 (`bits == 3`): 4 tiles x 26 B = 104 B/head/cell (4.923x vs FP16, 1.385x smaller than q4_0).
//   - 2-bit E8 (`bits == 2`): 4 tiles x 18 B =  72 B/head/cell (7.111x vs FP16).
//   - Exact FP16 attention sinks (`pos < 4`): 4 KiB/pool (8 KiB/layer), stored already rotated in fwht256
//     coordinates so attention kernels read exact FP16 sinks with zero extra Hadamard transforms.
#pragma once

#include "strata/kernels/qsa.hpp"

#include <cstdint>

#if defined(__CUDACC__)
#include <cuda_fp16.h>
#define STRATA_KVE8_HD __host__ __device__ __forceinline__
#define STRATA_KVE8_DEV __device__ __forceinline__
#else
#define STRATA_KVE8_HD inline
#define STRATA_KVE8_DEV inline
#endif

namespace strata::kernels {

inline constexpr int KV_E8_TILE = 64;
inline constexpr int KV_E8_3B_TILE_BYTES = 26;   // 8 x 3B codes + 2B FP16 scale
inline constexpr int KV_E8_2B_TILE_BYTES = 18;   // 8 x 2B codes + 2B FP16 scale
inline constexpr int KV_E8_SINK_CELLS = 4;

STRATA_KVE8_HD uint64_t kv_e8_bytes_per_head(int head_dim, int bits) {
    return static_cast<uint64_t>(head_dim / KV_E8_TILE) *
           static_cast<uint64_t>(bits == 2 ? KV_E8_2B_TILE_BYTES : KV_E8_3B_TILE_BYTES);
}

STRATA_KVE8_HD uint64_t kv_e8_sink_bytes(const QsaShapes& s) {
    return static_cast<uint64_t>(s.n_head_kv) * KV_E8_SINK_CELLS * static_cast<uint64_t>(s.head_dim) * 2;
}

#if defined(__CUDACC__)

// Conway-Sloane E8 lattice 3-bit and 2-bit 8-D vector unpackers
STRATA_KVE8_DEV void e8_unpack_3bit_vec8(const uint8_t* __restrict__ src, float sc, float* out8) {
    const uint32_t code = static_cast<uint32_t>(src[0]) |
                          (static_cast<uint32_t>(src[1]) << 8) |
                          (static_cast<uint32_t>(src[2]) << 16);
    const int p = static_cast<int>(code & 1u);
    const float half_p = 0.5f * static_cast<float>(p);
    int sum7 = 0;
#pragma unroll
    for (int i = 0; i < 7; ++i) {
        const int hi = static_cast<int>((code >> (1 + 3 * i)) & 7u);
        sum7 += hi;
        out8[i] = (static_cast<float>(hi - 4) + half_p) * sc;
    }
    const int h7 = (static_cast<int>((code >> 22) & 3u) << 1) | (sum7 & 1);
    out8[7] = (static_cast<float>(h7 - 4) + half_p) * sc;
}

STRATA_KVE8_DEV void e8_unpack_2bit_vec8(const uint8_t* __restrict__ src, float sc, float* out8) {
    const uint32_t code = static_cast<uint32_t>(src[0]) | (static_cast<uint32_t>(src[1]) << 8);
    const int p = static_cast<int>(code & 1u);
    const float half_p = 0.5f * static_cast<float>(p);
    int sum7 = 0;
#pragma unroll
    for (int i = 0; i < 7; ++i) {
        const int hi = static_cast<int>((code >> (1 + 2 * i)) & 3u);
        sum7 += hi;
        out8[i] = (static_cast<float>(hi - 2) + half_p) * sc;
    }
    const int h7 = (static_cast<int>((code >> 15) & 1u) << 1) | (sum7 & 1);
    out8[7] = (static_cast<float>(h7 - 2) + half_p) * sc;
}

// Single-coordinate register unpack for V accumulation in qsa_decode_attn (zero FP16 V buffer)
template <int BITS>
STRATA_KVE8_DEV float e8_unpack_coord_t(const uint8_t* __restrict__ row_base, int d) {
    const int tile = d >> 6;
    const int in_tile = d & 63;
    const int vec = in_tile >> 3;
    const int coord = in_tile & 7;
    constexpr int code_bytes = (BITS == 2) ? 16 : 24;
    constexpr int tile_stride = code_bytes + 2;
    const uint8_t* tp = row_base + tile * tile_stride;
    const uint16_t sc_u16 = static_cast<uint16_t>(tp[code_bytes]) |
                            (static_cast<uint16_t>(tp[code_bytes + 1]) << 8);
    const float sc = __half2float(__ushort_as_half(sc_u16));
    if constexpr (BITS == 2) {
        const uint8_t* src = tp + vec * 2;
        const uint32_t code = static_cast<uint32_t>(src[0]) | (static_cast<uint32_t>(src[1]) << 8);
        const float half_p = 0.5f * static_cast<float>(code & 1u);
        int h_c;
        if (coord < 7) {
            h_c = static_cast<int>((code >> (1 + 2 * coord)) & 3u);
        } else {
            int sum7 = 0;
#pragma unroll
            for (int i = 0; i < 7; ++i) sum7 += static_cast<int>((code >> (1 + 2 * i)) & 3u);
            h_c = (static_cast<int>((code >> 15) & 1u) << 1) | (sum7 & 1);
        }
        return (static_cast<float>(h_c - 2) + half_p) * sc;
    } else {
        const uint8_t* src = tp + vec * 3;
        const uint32_t code = static_cast<uint32_t>(src[0]) |
                              (static_cast<uint32_t>(src[1]) << 8) |
                              (static_cast<uint32_t>(src[2]) << 16);
        const float half_p = 0.5f * static_cast<float>(code & 1u);
        int h_c;
        if (coord < 7) {
            h_c = static_cast<int>((code >> (1 + 3 * coord)) & 7u);
        } else {
            int sum7 = 0;
#pragma unroll
            for (int i = 0; i < 7; ++i) sum7 += static_cast<int>((code >> (1 + 3 * i)) & 7u);
            h_c = (static_cast<int>((code >> 22) & 3u) << 1) | (sum7 & 1);
        }
        return (static_cast<float>(h_c - 4) + half_p) * sc;
    }
}

// 8-element contiguous unpack (d0 % 8 == 0) for K dot-product in qsa_decode_attn
template <int BITS>
STRATA_KVE8_DEV void e8_unpack_vec8_at_t(const uint8_t* __restrict__ row_base, int d0, float* out8) {
    const int tile = d0 >> 6;
    const int vec = (d0 & 63) >> 3;
    constexpr int code_bytes = (BITS == 2) ? 16 : 24;
    constexpr int tile_stride = code_bytes + 2;
    const uint8_t* tp = row_base + tile * tile_stride;
    const uint16_t sc_u16 = static_cast<uint16_t>(tp[code_bytes]) |
                            (static_cast<uint16_t>(tp[code_bytes + 1]) << 8);
    const float sc = __half2float(__ushort_as_half(sc_u16));
    if constexpr (BITS == 2) {
        e8_unpack_2bit_vec8(tp + vec * 2, sc, out8);
    } else {
        e8_unpack_3bit_vec8(tp + vec * 3, sc, out8);
    }
}

#endif  // __CUDACC__

/// Append already-rotated (fwht256) K and V into resident paged E8 pools (+ exact FP16 sinks for pos < 4).
void kv_append_e8_steps(uint8_t* k_e8, uint8_t* v_e8, uint16_t* k_sink, uint16_t* v_sink,
                        int k_bits, int v_bits, const int32_t* page_table, const int32_t* step,
                        int step_stride, int n_steps, const float* kcur, const float* vcur,
                        const QsaShapes& s, void* stream, const KvHostPools* host = nullptr);

inline void kv_append_e8_step(uint8_t* k_e8, uint8_t* v_e8, uint16_t* k_sink, uint16_t* v_sink,
                              int k_bits, int v_bits, const int32_t* page_table, const int32_t* step,
                              const float* kcur, const float* vcur, const QsaShapes& s, void* stream,
                              const KvHostPools* host = nullptr) {
    kv_append_e8_steps(k_e8, v_e8, k_sink, v_sink, k_bits, v_bits, page_table, step, 0, 1, kcur, vcur, s, stream, host);
}

/// Batched prefill append for T consecutive rotated cells starting at pos0.
void kv_append_e8(uint8_t* k_e8, uint8_t* v_e8, uint16_t* k_sink, uint16_t* v_sink,
                  int k_bits, int v_bits, const int32_t* page_table, int64_t pos0, int64_t T,
                  const float* K, const float* V, const QsaShapes& s, void* stream,
                  const KvHostPools* host = nullptr, const KvHostPools* stage = nullptr);

/// Gather selected cells into FP16 scratch (non-fused fallback path).
void kv_gather_e8_step(const uint8_t* k_e8, const uint8_t* v_e8, const uint16_t* k_sink, const uint16_t* v_sink,
                       int k_bits, int v_bits, const int32_t* page_table, const int32_t* ids,
                       const int32_t* step, int64_t max_ids, const QsaShapes& s,
                       uint16_t* k_scratch, uint16_t* v_scratch, void* stream);

}  // namespace strata::kernels
