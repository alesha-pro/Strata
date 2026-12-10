// src/kernels/cuda/kv_e8.cu - Resident compressed E8 lattice KV append and gather kernels.
#include "strata/kernels/kv_e8.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/kv_stream.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace strata::kernels {
namespace {

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "kv_e8: %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

__device__ __forceinline__ void nearest_d8(const float x[8], int z[8]) {
    int sum = 0;
    int worst_i = 0;
    float worst_err = -1.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float r = rintf(x[i]);
        const int ri = static_cast<int>(r);
        z[i] = ri;
        sum += ri;
        const float err = fabsf(x[i] - r);
        if (err > worst_err) { worst_err = err; worst_i = i; }
    }
    if (sum & 1) {
        const float diff = x[worst_i] - static_cast<float>(z[worst_i]);
        z[worst_i] += (diff >= 0.0f) ? 1 : -1;
    }
}

__device__ __forceinline__ void nearest_e8_doubled(const float x[8], int q2[8]) {
    int z0[8], z1[8];
    nearest_d8(x, z0);
    float xs[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) xs[i] = x[i] - 0.5f;
    nearest_d8(xs, z1);

    float d0 = 0.0f, d1 = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float e0 = x[i] - static_cast<float>(z0[i]);
        const float e1 = x[i] - (static_cast<float>(z1[i]) + 0.5f);
        d0 += e0 * e0;
        d1 += e1 * e1;
    }
    if (d0 <= d1) {
#pragma unroll
        for (int i = 0; i < 8; ++i) q2[i] = 2 * z0[i];
    } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) q2[i] = 2 * z1[i] + 1;
    }
}

__device__ __forceinline__ void pack_e8_2bit(const int q2[8], uint8_t dst[2]) {
    const int p = q2[0] & 1;
    int h[8];
    int sum_h = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        int v = (q2[i] - p) >> 1;
        if (v < -2) v = -2;
        if (v > 1) v = 1;
        h[i] = v + 2;
        sum_h += h[i];
    }
    if (sum_h & 1) h[7] ^= 1;
    uint32_t code = static_cast<uint32_t>(p);
#pragma unroll
    for (int i = 0; i < 7; ++i) code |= (static_cast<uint32_t>(h[i] & 3) << (1 + 2 * i));
    code |= (static_cast<uint32_t>((h[7] >> 1) & 1) << 15);
    dst[0] = static_cast<uint8_t>(code & 0xFFu);
    dst[1] = static_cast<uint8_t>((code >> 8) & 0xFFu);
}

__device__ __forceinline__ void pack_e8_3bit(const int q2[8], uint8_t dst[3]) {
    const int p = q2[0] & 1;
    int h[8];
    int sum_h = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        int v = (q2[i] - p) >> 1;
        if (v < -4) v = -4;
        if (v > 3) v = 3;
        h[i] = v + 4;
        sum_h += h[i];
    }
    if (sum_h & 1) h[7] ^= 1;
    uint32_t code = static_cast<uint32_t>(p);
#pragma unroll
    for (int i = 0; i < 7; ++i) code |= (static_cast<uint32_t>(h[i] & 7) << (1 + 3 * i));
    code |= (static_cast<uint32_t>((h[7] >> 1) & 3) << 22);
    dst[0] = static_cast<uint8_t>(code & 0xFFu);
    dst[1] = static_cast<uint8_t>((code >> 8) & 0xFFu);
    dst[2] = static_cast<uint8_t>((code >> 16) & 0xFFu);
}

// Quantize one 64-element tile (blockDim.x == 64) of already-rotated float values into 26B (3b) or 18B (2b)
__device__ __forceinline__ void encode_e8_tile64_to_dst(
    const float* __restrict__ src64,
    uint8_t* __restrict__ dst_tile,
    int tid,
    int bits
) {
    __shared__ float s[64];
    __shared__ float s_abs[64];
    __shared__ float s_scale;

    const float val = src64[tid];
    s[tid] = val;
    s_abs[tid] = fabsf(val);
    __syncthreads();
    for (int off = 32; off > 0; off >>= 1) {
        if (tid < off) s_abs[tid] = fmaxf(s_abs[tid], s_abs[tid + off]);
        __syncthreads();
    }

    const int code_bytes = (bits == 2) ? 16 : 24;
    if (tid == 0) {
        const float max_v = fmaxf(s_abs[0], 1e-6f);
        const float mult = (bits == 2) ? 0.52f : 0.28f;
        const __half sc_h = __float2half(max_v * mult);
        const uint16_t sc_u16 = *reinterpret_cast<const uint16_t*>(&sc_h);
        dst_tile[code_bytes] = static_cast<uint8_t>(sc_u16 & 0xFFu);
        dst_tile[code_bytes + 1] = static_cast<uint8_t>((sc_u16 >> 8) & 0xFFu);
        s_scale = fmaxf(__half2float(sc_h), 1e-6f);
    }
    __syncthreads();

    if (tid < 8) {
        const float inv_sc = 1.0f / s_scale;
        float x[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) x[i] = s[tid * 8 + i] * inv_sc;
        int q2[8];
        nearest_e8_doubled(x, q2);
        if (bits == 2) {
            pack_e8_2bit(q2, dst_tile + tid * 2);
        } else {
            pack_e8_3bit(q2, dst_tile + tid * 3);
        }
    }
}

// One block (64 threads) = one 64-elem tile of one KV head of K (plane 0) or V (plane 1) for step_idx.
__global__ void kv_append_e8_kernel(
    uint8_t* __restrict__ k_e8, uint8_t* __restrict__ v_e8,
    uint16_t* __restrict__ k_sink, uint16_t* __restrict__ v_sink,
    int k_bits, int v_bits,
    const int32_t* __restrict__ table, const int32_t* __restrict__ step,
    int step_stride, int planes,
    const float* __restrict__ kcur, const float* __restrict__ vcur,
    int kv_heads, int head_dim, int page_size, KvHostPools host
) {
    const int step_idx = static_cast<int>(blockIdx.z / static_cast<unsigned>(planes));
    const bool is_v = (blockIdx.z % static_cast<unsigned>(planes)) == 1u;
    const long long pos = static_cast<long long>(__ldg(step + static_cast<long long>(step_idx) * step_stride + kStepPos));
    const int h = blockIdx.x;
    const int tile = blockIdx.y;   // 0..(head_dim/64 - 1)
    const int tid = threadIdx.x;   // 0..63
    const int bits = is_v ? v_bits : k_bits;
    const int tile_stride = (bits == 2) ? KV_E8_2B_TILE_BYTES : KV_E8_3B_TILE_BYTES;
    const int bytes_per_head = (head_dim / KV_E8_TILE) * tile_stride;

    const long long src_off = static_cast<long long>(step_idx) * kv_heads * head_dim + h * head_dim + tile * KV_E8_TILE;
    const float* src64 = (is_v ? vcur : kcur) + src_off;

    // Preserve exact FP16 rotated attention sinks for pos < 4!
    uint16_t* sink_buf = is_v ? v_sink : k_sink;
    if (pos < KV_E8_SINK_CELLS && sink_buf != nullptr) {
        const long long sink_off = (static_cast<long long>(h) * KV_E8_SINK_CELLS + pos) * head_dim + tile * KV_E8_TILE + tid;
        sink_buf[sink_off] = f16_from_f32(src64[tid]);
    }

    const long long page = static_cast<long long>(table[pos / page_size]);
    uint8_t* pool = is_v ? v_e8 : k_e8;
    if (page >= 0 && pool != nullptr) {
        const long long row = (page * kv_heads + h) * page_size + (pos % page_size);
        encode_e8_tile64_to_dst(src64, pool + row * bytes_per_head + tile * tile_stride, tid, bits);
    }
    uint8_t* hpool = is_v ? host.v_q4 : host.k_q4;
    if (hpool != nullptr) {
        const long long row_id = ((pos / page_size) * kv_heads + h) * page_size + (pos % page_size);
        encode_e8_tile64_to_dst(src64, hpool + row_id * bytes_per_head + tile * tile_stride, tid, bits);
    }
}

__global__ void kv_append_e8_batch_kernel(
    uint8_t* __restrict__ k_e8, uint8_t* __restrict__ v_e8,
    uint16_t* __restrict__ k_sink, uint16_t* __restrict__ v_sink,
    int bits,
    const int32_t* __restrict__ table, int64_t pos0,
    const float* __restrict__ K, const float* __restrict__ V,
    int kv_heads, int head_dim, int page_size, int is_v_grid,
    KvHostPools host, KvHostPools stage
) {
    const long long t = blockIdx.x;
    const long long pos = pos0 + t;
    const int h = blockIdx.y;
    const int tile = blockIdx.z;
    const int tid = threadIdx.x;
    const bool is_v = is_v_grid != 0;
    const int tile_stride = (bits == 2) ? KV_E8_2B_TILE_BYTES : KV_E8_3B_TILE_BYTES;
    const int bytes_per_head = (head_dim / KV_E8_TILE) * tile_stride;

    const float* src64 = (is_v ? V : K) + t * (kv_heads * head_dim) + h * head_dim + tile * KV_E8_TILE;

    uint16_t* sink_buf = is_v ? v_sink : k_sink;
    if (pos < KV_E8_SINK_CELLS && sink_buf != nullptr) {
        const long long sink_off = (static_cast<long long>(h) * KV_E8_SINK_CELLS + pos) * head_dim + tile * KV_E8_TILE + tid;
        sink_buf[sink_off] = f16_from_f32(src64[tid]);
    }

    const long long page = static_cast<long long>(table[pos / page_size]);
    const long long row_id = ((pos / page_size) * kv_heads + h) * page_size + (pos % page_size);
    uint8_t* pool = is_v ? v_e8 : k_e8;
    if (page >= 0 && pool != nullptr) {
        const long long row = (page * kv_heads + h) * page_size + (pos % page_size);
        encode_e8_tile64_to_dst(src64, pool + row * bytes_per_head + tile * tile_stride, tid, bits);
    }
    uint8_t* hpool = is_v ? host.v_q4 : host.k_q4;
    if (hpool != nullptr) {
        encode_e8_tile64_to_dst(src64, hpool + row_id * bytes_per_head + tile * tile_stride, tid, bits);
    }
    uint8_t* spool = is_v ? stage.v_q4 : stage.k_q4;
    if (spool != nullptr) {
        encode_e8_tile64_to_dst(src64, spool + row_id * bytes_per_head + tile * tile_stride, tid, bits);
    }
}

__global__ void kv_gather_e8_kernel(
    const uint8_t* __restrict__ k_e8, const uint8_t* __restrict__ v_e8,
    const uint16_t* __restrict__ k_sink, const uint16_t* __restrict__ v_sink,
    int k_bits, int v_bits,
    const int32_t* __restrict__ table, const int32_t* __restrict__ ids,
    const int32_t* __restrict__ step, int kv_heads, int head_dim, int page_size,
    uint16_t* __restrict__ k_scratch, uint16_t* __restrict__ v_scratch
) {
    const long long n_ids = static_cast<long long>(__ldg(step + kStepWidth));
    const long long id = blockIdx.x;
    const int h = blockIdx.y;
    const int d = threadIdx.x;  // 0..255
    if (id >= n_ids || d >= head_dim) return;

    const int cell = ids[id];
    const long long dst_off = (id * kv_heads + h) * head_dim + d;
    if (cell < KV_E8_SINK_CELLS && k_sink && v_sink) {
        const long long sink_off = (static_cast<long long>(h) * KV_E8_SINK_CELLS + cell) * head_dim + d;
        k_scratch[dst_off] = k_sink[sink_off];
        v_scratch[dst_off] = v_sink[sink_off];
        return;
    }

    const long long page = static_cast<long long>(table[cell / page_size]);
    const long long row = (page * kv_heads + h) * page_size + (cell % page_size);
    const int k_bph = static_cast<int>(kv_e8_bytes_per_head(head_dim, k_bits));
    const int v_bph = static_cast<int>(kv_e8_bytes_per_head(head_dim, v_bits));
    const float kv = (k_bits == 2) ? e8_unpack_coord_t<2>(k_e8 + row * k_bph, d)
                                   : e8_unpack_coord_t<3>(k_e8 + row * k_bph, d);
    const float vv = (v_bits == 2) ? e8_unpack_coord_t<2>(v_e8 + row * v_bph, d)
                                   : e8_unpack_coord_t<3>(v_e8 + row * v_bph, d);
    k_scratch[dst_off] = f16_from_f32(kv);
    v_scratch[dst_off] = f16_from_f32(vv);
}

void need_256(const QsaShapes& s, const char* what) {
    if (s.head_dim != 256) {
        std::fprintf(stderr, "%s: head_dim must be 256\n", what);
        std::exit(1);
    }
}

}  // namespace

void kv_append_e8_steps(uint8_t* k_e8, uint8_t* v_e8, uint16_t* k_sink, uint16_t* v_sink,
                        int k_bits, int v_bits, const int32_t* page_table, const int32_t* step,
                        int step_stride, int n_steps, const float* kcur, const float* vcur,
                        const QsaShapes& s, void* stream, const KvHostPools* host) {
    if (n_steps <= 0) return;
    need_256(s, "kv_append_e8");
    const int planes = (v_e8 == nullptr || (v_e8 == k_e8 && vcur == kcur)) ? 1 : 2;
    const dim3 grid((unsigned) s.n_head_kv, (unsigned) (s.head_dim / KV_E8_TILE), (unsigned) (n_steps * planes));
    kv_append_e8_kernel<<<grid, KV_E8_TILE, 0, (cudaStream_t) stream>>>(
        k_e8, v_e8, k_sink, v_sink, k_bits, v_bits, page_table, step, step_stride, planes,
        kcur, vcur, (int) s.n_head_kv, (int) s.head_dim, (int) s.page_size, host ? *host : KvHostPools{});
    check("kv_append_e8_steps launch");
}

void kv_append_e8(uint8_t* k_e8, uint8_t* v_e8, uint16_t* k_sink, uint16_t* v_sink,
                  int k_bits, int v_bits, const int32_t* page_table, int64_t pos0, int64_t T,
                  const float* K, const float* V, const QsaShapes& s, void* stream,
                  const KvHostPools* host, const KvHostPools* stage) {
    if (T <= 0) return;
    need_256(s, "kv_append_e8");
    const dim3 grid((unsigned) T, (unsigned) s.n_head_kv, (unsigned) (s.head_dim / KV_E8_TILE));
    cudaStream_t cs = (cudaStream_t) stream;
    const KvHostPools h = host ? *host : KvHostPools{}, st = stage ? *stage : KvHostPools{};
    kv_append_e8_batch_kernel<<<grid, KV_E8_TILE, 0, cs>>>(
        k_e8, v_e8, k_sink, v_sink, k_bits, page_table, pos0, K, V,
        (int) s.n_head_kv, (int) s.head_dim, (int) s.page_size, 0, h, st);
    kv_append_e8_batch_kernel<<<grid, KV_E8_TILE, 0, cs>>>(
        k_e8, v_e8, k_sink, v_sink, v_bits, page_table, pos0, K, V,
        (int) s.n_head_kv, (int) s.head_dim, (int) s.page_size, 1, h, st);
    check("kv_append_e8 batch launch");
}

void kv_gather_e8_step(const uint8_t* k_e8, const uint8_t* v_e8, const uint16_t* k_sink, const uint16_t* v_sink,
                       int k_bits, int v_bits, const int32_t* page_table, const int32_t* ids,
                       const int32_t* step, int64_t max_ids, const QsaShapes& s,
                       uint16_t* k_scratch, uint16_t* v_scratch, void* stream) {
    if (max_ids <= 0) return;
    need_256(s, "kv_gather_e8");
    const dim3 grid((unsigned) max_ids, (unsigned) s.n_head_kv);
    kv_gather_e8_kernel<<<grid, (unsigned) s.head_dim, 0, (cudaStream_t) stream>>>(
        k_e8, v_e8, k_sink, v_sink, k_bits, v_bits, page_table, ids, step,
        (int) s.n_head_kv, (int) s.head_dim, (int) s.page_size, k_scratch, v_scratch);
    check("kv_gather_e8 launch");
}

}  // namespace strata::kernels
