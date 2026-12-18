#pragma once
#include "nc_mxfp4_tc_sm86.cuh"

namespace strata::nemochonk::sm86::decode {
using namespace mx;
template <bool Stream> __device__ __forceinline__ uint4 read_weight(const uint4 *src) {
    if constexpr (!Stream) return *src;
    uint4 z;
    asm("ld.global.cs.v4.u32 {%0,%1,%2,%3},[%4];" : "=r"(z.x), "=r"(z.y), "=r"(z.z), "=r"(z.w) : "l"(src));
    return z;
}
// PRMT bit 3 selects byte sign extension. Both sources contain 0x80,
// so selected bytes are 0x80 (positive) or 0xff (negative).
__device__ __forceinline__ float dot8(unsigned word, uint4 x) {
    float sum = 0;
#pragma unroll
    for (int j = 0; j < 2; j++) {
        unsigned n = word >> (16 * j), k = n & 0x7777;
        unsigned lo = perm(0x40008000, 0x4000c080, k);
        unsigned hi = perm(0x40403f00, 0x41414040, k);
        unsigned sign = perm(0x80808080, 0x80808080, n);
        hi |= (sign << 1) & 0x80808080;
#pragma unroll
        for (int u = 0; u < 2; u++) {
            unsigned p = __byte_perm(lo, hi, u ? 0x7362 : 0x5140);
            unsigned b = reinterpret_cast<unsigned *>(&x)[2 * j + u];
            sum = fmaf(__uint_as_float(p << 16), __uint_as_float(b << 16), sum);
            sum = fmaf(__uint_as_float(p & 0xffff0000), __uint_as_float(b & 0xffff0000), sum);
        }
    }
    return sum;
}
__device__ __forceinline__ int raw4(unsigned x) {
    unsigned d;
    asm("{ .reg .b32 p,n,c,y,z; xor.b32 c,%1,0x8888;"
        "prmt.b32 p,0x03020100,0x0c080604,%1; prmt.b32 n,0x7d7e7f00,0x74787a7c,c;"
        "or.b32 y,p,n; shl.b32 z,y,1; lop3.b32 %0,y,z,0x80808080,0xf8; }"
        : "=r"(d)
        : "r"(x));
    return int(d);
}
__device__ __forceinline__ int idot(uint4 b, int at, const Q8 *q) {
    int d = 0;
#pragma unroll
    for (int i = 0; i < 8; i++)
        d = __dp4a(raw4(reinterpret_cast<unsigned *>(&b)[i / 2] >> (16 * (i % 2))), q[at].q[i], d);
    return d;
}
template <bool Q, bool Round = false>
__device__ __forceinline__ float block_dot(uint4 b, int at, const B *x, const Q8 *q, const float *sx, float s) {
    if constexpr (Q) {
        int d = idot(b, at, q);
        if constexpr (Round) return __fmul_rn(float(d), s * sx[at]);
        return d * (s * sx[at]);
    } else {
        const uint4 *a = reinterpret_cast<const uint4 *>(x) + at * 4;
        return (dot8(b.x, a[0]) + dot8(b.y, a[1]) + dot8(b.z, a[2]) + dot8(b.w, a[3])) * s;
    }
}
// K=768: 8 lanes each visit 3 blocks, or 32 lanes combine the 3
// partials with two shuffles. K=1024: 32 lanes or two 16-lane halves.
// The order within each reduction matches the batched reference.
template <bool Down, bool Q, bool Stream, int Lanes, int M, bool Fuse = false, bool Local = false, int Mode = 0>
static __global__ void op(const B *x, Pool pool, const int *ids, const float *wt, Work z, float *y, int T,
                          float clamp) {
    constexpr int G = Down ? 32 : 24;
    static_assert(!Fuse || (M == 1 && Down));
    int lane = threadIdx.x % Lanes;
    int slot = Fuse ? blockIdx.y * 10 + threadIdx.x / Lanes : blockIdx.y;
    if constexpr (Mode & 2) {
        static_assert(M == 4 && !Fuse);
        // Coprime permutation to separate adjacent long-running experts.
        slot = slot * 13 % 40;
    }
    int row = Fuse ? blockIdx.x : blockIdx.x * (blockDim.x / Lanes) + threadIdx.x / Lanes;
    // Only the explicit coalescing schedule consumes the Wave 3 tile buffer.
    const Tile &tile = z.tiles[slot];
    static_assert((Down && (Lanes == 16 || Lanes == 32)) || (!Down && (Lanes == 8 || Lanes == 32)));
    static_assert(!Local || M == 4);
    int n = M == 1 ? 1 : (Local ? 0 : tile.n);
    unsigned long long mask = 0;
    if constexpr (Local) {
        // 40 routes in two ballots. The first matching CTA owns every occurrence.
        int id = ids[slot], l = threadIdx.x % 32;
        unsigned lo = __ballot_sync(~0u, ids[l] == id);
        unsigned hi = __ballot_sync(~0u, l < 8 && ids[l + 32] == id);
        mask = lo | (static_cast<unsigned long long>(hi) << 32);
        if (__ffsll(mask) - 1 != slot) return;
        n = __popcll(mask);
    }
    if (!n) return;
    int expert = M == 1 || Local ? ids[slot] : tile.expert;
    const uint8_t *raw = pool.data + expert * pool.stride;
    const uint4 *b = reinterpret_cast<const uint4 *>(raw + (Down ? pool.w2 : 0)) + row * G;
    const uint8_t *sc = raw + (Down ? pool.s2 : pool.s1) + row * G;
    int slots[M];
#pragma unroll
    for (int j = 0; j < M; j++)
        if constexpr (Local) {
            slots[j] = (Mode & 1) && !mask ? slot : __ffsll(mask) - 1;
            mask &= mask - 1;
        } else
            slots[j] = M == 1 ? slot : (j < n ? tile.slot[j] : 0);
    float sum[M] = {}, factor[M] = {};
#pragma unroll
    for (int i = 0; i < G; i += Lanes) {
        if (i + lane < G) {
            uint4 v = read_weight<Stream>(b + i + lane);
            float s = .5f * __uint_as_float(unsigned(sc[i + lane]) << 23);
#pragma unroll
            for (int j = 0; j < M; j++) {
                // Optional four-way unroll for duplicates permits reuse of
                // the dequantized BF16 fragments. Inactive results are discarded.
                if constexpr (Mode & 1) {
                    static_assert(M == 4 && Local);
                    if (j && n == 1) break;
                } else if (j >= n)
                    break;
                int idx = (Down ? slots[j] : slots[j] / 10) * G + i + lane;
                if (Q && Down) idx += T * 24;
                if constexpr (Q && !Down && Lanes == 32) {
                    sum[j] = float(idot(v, idx, z.q));
                    factor[j] = s * z.scales[idx];
                } else
                    sum[j] += block_dot<Q, Down>(v, idx, x, z.q, z.scales, s);
            }
        }
    }
    __shared__ float parts[10];
#pragma unroll
    for (int j = 0; j < M; j++) {
        if (j >= n) break;
        if constexpr (!Down && Lanes == 32) {
            float a = sum[j];
            if constexpr (Q) {
                // Keep Wave 3's fused W1 multiply-add sequence even when lanes are split.
                float scale = factor[j];
                sum[j] = __fmul_rn(a, scale);
                sum[j] = __fmaf_rn(__shfl_down_sync(~0u, a, 8), __shfl_down_sync(~0u, scale, 8), sum[j]);
                sum[j] = __fmaf_rn(__shfl_down_sync(~0u, a, 16), __shfl_down_sync(~0u, scale, 16), sum[j]);
            } else {
                sum[j] += __shfl_down_sync(~0u, a, 8);
                sum[j] += __shfl_down_sync(~0u, a, 16);
            }
        }
#pragma unroll
        for (int r = Down ? Lanes / 2 : 4; r; r /= 2)
            sum[j] += __shfl_xor_sync(~0u, sum[j], r);
        if (!lane) {
            if (Fuse)
                parts[threadIdx.x / Lanes] = __fmul_rn(sum[j], wt[slot]);
            else if (Down)
                z.partial[slots[j] * 768 + row] = sum[j] * wt[slots[j]];
            else
                z.inter[slots[j] * 1024 + row] = act(sum[j], clamp);
        }
    }
    if constexpr (Fuse) {
        __syncthreads();
        if (!threadIdx.x) {
            float total = 0;
#pragma unroll
            for (int j = 0; j < 10; j++)
                total += parts[j];
            y[blockIdx.y * 768 + row] = total;
        }
    }
}
template <int T, bool Q, bool Stream, int Up, int Down, bool Fuse, int Threads = 128, bool Local = false,
          bool Separate = false, int Mode = 0>
inline void launch(const B *x, Pool pool, const int *ids, const float *wt, Work z, float *y, cudaStream_t stream,
                   float clamp = 16) {
    static_assert(T == 1 || T == 4);
    static_assert(!Fuse || T == 1 || Separate);
    static_assert(Threads % 32 == 0 && (1024 * Up) % Threads == 0 && (768 * Down) % Threads == 0);
    constexpr int M = T == 1 || Separate ? 1 : 4;
    if (M > 1 && !Local) nc_mxfp4_coalesce_v4<<<1, 64, 0, stream>>>(ids, z.tiles, 10 * T);
    if (Q) quant<<<T * 6, 128, 0, stream>>>(x, z.q, z.scales, T * 24);
    op<false, Q, Stream, Up, M, false, Local, Mode>
        <<<dim3(1024 * Up / Threads, 10 * T), Threads, 0, stream>>>(x, pool, ids, wt, z, y, T, clamp);
    if (Q) quant<<<T * 80, 128, 0, stream>>>(z.inter, z.q + T * 24, z.scales + T * 24, T * 320);
    if constexpr (Fuse)
        op<true, Q, Stream, Down, M, true>
            <<<dim3(768, T), 10 * Down, 0, stream>>>(z.inter, pool, ids, wt, z, y, T, clamp);
    else {
        op<true, Q, Stream, Down, M, false, Local, Mode>
            <<<dim3(768 * Down / Threads, 10 * T), Threads, 0, stream>>>(z.inter, pool, ids, wt, z, y, T, clamp);
        reduce<<<dim3(6, T), 128, 0, stream>>>(z.partial, y);
    }
}
} // namespace strata::nemochonk::sm86::decode

// Same storage contract as nc_mxfp4_tc_sm86. Only the I=1024 decode
// schedules differ. No host inspection of the route, even during capture.
namespace strata::nemochonk::sm86 {
inline void nc_mxfp4_decode_sm86(const __nv_bfloat16 *x, mx::Pool pool, const int *ids, const float *wt,
                                 mx::Work work, float *y, int T, int I, cudaStream_t stream,
                                 mx::Path path = mx::Path::Fast, float clamp = 16.f) {
    if (I != 1024 || (T != 1 && T != 4) || path == mx::Path::ExactGrouped) {
        nc_mxfp4_tc_sm86(x, pool, ids, wt, work, y, T, I, stream, path, clamp);
        return;
    }
    if (T == 1) {
        if (path == mx::Path::Q8)
            decode::launch<1, true, true, 8, 16, false>(x, pool, ids, wt, work, y, stream, clamp);
        else
            decode::launch<1, false, true, 8, 16, false>(x, pool, ids, wt, work, y, stream, clamp);
    } else {
        if (path == mx::Path::Q8)
            decode::launch<4, true, true, 8, 16, false, 128, true>(x, pool, ids, wt, work, y, stream, clamp);
        else
            decode::launch<4, false, false, 8, 16, false, 128, true>(x, pool, ids, wt, work, y, stream, clamp);
    }
}
} // namespace strata::nemochonk::sm86
