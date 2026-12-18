#pragma once
#include "nc_kernels.cuh"
namespace strata::nemochonk::sm86 {
namespace mx {
using B = __nv_bfloat16;
enum class Path { Fast, Q8, ExactGrouped };
struct Pool {
    const uint8_t *data;
    size_t stride, s1, w2, s2; // Same byte offsets as prepare_tasks in nc_engine.cu.
    const uint8_t *borrowed = nullptr; // split decode only: encoded slots 512+
};
struct Tile {
    int expert, n, slot[16], small;
};
struct Q8 {
    int q[8];
};
struct Work {
    Tile *tiles;             // T<=4: T*10, else ceil(T*10/16)+511
    B *inter;                // T*10*I
    float *partial;          // T*10*768
    Q8 *q = nullptr;         // optional (T*768+T*10*I)/32
    float *scales = nullptr; // as many as q
};
// For top-10 without replacement, one expert occurs at most four times.
// Each first occurrence owns a tile. No router decisions cross the host.
static __global__ void nc_mxfp4_coalesce_v4(const int *ids, Tile *dst, int N) {
    int i = threadIdx.x;
    __shared__ int keys[40];
    if (i < N) keys[i] = ids[i];
    __syncthreads();
    if (i >= N) return;
    int e = keys[i], n = 0;
    dst[i].expert = e;
    for (int j = 0; j < N; j++) {
        if (keys[j] != e) continue;
        if (j < i) break;
        dst[i].slot[n++] = j;
    }
    dst[i].n = n;
}
// Histograms and prefix scan in one CTA. Scatter order can vary, but the
// epilogue writes the original slot and the final sum follows router order.
static __global__ void bucket(const int *ids, Tile *tiles, int N, int cap) {
    __shared__ int hist[512], off[512], sums[16];
    int i = threadIdx.x, l = i % 32, w = i / 32;
    hist[i] = 0;
    for (int j = i; j < cap; j += 512)
        tiles[j].n = 0;
    __syncthreads();
    for (int j = i; j < N; j += 512)
        atomicAdd(hist + ids[j], 1);
    __syncthreads();
    int n = hist[i], a = (n + 15) / 16, b = a;
    for (int r = 1; r < 32; r *= 2) {
        int x = __shfl_up_sync(~0u, b, r);
        if (l >= r) b += x;
    }
    if (l == 31) sums[w] = b;
    __syncthreads();
    for (int u = 0; u < w; u++)
        b += sums[u];
    off[i] = b - a;
    for (int j = 0; j < a; j++) {
        Tile &t = tiles[b - a + j];
        t.expert = i;
        t.small = n <= 4;
        t.n = min(16, n - 16 * j);
    }
    hist[i] = 0;
    __syncthreads();
    for (int j = i; j < N; j += 512) {
        int e = ids[j], u = atomicAdd(hist + e, 1);
        tiles[off[e] + u / 16].slot[u % 16] = j;
    }
}
static __global__ void quant(const B *x, Q8 *out, float *scale, int blocks) {
    int i = blockIdx.x * 4 + threadIdx.x / 32, l = threadIdx.x % 32;
    if (i >= blocks) return;
    float a = float(x[i * 32 + l]), am = fabsf(a);
    for (int j = 16; j > 0; j /= 2)
        am = fmaxf(am, __shfl_xor_sync(~0u, am, j));
    if (!l) scale[i] = am / 127;
    int v = am ? __float2int_rn(a * 127 / am) : 0;
    reinterpret_cast<signed char *>(&out[i])[l] = v;
}
__device__ __forceinline__ unsigned perm(unsigned a, unsigned b, unsigned sel) {
    unsigned v;
    asm("prmt.b32 %0,%1,%2,%3;" : "=r"(v) : "r"(a), "r"(b), "r"(sel));
    return v;
}
__device__ __forceinline__ int lut(unsigned x) {
    // Generic PRMT selects sign-extension (zero for these positive
    // entries) when bit 3 of an index is set. Use biased values to avoid inter-byte carries.
    unsigned p = perm(0x13121110, 0x1c181614, x);
    unsigned n = perm(0x0d0e0f10, 0x04080a0c, x ^ 0x8888);
    return int(((p | n) + 0x70707070) ^ 0x80808080);
}
// Return two exact 2*E2M1 values as BF16.
__device__ __forceinline__ unsigned pair(unsigned x) {
    unsigned sel = x & 0x77;
    unsigned lo = perm(0x40008000, 0x4000c080, sel);
    unsigned hi = perm(0x40403f00, 0x41414040, sel);
    return __byte_perm(lo, hi, 0x5140) | ((x & 8) << 12) | ((x & 128) << 24);
}
__device__ __forceinline__ float dot(unsigned w, uint4 x) {
    float y = 0;
#pragma unroll
    for (int h = 0; h < 2; h++) {
        unsigned u = w >> (h * 16);
        unsigned lo = perm(0x40008000, 0x4000c080, u & 0x7777);
        unsigned hi = perm(0x40403f00, 0x41414040, u & 0x7777);
        hi |= ((u & 8) << 4) | ((u & 128) << 8) | ((u & 2048) << 12) | ((u & 32768) << 16);
#pragma unroll
        for (int j = 0; j < 2; j++) {
            unsigned p = __byte_perm(lo, hi, j ? 0x7362 : 0x5140);
            unsigned b = reinterpret_cast<unsigned *>(&x)[2 * h + j];
            y = fmaf(__uint_as_float(p << 16), __uint_as_float(b << 16), y);
            y = fmaf(__uint_as_float(p & 0xffff0000), __uint_as_float(b & 0xffff0000), y);
        }
    }
    return y;
}
__device__ __forceinline__ B act(float a, float clamp) {
    float x = float(B(clamp * tanhf(a * (1.f / clamp))));
    return B(x > 0 ? x * x : 0);
}
template <bool Down, bool Int8, int M, bool Grouped = false>
__device__ __forceinline__ void vector(const B *x, Pool pool, const Tile &t, const float *wt, Work z, int I,
                                       float clamp, int row, int lane, const Q8 *q, const float *scales,
                                       const int *ids = nullptr, int first = 0) {
    int K = Down ? I : 768, step = Down ? 32 : 8;
    int expert = M == 1 ? ids[blockIdx.y] : t.expert;
    int count = M == 1 ? 1 : t.n - first;
    const uint8_t *base = pool.data + expert * pool.stride;
    if constexpr (M == 4 && !Int8 && !Grouped) {
        if (expert >= 512) base = pool.borrowed + (expert-512)*pool.stride;
    }
    const uint4 *W = reinterpret_cast<const uint4 *>(base + (Down ? pool.w2 : 0)) + row * (K / 32);
    const uint8_t *sc = base + (Down ? pool.s2 : pool.s1) + row * (K / 32);
    float sum[M] = {};
    int slots[M];
#pragma unroll
    for (int j = 0; j < M; j++)
        slots[j] = M == 1 ? int(blockIdx.y) : j < count ? t.slot[first + j] : 0;
    for (int i = lane; i < K / 32; i += step) {
        uint4 b = W[i];
        float s = .5f * __uint_as_float(unsigned(sc[i]) << 23);
        int vals[8];
        if constexpr (Int8) {
#pragma unroll
            for (int j = 0; j < 8; j++)
                vals[j] = lut(reinterpret_cast<unsigned *>(&b)[j / 2] >> (j % 2 * 16));
        }
#pragma unroll
        for (int j = 0; j < M; j++) {
            if (j >= count) break;
            int at = (Down ? slots[j] : slots[j] / 10) * (K / 32) + i;
            if constexpr (Int8) {
                int d = 0;
#pragma unroll
                for (int h = 0; h < 8; h++)
                    d = __dp4a(vals[h], q[at].q[h], d);
                sum[j] += d * (s * scales[at]);
            } else {
                const uint4 *a = reinterpret_cast<const uint4 *>(x) + at * 4;
                if constexpr (Grouped) {
// The grouped reference nests FMAs in reverse order inside each 8-element word.
#pragma unroll
                    for (int u = 0; u < 4; u++) {
                        unsigned packed = reinterpret_cast<unsigned *>(&b)[u];
                        uint4 xv = a[u];
#pragma unroll
                        for (int h = 3; h >= 0; h--) {
                            unsigned p = pair(packed >> (8 * h)), v = reinterpret_cast<unsigned *>(&xv)[h];
                            sum[j] = fmaf(s * __uint_as_float(p & 0xffff0000), __uint_as_float(v & 0xffff0000),
                                          sum[j]);
                            sum[j] = fmaf(s * __uint_as_float(p << 16), __uint_as_float(v << 16), sum[j]);
                        }
                    }
                } else {
                    float d = dot(b.x, a[0]) + dot(b.y, a[1]) + dot(b.z, a[2]) + dot(b.w, a[3]);
                    sum[j] += d * s;
                }
            }
        }
    }
#pragma unroll
    for (int j = 0; j < M; j++) {
        if (j >= count) break;
        for (int r = step / 2; r; r /= 2)
            sum[j] += __shfl_xor_sync(~0u, sum[j], r);
        if (!lane) {
            if (Down)
                z.partial[slots[j] * 768 + row] = sum[j] * wt[slots[j]];
            else
                z.inter[slots[j] * I + row] = act(sum[j], clamp);
        }
    }
}
template <bool Down, bool Int8, int M>
static __global__ void gemv(const B *x, Pool pool, const float *wt, Work z, int I, float clamp, int offset,
                            const int *ids) {
    const Tile &t = z.tiles[blockIdx.y];
    if (M != 1 && !t.n) return;
    constexpr int lanes = Down ? 32 : 8;
    int row = blockIdx.x * (128 / lanes) + threadIdx.x / lanes;
    const Q8 *q = Int8 ? z.q + offset : nullptr;
    const float *scales = Int8 ? z.scales + offset : nullptr;
    vector<Down, Int8, M>(x, pool, t, wt, z, I, clamp, row, threadIdx.x % lanes, q, scales, ids);
}
template <bool Down>
static __global__ void grouped(const B *x, Pool pool, const float *wt, Work z, int I, float clamp) {
    const Tile &t = z.tiles[blockIdx.y];
    constexpr int lanes = Down ? 32 : 8;
    int row = blockIdx.x * (128 / lanes) + threadIdx.x / lanes;
    for (int start = 0; start < t.n; start += 4)
        vector<Down, false, 4, true>(x, pool, t, wt, z, I, clamp, row, threadIdx.x % lanes, nullptr, nullptr,
                                     nullptr, start);
}
__device__ __forceinline__ void async16(void *dst, const void *src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    __trap(); // TP4 initialization rejects pre-Ampere devices.
#else
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(unsigned(__cvta_generic_to_shared(dst))),
                 "l"(src));
#endif
}
template <bool Down, bool Int8>
static __global__ void tc(const B *x, Pool pool, const float *wt, Work z, int I, float clamp, int off) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    __trap(); // TP4 initialization rejects pre-Ampere devices.
#else
    const Tile &t = z.tiles[blockIdx.y];
    int count = t.n;
    if (!count) return;
    int id = threadIdx.x, l = id % 32, r = l / 4, c = l % 4, w = id / 32;
    int first = blockIdx.x * 64;
    const Q8 *q = Int8 ? z.q + off : nullptr;
    const float *scales = Int8 ? z.scales + off : nullptr;
    if (t.small) {
        constexpr int lanes = Down ? 32 : 8;
        for (int row = first + id / lanes; row < first + 64; row += 128 / lanes)
            vector<Down, Int8, 4>(x, pool, t, wt, z, I, clamp, row, id % lanes, q, scales);
        return;
    }
    int K = Down ? I : 768;
    const uint8_t *base = pool.data + t.expert * pool.stride;
    const uint4 *W = reinterpret_cast<const uint4 *>(base + (Down ? pool.w2 : 0)) + first * (K / 32);
    const uint8_t *sc = base + (Down ? pool.s2 : pool.s1) + first * (K / 32);
    __shared__ uint4 weights[2][64];
    __shared__ __align__(16) B a[2][16][40];
    int j = id % 64 / 4;
    int token = t.slot[min(j, count - 1)];
    const B *p = x + (Down ? token : token / 10) * K;
    auto stage = [&](int i) {
        if (id < 64)
            async16(&weights[i % 2][id], W + id * (K / 32) + i);
        else if constexpr (Int8) {
            if (id % 4 < 2)
                async16(&a[i % 2][j][id % 4 * 8], q[(Down ? token : token / 10) * (K / 32) + i].q + id % 4 * 4);
        } else
            async16(&a[i % 2][j][id % 4 * 8], p + i * 32 + id % 4 * 8);
        asm volatile("cp.async.commit_group;");
    };
    float acc[2][4] = {};
    stage(0);
    for (int i = 0; i < K / 32; i++) {
        if (i + 1 < K / 32)
            stage(i + 1);
        else
            asm volatile("cp.async.commit_group;");
        int row = w * 16 + r;
        float s0 = .5f * __uint_as_float(unsigned(sc[row * (K / 32) + i]) << 23);
        float s1 = .5f * __uint_as_float(unsigned(sc[(row + 8) * (K / 32) + i]) << 23);
        asm volatile("cp.async.wait_group 1;" ::: "memory");
        __syncthreads();
        if constexpr (Int8) {
            int u[4];
#pragma unroll
            for (int d = 0; d < 4; d++)
                u[d] = lut(reinterpret_cast<unsigned short *>(&weights[i % 2][row + d % 2 * 8])[c + d / 2 * 4]);
#pragma unroll
            for (int d = 0; d < 2; d++) {
                int *b = reinterpret_cast<int *>(&a[i % 2][r + 8 * d][0]);
                int val[4];
                asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                             "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%10,%10,%10};"
                             : "=r"(val[0]), "=r"(val[1]), "=r"(val[2]), "=r"(val[3])
                             : "r"(u[0]), "r"(u[1]), "r"(u[2]), "r"(u[3]), "r"(b[c]), "r"(b[c + 4]), "r"(0));
#pragma unroll
                for (int e = 0; e < 4; e++) {
                    int tok = t.slot[min(count - 1, d * 8 + 2 * c + e % 2)];
                    float sx = scales[(Down ? tok : tok / 10) * (K / 32) + i];
                    acc[d][e] += val[e] * (sx * (e < 2 ? s0 : s1));
                }
            }
        } else {
#pragma unroll
            for (int h = 0; h < 2; h++) {
                unsigned b[4];
                unsigned addr = __cvta_generic_to_shared(&a[i % 2][l % 16][16 * h + l / 16 * 8]);
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                             : "=r"(b[0]), "=r"(b[1]), "=r"(b[2]), "=r"(b[3])
                             : "r"(addr));
                unsigned u[4];
#pragma unroll
                for (int d = 0; d < 4; d++) {
                    unsigned bits = reinterpret_cast<unsigned char *>(
                        &weights[i % 2][row + d % 2 * 8])[h * 8 + c + d / 2 * 4];
                    unsigned ab = pair(bits);
                    __nv_bfloat162 val =
                        __hmul2(*reinterpret_cast<__nv_bfloat162 *>(&ab), __float2bfloat162_rn(d % 2 ? s1 : s0));
                    u[d] = *reinterpret_cast<unsigned *>(&val);
                }
#pragma unroll
                for (int d = 0; d < 2; d++) {
                    float *y = acc[d];
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                                 "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                                 : "+f"(y[0]), "+f"(y[1]), "+f"(y[2]), "+f"(y[3])
                                 : "r"(u[0]), "r"(u[1]), "r"(u[2]), "r"(u[3]), "r"(b[d]), "r"(b[d + 2]));
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int d = 0; d < 2; d++) {
#pragma unroll
        for (int u = 0; u < 4; u++) {
            int m = d * 8 + c * 2 + u % 2;
            if (m < count) {
                int slot = t.slot[m], row = first + w * 16 + r + u / 2 * 8;
                if (Down)
                    z.partial[slot * 768 + row] = acc[d][u] * wt[slot];
                else
                    z.inter[slot * I + row] = act(acc[d][u], clamp);
            }
        }
    }
#endif
}
static __global__ void reduce(const float *p, float *y) {
    int d = blockIdx.x * 128 + threadIdx.x, t = blockIdx.y;
    float s = 0;
#pragma unroll
    for (int j = 0; j < 10; j++)
        s += p[(10 * t + j) * 768 + d];
    y[t * 768 + d] = s;
}
template <bool Q, int M>
inline void vecpair(const B *x, Pool pool, const float *wt, Work work, int I, int T, float clamp,
                    cudaStream_t stream, const int *ids) {
    int off = T * 24, n = T * 10 * I / 32;
    if (Q) quant<<<(off + 3) / 4, 128, 0, stream>>>(x, work.q, work.scales, off);
    gemv<false, Q, M><<<dim3(I / 16, T * 10), 128, 0, stream>>>(x, pool, wt, work, I, clamp, 0, ids);
    if (Q) quant<<<(n + 3) / 4, 128, 0, stream>>>(work.inter, work.q + off, work.scales + off, n);
    gemv<true, Q, M><<<dim3(192, T * 10), 128, 0, stream>>>(work.inter, pool, wt, work, I, clamp, off, ids);
}
} // namespace mx
// All 512 resident. ids and weights are [T,10] in router order.
inline void nc_mxfp4_tc_sm86(const __nv_bfloat16 *x, mx::Pool pool, const int *ids, const float *wt,
                             mx::Work work, float *y, int T, int I, cudaStream_t stream,
                             mx::Path path = mx::Path::Fast, float clamp = 16.f) {
    bool q8 = path == mx::Path::Q8;
    using namespace mx;
    int N = T * 10;
    if (T <= 4) {
        if (T > 1) nc_mxfp4_coalesce_v4<<<1, 64, 0, stream>>>(ids, work.tiles, N);
        if (T == 1) {
            if (q8)
                vecpair<true, 1>(x, pool, wt, work, I, T, clamp, stream, ids);
            else
                vecpair<false, 1>(x, pool, wt, work, I, T, clamp, stream, ids);
        } else {
            if (q8)
                vecpair<true, 4>(x, pool, wt, work, I, T, clamp, stream, ids);
            else
                vecpair<false, 4>(x, pool, wt, work, I, T, clamp, stream, ids);
        }
    } else {
        int cap = (N + 15) / 16 + 511;
        bucket<<<1, 512, 0, stream>>>(ids, work.tiles, N, cap);
        if (path == Path::ExactGrouped) {
            grouped<false><<<dim3(I / 16, cap), 128, 0, stream>>>(x, pool, wt, work, I, clamp);
            grouped<true><<<dim3(192, cap), 128, 0, stream>>>(work.inter, pool, wt, work, I, clamp);
        } else if (q8) {
            int off = T * 24, n = N * I / 32;
            quant<<<off / 4, 128, 0, stream>>>(x, work.q, work.scales, off);
            tc<false, true><<<dim3(I / 64, cap), 128, 0, stream>>>(x, pool, wt, work, I, clamp, 0);
            quant<<<n / 4, 128, 0, stream>>>(work.inter, work.q + off, work.scales + off, n);
            tc<true, true><<<dim3(12, cap), 128, 0, stream>>>(work.inter, pool, wt, work, I, clamp, off);
        } else {
            tc<false, false><<<dim3(I / 64, cap), 128, 0, stream>>>(x, pool, wt, work, I, clamp, 0);
            tc<true, false><<<dim3(12, cap), 128, 0, stream>>>(work.inter, pool, wt, work, I, clamp, 0);
        }
    }
    reduce<<<dim3(6, T), 128, 0, stream>>>(work.partial, y);
}
} // namespace strata::nemochonk::sm86

namespace strata::nemochonk::sm86::mx {
// Keep router order in partial[], even for arbitrary frequency placement.
// Each cold tile contributes zero on device and is evaluated on the host.
static __global__ void map_tiles(Tile* tiles, int cap, const int* map) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= cap || !tiles[i].n) return;
    int slot = map[tiles[i].expert];
    if (slot < 0) tiles[i].n = 0;
    else tiles[i].expert = slot;
}
inline void split_hot(const B* x, Pool pool, const int* ids, const float* wt, Work z,
                      float* y, int T, int I, cudaStream_t stream, const int* map, float clamp) {
    int N = 10*T, cap = T <= 4 ? N : (N+15)/16+511;
    cudaMemsetAsync(z.partial, 0, size_t(N)*768*sizeof(float), stream);
    if (T <= 4) nc_mxfp4_coalesce_v4<<<1,64,0,stream>>>(ids,z.tiles,N);
    else bucket<<<1,512,0,stream>>>(ids,z.tiles,N,cap);
    map_tiles<<<(cap+127)/128,128,0,stream>>>(z.tiles,cap,map);
    if (T <= 4) vecpair<false,4>(x,pool,wt,z,I,T,clamp,stream,ids);
    else {
        tc<false,false><<<dim3(I/64,cap),128,0,stream>>>(x,pool,wt,z,I,clamp,0);
        tc<true,false><<<dim3(12,cap),128,0,stream>>>(z.inter,pool,wt,z,I,clamp,0);
    }
    reduce<<<dim3(6,T),128,0,stream>>>(z.partial,y);
}
}

namespace strata::nemochonk::sm86::mx {
// The map travels by value with each launch. This avoids aliasing a
// mutable host buffer while two DMA slabs are in flight.
struct SlabMap { short slot[512]; };
static __global__ void slab_tiles(Tile* tiles, int cap, SlabMap map) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=cap || !tiles[i].n)return;
    int s=map.slot[tiles[i].expert];
    if(s<0)tiles[i].n=0;
    else tiles[i].expert=s;
}
inline void slab(const B* x, Pool pool, const int* ids, const float* wt, Work z,
                 int T, int I, cudaStream_t stream, const SlabMap& map, float clamp) {
    const int cap=(T*10+15)/16+511;
    bucket<<<1,512,0,stream>>>(ids,z.tiles,T*10,cap);
    slab_tiles<<<(cap+127)/128,128,0,stream>>>(z.tiles,cap,map);
    tc<false,false><<<dim3(I/64,cap),128,0,stream>>>(x,pool,wt,z,I,clamp,0);
    tc<true,false><<<dim3(12,cap),128,0,stream>>>(z.inter,pool,wt,z,I,clamp,0);
}
}
