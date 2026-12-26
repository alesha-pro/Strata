// SPDX-License-Identifier: MIT
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace strata::hy4_flash::sm86::window {

// One warp traverses two or four output rows for the entire verify window.
// Keep the MMVQ lane assignment, contraction points and butterfly order.
// A changed sum here can change a later expert selection.
__device__ __forceinline__ int dot(int4 a, int4 b) {
    int s = __dp4a(a.x, b.x, 0);
    s = __dp4a(a.y, b.y, s);
    s = __dp4a(a.z, b.z, s);
    return __dp4a(a.w, b.w, s);
}

template<int C, int R>
__device__ __forceinline__ void q4(const char* base, const char* x, int width, int lane, float (&accum)[R][C]) {
    const int half_row = (lane >> 2) & 1, g = lane & 3;
    #pragma unroll 1
    for (int sb = lane/8; sb < width/256; sb += 4) {
        int4 lo[R], hi[R];
        float d0[R], d1[R], m0[R], m1[R];
        #pragma unroll
        for (int z = 0; z < R; ++z) {
            const char* w = base + z*(width/256)*144;
            const int4* p = reinterpret_cast<const int4*>(w + sb*144);
            const uint4 hdr = *reinterpret_cast<const uint4*>(p);
            const int4 q = p[1 + 2*g + half_row];
            const float d = __half2float(__ushort_as_half(hdr.x));
            const float m = half_row ? 0.f : __half2float(__ushort_as_half(hdr.x >> 16));
            const int shift = (g & 1)*16;
            const unsigned a = hdr.y >> shift, b = hdr.z >> shift, c = hdr.w >> shift;
            const unsigned sc = g < 2 ? a & 0x3f3f : (c & 0x0f0f) | ((a >> 2) & 0x3030);
            const unsigned mn = g < 2 ? b & 0x3f3f : ((c >> 4) & 0x0f0f) | ((b >> 2) & 0x3030);
            d0[z] = d*(sc & 255); d1[z] = d*(sc >> 8);
            m0[z] = -m*(mn & 255); m1[z] = -m*(mn >> 8);
            constexpr int mask = 0x0f0f0f0f;
            lo[z] = make_int4(q.x & mask, q.y & mask, q.z & mask, q.w & mask);
            hi[z] = make_int4((q.x >> 4) & mask, (q.y >> 4) & mask, (q.z >> 4) & mask, (q.w >> 4) & mask);
        }
        const int pair = 4*sb + g;
        #pragma unroll
        for (int j = 0; j < C; ++j) {
            const char* col = x + j*(width + width/4);
            const int4* v = reinterpret_cast<const int4*>(col) + 4*pair + half_row;
            const float2 ds = reinterpret_cast<const float2*>(col+width)[pair];
            const float2 ss = reinterpret_cast<const float2*>(col+width+width/8)[pair];
            #pragma unroll
            for (int z = 0; z < R; ++z) {
                float sum = __fmaf_rn(float(dot(lo[z],v[0])), __fmul_rn(d0[z],ds.x), accum[z][j]);
                sum = __fmaf_rn(m0[z], ss.x, sum);
                sum = __fmaf_rn(float(dot(hi[z],v[2])), __fmul_rn(d1[z],ds.y), sum);
                accum[z][j] = __fmaf_rn(m1[z], ss.y, sum);
            }
        }
    }
}

// Q6_K has 210-byte superblocks. Adjacent lanes read the same halfword
// alignment. Never read a word past the last scale.
__device__ __forceinline__ unsigned word(const char* p) {
    const auto* h = reinterpret_cast<const unsigned short*>(p);
    return h[0] | (unsigned(h[1]) << 16);
}

template<int C, int R>
__device__ __forceinline__ void q6(const char* base, const char* x, int width, int lane, float (&accum)[R][C]) {
    const int n = (lane >> 3) & 1, u = lane & 7;
    #pragma unroll 1
    for (int sb = lane/16; sb < width/256; sb += 2) {
        float d[R];
        int q[R][4], scale[R][4];
        #pragma unroll
        for (int z = 0; z < R; ++z) {
            const char* w = base + z*(width/256)*210;
            const char* p = w + sb*210;
            const unsigned low[2] = {word(p+64*n+4*u), word(p+64*n+4*u+32)};
            const unsigned high = word(p+128+32*n+4*u);
            d[z] = __half2float(*reinterpret_cast<const half*>(p+208));
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                unsigned v = ((low[k%2] >> (4*(k/2))) & 0x0f0f0f0f) |
                             (((high >> (2*k)) & 0x03030303) << 4);
                q[z][k] = (v & 0x1f1f1f1f) | ((~v & 0x20202020)*7);
                scale[z][k] = reinterpret_cast<const signed char*>(p+192)[8*n+2*k+u/4];
            }
        }
        #pragma unroll
        for (int j = 0; j < C; ++j) {
            const char* col = x + j*(width + width/4);
            const int group = 2*sb+n;
            const float4 ds = reinterpret_cast<const float4*>(col+width)[group];
            const float scales[] = {ds.x, ds.y, ds.z, ds.w};
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int v = reinterpret_cast<const int*>(col)[32*group+8*k+u];
                #pragma unroll
                for (int z = 0; z < R; ++z) {
                    int prod = __dp4a(q[z][k],v,0)*scale[z][k];
                    accum[z][j] = __fmaf_rn(float(prod), __fmul_rn(d[z],scales[k]), accum[z][j]);
                }
            }
        }
    }
}

// For eight columns, fixed strides free enough address registers to
// share the activation loads across four weight rows without spilling.
// The dispatcher requires whole output tiles (16 rows for C=8, else 8).
template<int Type, int C, int Width>
static __global__ __launch_bounds__(128, (C == 8 ? 2 : 3))
void project(const char* w, const char* x, float* y, int dynamic_width, int rows) {
    constexpr int R = C == 8 ? 4 : 2;
    const int width = Width ? Width : dynamic_width;
    const int row = (blockIdx.x*4 + threadIdx.x/32)*R;
    const int lane = threadIdx.x%32;
    w += row*(width/256)*(Type == 12 ? 144 : 210);
    float accum[R][C] = {};
    if constexpr (Type == 12) q4(w, x, width, lane, accum);
    else q6(w, x, width, lane, accum);
    #pragma unroll
    for (int z = 0; z < R; ++z) {
        auto& acc = accum[z];
        #pragma unroll
        for (int k = 16; k; k /= 2) {
            #pragma unroll
            for (int j = 0; j < C; ++j)
                acc[j] = __fadd_rn(acc[j], __shfl_xor_sync(~0u, acc[j], k));
        }
        if (!lane) {
            #pragma unroll
            for (int j = 0; j < C; ++j) y[j*rows+row+z] = acc[j];
        }
    }
}

template<int C, int Width = 0>
inline void launch(int type, const void* w, const void* x, float* y, int width, int rows, void* stream) {
    constexpr int tile = C == 8 ? 16 : 8;
    auto kernel = type == 12 ? project<12, C, Width> : project<14, C, Width>;
    kernel<<<rows/tile, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const char*>(w), static_cast<const char*>(x), y, width, rows);
}

inline void apply(int type, const void* w, const void* x, float* y,
                  int width, int rows, int tokens, void* stream) {
    switch (tokens) {
        case 1: return launch<1>(type, w, x, y, width, rows, stream);
        case 2: return launch<2>(type, w, x, y, width, rows, stream);
        case 3: return launch<3>(type, w, x, y, width, rows, stream);
        case 4: return launch<4>(type, w, x, y, width, rows, stream);
        case 5: return launch<5>(type, w, x, y, width, rows, stream);
        case 6: return launch<6>(type, w, x, y, width, rows, stream);
        case 7: return launch<7>(type, w, x, y, width, rows, stream);
        case 8:
            switch (width) {
                case 1024: return launch<8, 1024>(type, w, x, y, width, rows, stream);
                case 3072: return launch<8, 3072>(type, w, x, y, width, rows, stream);
                case 8192: return launch<8, 8192>(type, w, x, y, width, rows, stream);
                case 16384: return launch<8, 16384>(type, w, x, y, width, rows, stream);
            }
    }
}
} // namespace strata::hy4_flash::sm86::window
