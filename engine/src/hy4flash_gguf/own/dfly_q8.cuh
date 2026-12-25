// SPDX-License-Identifier: MIT
#pragma once
#include "strata/hy4flash_gguf/own_decode.hpp"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstring>
#include <vector>
#include <stdexcept>

namespace strata::hy4_flash::sm86::draft {

// Keep every GGUF code and scale bit intact. Separating the two planes lets
// each lane fetch 16 consecutive codes with a single aligned memory access.
inline void pack(std::vector<char>& out, const void* src, size_t bytes) {
    if (!src || !bytes || bytes % 34) throw std::invalid_argument("invalid DFly Q8_0 blocks");
    const auto* p = static_cast<const char*>(src);
    const size_t blocks = bytes / 34;
    out.resize(bytes);
    for (size_t i = 0; i < blocks; ++i) {
        std::memcpy(out.data() + 32 * i, p + 34 * i + 2, 32);
        std::memcpy(out.data() + 32 * blocks + 2 * i, p + 34 * i, 2);
    }
}

// One warp streams a complete row once for the whole proposal. The LC head
// has only four Q8 blocks per row. Four independent 8-lane groups then fill
// a warp, skipping the two zero additions in the full 32-lane butterfly.
template<int D, int C>
static __global__ void project(const char* w0, const char* w1, const char* x,
                               float* y0, float* y1, int rows) {
    constexpr int width = D == 128 ? 8 : 32;
    constexpr int pitch = D + D / 4;
    constexpr int chunks = D / 16;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int lane = i % width;
    const int row = i / width;
    if (row >= rows) return;
    const char* w = blockIdx.y ? w1 : w0;
    float* y = blockIdx.y ? y1 : y0;
    const int4* q = reinterpret_cast<const int4*>(w) + row * chunks;
    const half* d = reinterpret_cast<const half*>(w + rows * D) + row * (D / 32);
    float acc[C] = {};
    #pragma unroll 2
    for (int j = lane; j < chunks; j += width) {
        const int4 b = q[j];
        const float dw = __half2float(d[j / 2]);
        #pragma unroll
        for (int c = 0; c < C; ++c) {
            const char* a = x + c * pitch;
            const float da = reinterpret_cast<const float*>(a + D)[j / 2];
            const int4 v = reinterpret_cast<const int4*>(a)[j];
            int sum = __dp4a(v.x, b.x, 0);
            sum = __dp4a(v.y, b.y, sum);
            sum = __dp4a(v.z, b.z, sum);
            sum = __dp4a(v.w, b.w, sum);
            acc[c] = __fmaf_rn(float(sum), __fmul_rn(dw, da), acc[c]);
        }
    }
    const unsigned mask = __activemask();
    #pragma unroll
    for (int k = width / 2; k; k >>= 1)
        #pragma unroll
        for (int c = 0; c < C; ++c)
            acc[c] = __fadd_rn(acc[c], __shfl_xor_sync(mask, acc[c], k, width));
    if (lane == 0) {
        #pragma unroll
        for (int c = 0; c < C; ++c) y[c * rows + row] = acc[c];
    }
}

template<int D, int C = 1>
inline void apply(const void* w, const void* x, float* y, int rows, void* stream,
                  const void* w1 = nullptr, float* y1 = nullptr) {
    static_assert(D + D / 4 == own::act_size(D));
    constexpr int per = D == 128 ? 16 : 4;
    dim3 grid((rows + per - 1) / per, w1 ? 2 : 1);
    project<D, C><<<grid, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const char*>(w), static_cast<const char*>(w1), static_cast<const char*>(x), y, y1, rows);
}

template<int D>
inline void window(int cols, const void* w, const void* x, float* y, int rows, void* stream,
                   const void* w1 = nullptr, float* y1 = nullptr) {
    // The Schema 2 loader validates 1 <= K <= 7.
    switch (cols) {
        case 1: return apply<D, 1>(w, x, y, rows, stream, w1, y1);
        case 2: return apply<D, 2>(w, x, y, rows, stream, w1, y1);
        case 3: return apply<D, 3>(w, x, y, rows, stream, w1, y1);
        case 4: return apply<D, 4>(w, x, y, rows, stream, w1, y1);
        case 5: return apply<D, 5>(w, x, y, rows, stream, w1, y1);
        case 6: return apply<D, 6>(w, x, y, rows, stream, w1, y1);
        case 7: return apply<D, 7>(w, x, y, rows, stream, w1, y1);
        default: throw std::invalid_argument("invalid DFly proposal width");
    }
}
} // namespace strata::hy4_flash::sm86::draft
