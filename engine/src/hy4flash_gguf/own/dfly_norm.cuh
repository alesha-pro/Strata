// SPDX-License-Identifier: MIT
#pragma once

#include "own/act_quant.cuh"
#include "strata/hy4flash_gguf/own_decode.hpp"

namespace strata::hy4_flash::sm86::draft {

// Schema 2 uses 3072 channels. Match rms_norm_block's 512-thread reduction
// and exact rounding. Pair mode writes two independently normalized vectors
// to a single 6144-wide Rule E row (all codes, then all scales and sums).
template<bool Pair>
static __global__ void norm_pack(const float* a, const float* wa, const float* b, const float* wb,
                                 float* state, float* normalized, char* q, float eps) {
    constexpr int D = 3072, N = Pair ? 2*D : D;
    __shared__ float v[D], sums[16];
    const int row = blockIdx.x, t = threadIdx.x;
    const float* x = Pair ? (row ? b : a) : a + row*D;
    const float* weight = Pair && row ? wb : wa;
    float acc = 0;
    #pragma unroll
    for (int i = t; i < D; i += 512) {
        float f = x[i];
        if (!Pair && b) {
            f = __fadd_rn(f,b[row*D+i]);
            state[row*D+i] = f;
        }
        v[i] = f;
        acc = __fmaf_rn(f,f,acc);
    }
    #pragma unroll
    for (int k = 16; k; k /= 2)
        acc = __fadd_rn(acc,__shfl_xor_sync(~0u,acc,k));
    if (!(t%32)) sums[t/32] = acc;
    __syncthreads();
    float total = 0;
    #pragma unroll
    for (int j = 0; j < 16; ++j) total = __fadd_rn(total,sums[j]);
    const float inv = __fdiv_rn(1.f,__fsqrt_rn(__fadd_rn(__fdiv_rn(total,float(D)),eps)));
    #pragma unroll
    for (int i = t; i < D; i += 512) {
        const float f = __fmul_rn(__fmul_rn(v[i],inv),weight[i]);
        v[i] = f;
        if (normalized) normalized[row*D+i] = f;
    }
    __syncthreads();
    if (t < D/32) {
        float block[32];
        own::load32<true>(v + t*32,block);
        own::store_dec_block(q,row*(D/32)+t,N/32,N,N+N/4,N/8,block);
    }
}

inline void residual(float* x, const float* delta, const float* weight, float* norm,
                     void* q, int rows, float eps, cudaStream_t s) {
    norm_pack<false><<<rows,512,0,s>>>(x,weight,delta,nullptr,x,norm,static_cast<char*>(q),eps);
}

inline void pair(const float* x, const float* wx, const float* y, const float* wy,
                 void* q, float eps, cudaStream_t s) {
    norm_pack<true><<<2,512,0,s>>>(x,wx,y,wy,nullptr,nullptr,static_cast<char*>(q),eps);
}
} // namespace strata::hy4_flash::sm86::draft
