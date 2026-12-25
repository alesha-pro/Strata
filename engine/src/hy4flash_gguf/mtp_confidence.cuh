#pragma once

#include <cuda_runtime.h>

namespace strata::hy4_flash {

// Only the ID sent to verification is gated. Keep the chain's actual
// next-token input intact and retain the original nonfinite error (-1).
constexpr int kMtpCut = -2;
static __global__ void mtp_confidence_k(const float* logits, int vocab, const int* pick,
                                         float p_min, int* output) {
    const int id = *pick;
    if (id < 0 || id >= vocab) {
        if (!threadIdx.x) *output = -1;
        return;
    }
    const float top = logits[id];
    float z = 0;
    for (int i = threadIdx.x; i < vocab; i += blockDim.x) z += expf(logits[i] - top);
    __shared__ float sums[32];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    for (int d = 16; d; d >>= 1) z += __shfl_down_sync(0xffffffff, z, d);
    if (!lane) sums[warp] = z;
    __syncthreads();
    if (!warp) {
        z = lane < blockDim.x / 32 ? sums[lane] : 0;
        for (int d = 16; d; d >>= 1) z += __shfl_down_sync(0xffffffff, z, d);
        if (!lane) *output = !isfinite(z) ? -1 : (z * p_min <= 1.f ? id : kMtpCut);
    }
}

}  // namespace strata::hy4_flash
