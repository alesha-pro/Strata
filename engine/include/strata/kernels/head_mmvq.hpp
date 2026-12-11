#pragma once

#if defined(__HIPCC__) || defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906) || defined(STRATA_GPU_METAL)
#include "strata/kernels/native_mmvq.hpp"
#endif

namespace strata::kernels {

#if defined(__HIPCC__) || defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906) || defined(STRATA_GPU_METAL)
// These backends use their ordinary native head projection.
inline void native_head_mmvq(int type, const void* weights, const void* x_q8_1, void*, float* y,
                             int n_in, int n_out, int ncols, bool, void* stream) {
    native_mmvq(type, weights, x_q8_1, y, n_in, n_out, ncols, stream);
}
#else
// Select an output-head projection from the ordinary native and interleaved MMVQ layouts.
// The caller provides its existing interleaved activation buffer and controls whether it may be used.
void native_head_mmvq(int type, const void* weights, const void* x_q8_1, void* x_il, float* y,
                      int n_in, int n_out, int ncols, bool allow_il, void* stream);
#endif

}  // namespace strata::kernels
