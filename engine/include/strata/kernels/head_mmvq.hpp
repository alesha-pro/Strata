#pragma once

#if defined(__HIPCC__) || defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906) || defined(STRATA_GPU_METAL)
#include "strata/kernels/native_mmvq.hpp"
#endif

namespace strata::kernels {

// The 68-SM RTX 3080 already uses two rows per warp for these projections.
// Return only the prefetch variant. Zero preserves the ordinary table.
constexpr int ampere_q6_head_prefetch(int type, int n_in, int n_out, int ncols) {
    if (type != 14 || n_in != 2048 || n_out != 248320) return 0;
    return ncols == 5 ? 6 : ncols == 6 ? 3 : 0;
}

constexpr bool ampere_q6_head_device(int major, int minor, int sms) {
    return major == 8 && minor == 6 && sms == 68;
}

// Only these exact Q6_K head shapes were measured. Zero keeps normal dispatch.
constexpr int ada_q6_head_shape_rows(int type, int n_in, int n_out, int ncols) {
    if (type != 14 || n_in != 2048 || ncols < 5 || ncols > 8) return 0;
    if (n_out == 248320) return ncols == 5 ? 1 : 2;
    return n_out == 106299 && ncols == 7 ? 2 : 0;
}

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
