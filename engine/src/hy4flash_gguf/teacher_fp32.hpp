// SPDX-License-Identifier: MIT
#pragma once

namespace strata::hy4_flash {
// The CLI sets this only for teacher batches, never for serving or graph capture.
#ifdef STRATA_HY41_SM86_MOE
inline thread_local bool teacher_fp32 = false;
#else
inline constexpr bool teacher_fp32 = false;
#endif
void teacher_product(int type, const void* w, const float* x, float* y,
                     int in, int out, int tokens, int groups, void* stream);
}  // namespace strata::hy4_flash
