#pragma once
#include "strata/hy4flash_gguf/mat.hpp"

namespace strata::hy4_flash {
bool compact_projections(int tokens);

/// Finish an output whose next mix could not take the fused path.
void finish_output(float* out, const float* shared, const float* weight,
                   int width, int tokens, float eps, void* stream);

/// Two row ranges of one logical matrix, with independent output strides.
bool concat_decode(int type, const void* a, int na, float* ya, const void* b, int nb, float* yb,
                   const MatIn& input, int width, int tokens, void* stream);

/// Temporary output aliases the not-yet-live full Q projection.
bool concat_prompt(const MatIn& input, int type, const void* a, int na, const void* b, int nb,
                   float* tmp, int width, int tokens, void* stream);

namespace own {
void mmvq_concat(int type, const void* a, int na, float* ya, const void* b, int nb, float* yb,
                 const void* x, int width, int tokens, void* stream);
}
}  // namespace strata::hy4_flash
