#pragma once

#include <cstdint>

namespace strata::kernels {

// Translate a logical position only inside the current verify window.
// Set bits are ordered by depth, not by physical adjacency.
__device__ __forceinline__ int tree_row(uint8_t mask, int depth) {
    unsigned bits = mask;
    for (int i = 0; i < depth; ++i) bits &= bits - 1;
    return __ffs(bits) - 1;
}

__device__ __forceinline__ int tree_slot(const uint8_t* mask, const int32_t* pos, int t, int logical) {
    if (!mask || logical < pos[0]) return logical;
    const int row = tree_row(mask[t], logical - pos[0]);
    return row < 0 ? -1 : pos[0] + row;
}

}  // namespace strata::kernels
