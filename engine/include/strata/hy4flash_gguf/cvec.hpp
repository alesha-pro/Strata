#pragma once

namespace strata::hy4_flash {
// Small by-value kernel argument. The device allocation is constant for
// the entire life of the residency, including captured verification graphs.
struct Cvec {
    const float* basis = nullptr;
    int rank = 0;
    float scale = 1.f;
};
}  // namespace strata::hy4_flash
