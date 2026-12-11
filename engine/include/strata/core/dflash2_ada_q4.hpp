#pragma once

namespace strata::core {

constexpr bool df2_ada_q4_device(int major, int minor, int sms) {
    return major == 8 && minor == 9 && sms == 128;
}

// Qwen4 DFlash2 row GEMMs measured on an RTX 4090. A missing matrix has -1 rows.
// Returning zero preserves the existing variant for every unmeasured shape.
constexpr int df2_ada_q4_variant(int in, int cols, int out0, int out1 = -1, int out2 = -1) {
    struct Rule { int in, cols, out0, out1, out2, variant; };
    constexpr Rule rules[] = {
        {2048, 8, 6144, 6144, -1, 40},  // gate + up
        {6144, 8, 2048,   -1, -1, 31},  // down
        {2048, 8, 2048,  256, 256, 20}, // Q/K/V
        {2048, 8, 2048,   -1, -1, 20},  // attention output
        {2048, 8,  512,   -1, -1, 20},  // convolution projection
        {2048, 7,  256,   -1, -1, 20},  // selector
    };
    for (const auto& r : rules)
        if (r.in == in && r.cols == cols && r.out0 == out0 && r.out1 == out1 && r.out2 == out2) return r.variant;
    return 0;
}

}  // namespace strata::core
