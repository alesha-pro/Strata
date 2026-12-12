#pragma once

namespace strata::core {

enum class Df2Q4Table { standard, rtx4090, rtx3080 };

constexpr Df2Q4Table df2_q4_device(int major, int minor, int sms) {
    if (major == 8 && minor == 9 && sms == 128) return Df2Q4Table::rtx4090;
    if (major == 8 && minor == 6 && sms == 68) return Df2Q4Table::rtx3080;
    return Df2Q4Table::standard;
}

// A missing matrix has -1 rows. A zero entry defers to the card's ordinary table.
constexpr int df2_q4_variant(Df2Q4Table card, int in, int cols, int out0, int out1 = -1, int out2 = -1) {
    if (card == Df2Q4Table::standard) return 0;
    struct Rule { int in, cols, out0, out1, out2, rtx4090, rtx3080; };
    constexpr Rule rules[] = {
        {2048, 8, 6144, 6144,  -1, 40,  0},  // gate + up
        {6144, 8, 2048,   -1,  -1, 31,  0},  // down
        {2048, 8, 2048,  256, 256, 20, 41},  // Q/K/V
        {2048, 8, 2048,   -1,  -1, 20, 40},  // attention output
        {2048, 8,  512,   -1,  -1, 20,  0},  // convolution projection
        {2048, 7,  256,   -1,  -1, 20, 28},  // selector
    };
    for (const auto& r : rules) {
        if (r.in == in && r.cols == cols && r.out0 == out0 && r.out1 == out1 && r.out2 == out2)
            return card == Df2Q4Table::rtx4090 ? r.rtx4090 : r.rtx3080;
    }
    return 0;
}

}  // namespace strata::core
