// SPDX-License-Identifier: MIT
#pragma once
#include <cstdlib>

namespace strata::hy4_flash::peer {

// The end of a generated turn does not have the same arithmetic as a prompt.
// A common prefix is reusable only through a complete, identically shaped tile.
inline int canonical_prompt() {
    static const int enabled = [] {
        const char* ranks = std::getenv("STRATA_HY4_FLASH_EP");
        const char* flag = std::getenv("STRATA_HY4_FLASH_EP_CANONICAL");
        if (!ranks || std::atoi(ranks) <= 1 || !flag) return 0;
        const int mode = std::atoi(flag);
        return mode == 1 || mode == 2 ? mode : 0;
    }();
    return enabled;
}

// Mode 1 keeps complete prompt tiles. Mode 2 also preserves generated
// rows by using independent verifier columns for every prompt pool.
constexpr int canonical_rows(int mode) { return mode == 2 ? 4 : 128; }
constexpr int prompt_boundary(int shared, int pool, int tile) {
    if (tile <= 0 || pool <= 0 || tile % pool || shared <= 0) return 0;
    return shared - shared % tile;
}

}  // namespace strata::hy4_flash::peer
