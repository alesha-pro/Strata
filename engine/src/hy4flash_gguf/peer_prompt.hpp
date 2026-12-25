// SPDX-License-Identifier: MIT
#pragma once
#include <algorithm>
#include <cstdlib>

namespace strata::hy4_flash::peer {

// The end of a generated turn does not have the same arithmetic as a prompt.
// A common prefix is reusable only through a complete, identically shaped tile.
inline bool canonical_prompt() {
    static const bool enabled = [] {
        const char* ranks = std::getenv("STRATA_HY4_FLASH_EP");
        const char* flag = std::getenv("STRATA_HY4_FLASH_EP_CANONICAL");
        return ranks && std::atoi(ranks) > 1 && flag && std::atoi(flag);
    }();
    return enabled;
}

constexpr int canonical_rows = 128;
constexpr int prompt_boundary(int shared, int pool, int tile) {
    if (tile <= 0 || pool <= 0 || tile % pool || shared <= 0) return 0;
    return shared - shared % tile;
}

}  // namespace strata::hy4_flash::peer
