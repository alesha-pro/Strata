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
        return mode >= 1 && mode <= 3 ? mode : 0;
    }();
    return enabled;
}

// Mode 1 keeps complete prompt tiles. Mode 2 also preserves generated
// rows by using independent verifier columns for every prompt pool.
constexpr int canonical_rows(int mode) { return mode == 2 ? 4 : 128; }
inline bool fixed_tiles() {
    const int mode = canonical_prompt();
    return mode == 1 || mode == 2;
}
constexpr int prompt_boundary(int shared, int pool, int tile) {
    if (tile <= 0 || pool <= 0 || tile % pool || shared <= 0) return 0;
    return shared - shared % tile;
}

// Mode 3 runs complete bulk tiles, followed by independent groups of
// four verifier columns, paired when a full eight-row verify fits.
// The source and target must agree on whether
// each reused row was part of a bulk tile or of the exact tail.
constexpr int prompt_batch(int mode, int chunk, int remaining) {
    if (mode != 3 || chunk <= 4 || (remaining >= chunk && chunk%4 == 0)) return chunk;
    return chunk >= 512 && chunk%4 == 0 && remaining >= 8 ? 8 : 4;
}
constexpr int prompt_passes(int mode, int chunk, int remaining) {
    const int full = mode == 3 && chunk%4 ? 0 : remaining/chunk;
    const int tail = remaining-full*chunk;
    const int width = prompt_batch(mode,chunk,tail);
    if (mode == 3 && width == 8 && chunk >= 512)
        return full + tail/8 + (tail%8+3)/4;
    return full + (tail+width-1)/width;
}
constexpr int saved_rows(int prompt, int written, int chunk) {
    if (chunk <= 4 || chunk%4) return written;
    const int full = prompt-prompt%chunk;
    // An interrupted prompt may end inside a planned bulk tile. A long
    // generated answer may cross another boundary without computing it.
    if (written < full) return written-written%chunk;
    return written-full < chunk ? written : full+chunk-1;
}
constexpr int reusable_rows(int shared, int source, int target, int pool, int chunk) {
    if (chunk < 4) return 0;
    if (chunk == 4 || chunk%4) return prompt_boundary(shared,pool,4);
    const int bulk = target-target%chunk;
    if (source-source%chunk == bulk && shared >= bulk)
        return prompt_boundary(shared,pool,4);
    return prompt_boundary(shared,pool,chunk);
}

}  // namespace strata::hy4_flash::peer
