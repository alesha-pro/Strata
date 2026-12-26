// SPDX-License-Identifier: MIT
#pragma once
#include <cstdlib>
#include <initializer_list>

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

// A superchunk wider than the normal 4096-row expert tile can contain
// complete 4096-row tiles and short, independently reproducible 128-row
// GEMMs. Keep the old 4K cache layout for existing sessions. Only the last
// incomplete GEMM uses verifier columns, grouped in fours or eights.
constexpr bool prompt_subtiles(int chunk) { return chunk > 4096 && chunk%4096 == 0; }
constexpr int prompt_batch(int mode, int chunk, int remaining) {
    if (mode != 3 || chunk <= 4 || (remaining >= chunk && chunk%4 == 0)) return chunk;
    if (prompt_subtiles(chunk)) {
        if (remaining >= 4096) return 4096;
        if (remaining >= 128) return 128;
    }
    return chunk >= 512 && chunk%4 == 0 && remaining >= 8 ? 8 : 4;
}
constexpr int prompt_passes(int mode, int chunk, int remaining) {
    int full = mode == 3 && chunk%4 ? 0 : remaining/chunk;
    int tail = remaining-full*chunk;
    if (mode==3 && prompt_subtiles(chunk)) {
        full += tail/4096 + (tail%4096)/128;
        tail %= 128;
    }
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
    if (prompt_subtiles(chunk)) {
        const int medium = prompt-prompt%4096;
        if (written < medium) return written-written%4096;
        // A generated row can never stand in for a prompt GEMM, including
        // after saving a previously restored turn with more generated rows.
        const int small = prompt-prompt%128;
        if (written < small) return written-written%128;
        return written-small < 128 ? written : small+127;
    }
    return written-full < chunk ? written : full+chunk-1;
}
constexpr int reusable_rows(int shared, int source, int target, int pool, int chunk) {
    if (chunk < 4) return 0;
    if (chunk == 4 || chunk%4) return prompt_boundary(shared,pool,4);
    if (prompt_subtiles(chunk)) {
        for (int width : {chunk,4096,128}) {
            const int boundary = target-target%width;
            if (source-source%width != boundary || shared < boundary)
                return prompt_boundary(shared,pool,width);
        }
        return prompt_boundary(shared,pool,4);
    }
    const int bulk = target-target%chunk;
    if (source-source%chunk == bulk && shared >= bulk)
        return prompt_boundary(shared,pool,4);
    return prompt_boundary(shared,pool,chunk);
}

}  // namespace strata::hy4_flash::peer
