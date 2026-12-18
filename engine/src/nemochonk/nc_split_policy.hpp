#pragma once
#include <algorithm>
#include <cstddef>
#include <vector>

namespace strata::nemochonk {

// Changing ownership invalidates every borrowed slot. Long prompts keep
// their ownership through short final chunks and MTP boundary calls.
struct SplitArena {
    bool decoding = false;
    bool enter(int rows) {
        bool was = decoding;
        decoding = rows <= 4;
        return decoding && !was;
    }
    static int extra(size_t bytes, size_t stride, int layers, int fixed) {
        return layers > 0 ? std::min(512-fixed, int(bytes/stride/layers)) : 0;
    }
};

inline bool draft_allowed(float probability, float floor) {
    return floor == 0 || probability >= floor;
}

} // namespace strata::nemochonk
