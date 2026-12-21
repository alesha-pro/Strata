// include/strata/program/cache_floor.hpp - the STRATA_CACHE_MIN_SLOTS floor of the auto expert-cache shrink loop.
//
// This is the decision of the shrink loop in src/program/generate.cpp (`--expert-cache auto`: the slots are written,
// the free figure is read back, and the cache shrinks until free stays above vram_reserve_mib PLUS the mandatory
// tail - pipe_first and post_cache_extra_b, everything the process still allocates after the cache).  Moved here so
// a host test can pin it (tests/program/cache_floor_test.cpp); the loop itself is unchanged.
//
// The reserve is discretionary - it is the VRAM the user set aside for other work.  The mandatory tail is not: with
// too little of it left the engine's own follow-up allocations fail.  The floor is OPT-IN (STRATA_CACHE_MIN_SLOTS)
// because the serve prompt path borrows the cache's tail for its chunk buffers, and a cache shrunk for the reserve
// cannot lend a full one.  Even when set, the mandatory allocations win over the floor: if the tail itself already
// does not fit, the shrink goes ahead regardless (#14: with 64 MiB free and 256 MiB of mandatory left, a floor over
// the whole plan broke out before the shrink and starved the engine).
#pragma once

#include <cstdint>
#include <cstdlib>

namespace strata::program::cache_floor {

/// The floor the environment asks for, in slots.  0 for unset, non-positive or garbage (the pre-floor behavior:
/// no floor, the shrink goes as far as `want` demands).  Capped at the current cache size: the floor can hold the
/// cache where it is, it cannot ask for more slots than exist.
inline int64_t resolve_floor_slots(const char* env_value, int64_t current_slots) {
    if (!env_value) return 0;
    const long long v = std::atoll(env_value);  // unparsable text reads as 0
    if (v <= 0) return 0;
    return v > current_slots ? current_slots : v;
}

/// Whether a proposed shrink (the cache would keep `keep_bytes` after giving back the rest) proceeds.
///   - floor inactive: always - the default path never vetoes.
///   - keep at or above the floor: yes - the shrink does not cross it.
///   - keep below the floor: veto only while the mandatory tail still fits after the write
///     (`free_after_write_bytes >= mandatory_bytes`); once the tail is short, the floor yields.
inline bool shrink_allowed(bool floor_active, int64_t keep_bytes, int64_t floor_bytes,
                           int64_t free_after_write_bytes, int64_t mandatory_bytes) {
    if (!floor_active) return true;
    if (keep_bytes >= floor_bytes) return true;
    return free_after_write_bytes < mandatory_bytes;
}

}  // namespace strata::program::cache_floor
