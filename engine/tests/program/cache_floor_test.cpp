// tests/program/cache_floor_test.cpp - #14: the STRATA_CACHE_MIN_SLOTS floor of the auto expert-cache shrink loop.
// The reserve is discretionary, the mandatory tail (pipe_first + post_cache_extra_b) is not: the floor vetoes a
// reserve-driven shrink only while the tail still fits; a shortfall below the tail beats the floor.  The decision
// arithmetic is pinned here; the loop itself is in src/program/generate.cpp.
#include "strata/program/cache_floor.hpp"

#include <cstdint>
#include <cstdio>
#include <string>

using namespace strata::program::cache_floor;

namespace {
int g_fail = 0;
void check(bool ok, const std::string& what) {
    if (ok) return;
    std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    ++g_fail;
}
}  // namespace

int main() {
    // the environment: unset / empty / 0 / negative / garbage all mean "no floor" (the previous behavior)
    check(resolve_floor_slots(nullptr, 3666) == 0, "unset is no floor");
    check(resolve_floor_slots("", 3666) == 0, "empty is no floor");
    check(resolve_floor_slots("0", 3666) == 0, "0 is no floor");
    check(resolve_floor_slots("-8", 3666) == 0, "negative is no floor");
    check(resolve_floor_slots("lots", 3666) == 0, "garbage reads as 0");
    check(resolve_floor_slots("392", 3666) == 392, "a real floor is taken as asked");
    check(resolve_floor_slots("9999", 3666) == 3666, "the floor cannot exceed the current cache");
    // floor inactive: no shortfall can veto - the default path shrinks as before
    check(shrink_allowed(false, 0, 1ll << 40, 64ll << 20, 256ll << 20), "no floor, any shortfall shrinks");
    // floor active, the shrink stays at or above it: proceed, the floor is not crossed
    check(shrink_allowed(true, 400, 392, 6ll << 30, 256ll << 20), "keep above the floor shrinks");
    // a reserve-only shortfall (1 GiB free against a 256 MiB tail): the floor holds the cache and the
    // reserve is the one that goes unsatisfied
    check(!shrink_allowed(true, 100, 392, 1ll << 30, 256ll << 20), "reserve-only shortfall: the floor vetoes");
    // the boundary: free exactly at the tail still counts as fitting
    check(!shrink_allowed(true, 100, 392, 256ll << 20, 256ll << 20), "free == the tail still lets the floor veto");
    // a shortfall below the mandatory amount (64 MiB free against a 256 MiB tail): the floor yields
    check(shrink_allowed(true, 0, 392, 64ll << 20, 256ll << 20), "mandatory short: the floor yields");
    std::printf("cache_floor_test: %s\n", g_fail ? "FAIL" : "PASS");
    return g_fail ? 1 : 0;
}
