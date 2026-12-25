// SPDX-License-Identifier: MIT
#include "peer_prompt.hpp"
#include "peer_plan.hpp"
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <cassert>
#include <set>

using namespace strata::hy4_flash::peer;

int main() {
    static_assert(prompt_boundary(0, 4, 128) == 0);
    static_assert(prompt_boundary(127, 4, 128) == 0);
    static_assert(prompt_boundary(196, 4, 128) == 128);
    static_assert(prompt_boundary(188, 4, 128) == 128);
    static_assert(prompt_boundary(4096, 4, 128) == 4096);
    static_assert(prompt_boundary(4115, 4, 127) == 0);
    static_assert(prompt_boundary(199, 4, 4) == 196);
    const auto exact = fit(4,100,{12800,12800,12800,12800});
    for (auto slots : exact) assert(slots == 128);
    const auto shifted = fit(4,100,{8000,15000,15000,15000});
    assert(shifted[0] == 80 && shifted[1] == 144 && shifted[2] == 144 && shifted[3] == 144);
    const auto partial_fit = fit(2,100,{16099,25600});
    assert(partial_fit[0] == 160 && partial_fit[1] == 256);
    Heat uniform{};
    uniform.fill(1);
    const auto full = place(uniform, 4, {128,128,128,128});
    std::set<std::pair<int,int>> seen;
    for (int i = 0; i < experts; ++i) {
        assert(full.owner[i] == i % 4 && full.slot[i] == i / 4);
        assert(seen.emplace(full.owner[i], full.slot[i]).second);
    }
    for (int g = 0; g < 4; ++g) assert(full.load[g] == 128 && !full.staged[g]);
    Heat skew{};
    for (int i = 0; i < 128; ++i) skew[i*4] = 1000;
    const auto balanced = place(skew, 4, {128,128,128,128});
    for (int g = 0; g < 4; ++g) assert(balanced.load[g] == 32000);
    const auto partial = place(skew, 2, {160,256});
    seen.clear();
    for (int i = 0; i < experts; ++i) {
        assert(!skew[i] || partial.slot[i] >= 0);
        assert(seen.emplace(partial.owner[i],partial.slot[i]).second);
    }
    assert(partial.resident[0] == 160 && partial.resident[1] == 256);
    assert(partial.staged[0] == 48 && partial.staged[1] == 48);
    bool refused = false;
    try { place(skew, 2, {257,256}); } catch (const std::invalid_argument&) { refused = true; }
    assert(refused);
}
