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
    static_assert(prompt_passes(3,4096,262144) == 64);
    static_assert(prompt_passes(3,4096,4101) == 3);
    static_assert(prompt_passes(3,4096,4096) == 1);
    static_assert(prompt_passes(3,4096,0) == 0);
    static_assert(prompt_passes(3,133,141) == 36);
    static_assert(prompt_passes(0,4096,4101) == 2);
    static_assert(saved_rows(4100,8200,4096) == 8191);
    static_assert(saved_rows(8200,4192,4096) == 4096);
    static_assert(reusable_rows(184,184,262,4,4096) == 184);
    static_assert(reusable_rows(184,184,4200,4,4096) == 0);
    static_assert(reusable_rows(4190,4224,4200,4,4096) == 4188);
    static_assert(reusable_rows(4190,8224,4200,4,4096) == 4096);
    static_assert(reusable_rows(4190,4224,8200,4,4096) == 4096);
    static_assert(reusable_rows(4095,4096,4096,4,4096) == 0);
    // Every accepted prefix ends on a full group and has the same
    // per-row layout as fresh computation, in both rewind directions.
    for (int chunk : {4,8,16,64,128}) {
        for (int saved=0; saved<=260; saved+=4) {
            for (int prompt=1; prompt<=260; ++prompt) {
                for (int shared=0; shared<=std::min(saved,prompt-1); shared+=3) {
                    int n = reusable_rows(shared,saved,prompt,4,chunk);
                    assert(n%4==0 && n<=shared);
                    assert(n%chunk==0 || (n/chunk==prompt/chunk && n/chunk==saved/chunk));
                    assert(prompt_passes(3,chunk,prompt-n)+prompt_passes(3,chunk,n)==
                           prompt_passes(3,chunk,prompt));
                }
            }
        }
    }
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
