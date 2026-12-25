// SPDX-License-Identifier: MIT
#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <fstream>
#include <limits>
#include <map>
#include <numeric>
#include <stdexcept>

namespace strata::hy4_flash::peer {

constexpr int experts = 512, picks = 16, dim = 1536;
using Heat = std::array<uint64_t, experts>;
using Map = std::array<int32_t, experts>;

inline std::map<int, Heat> answer_counts(const char* path) {
    std::map<int, Heat> counts;
    if (!path || !*path) return counts;
    std::ifstream in(path);
    if (!in) throw std::runtime_error("EP: cannot open answer counts");
    int layer, id;
    int64_t n;
    while (in >> std::ws && !in.eof()) {
        if (!(in >> layer >> id >> n) || layer < 0 || layer > 1023 || id < 0 || id >= experts ||
            n < 0 || uint64_t(n) > std::numeric_limits<uint64_t>::max() / experts)
            throw std::runtime_error("EP: invalid block, expert, answer count");
        counts[layer][id] = uint64_t(n);
    }
    if (counts.empty() || in.bad()) throw std::runtime_error("EP: empty or unreadable answer counts");
    return counts;
}

struct Placement {
    Map owner{}, slot{};
    std::array<int, 4> resident{}, staged{};
    std::array<uint64_t, 4> load{};
};

// Give each rank the same number of complete experts if possible, otherwise
// give the excess to ranks that have room. A slot here spans all trunk layers.
inline std::array<int,4> fit(int ranks, size_t slot_bytes, const std::array<size_t,4>& room) {
    if ((ranks != 2 && ranks != 4) || !slot_bytes) throw std::invalid_argument("EP budget shape");
    std::array<int,4> caps{};
    int total = 0;
    while (total < experts) {
        int before = total;
        for (int g = 0; g < ranks && total < experts; ++g)
            if (size_t(caps[g]) < room[g]/slot_bytes) { ++caps[g]; ++total; }
        if (total == before) break;
    }
    for (int g = 0; g < ranks; ++g) if (!caps[g])
        throw std::runtime_error("EP: no room on a rank after reserving dense weights and scratch");
    return caps;
}

// Take the hottest experts first. Break ties by occupancy then ordinal.
// Every expert has a single owner; nonresident slots are numbered separately
// and encoded as -(slot + 1). They run on CPU in decode and stage in prefill.
inline Placement place(const Heat& heat, int ranks, const std::array<int, 4>& caps) {
    if (ranks != 2 && ranks != 4) throw std::invalid_argument("EP needs 2 or 4 ranks");
    int total = 0;
    for (int r = 0; r < ranks; ++r) {
        if (caps[r] <= 0 || caps[r] > experts) throw std::invalid_argument("EP capacity");
        total += caps[r];
    }
    if (total > experts) throw std::invalid_argument("EP capacities exceed 512");
    Placement p;
    Map order;
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return heat[a] > heat[b]; });
    for (int i = 0; i < experts; ++i) {
        const int e = order[i];
        int best = -1;
        for (int r = 0; r < ranks; ++r) {
            if (i < total && p.resident[r] == caps[r]) continue;
            if (best < 0 || (i >= total ? p.staged[r] < p.staged[best] :
                (p.load[r] < p.load[best] || (p.load[r] == p.load[best] && p.resident[r] < p.resident[best]))))
                best = r;
        }
        p.owner[e] = best;
        if (i < total) {
            p.slot[e] = p.resident[best]++;
            p.load[best] += heat[e];
        } else p.slot[e] = -1 - p.staged[best]++;
    }
    return p;
}

}  // namespace strata::hy4_flash::peer
