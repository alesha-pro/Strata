#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace strata::hy4_flash {

struct DflyAlternative {
    int32_t second = -1;
    float p1 = 1, p2 = 0;
};

// Parent precedes child. A query's depth-th visible row is always its
// depth-th set bit, even when the two branches interleave in storage.
struct DflyTree {
    int32_t token[8]{};
    int32_t pos[8]{};
    uint8_t mask[8]{}, parent[8]{};
    int size = 0;

    void root(int32_t anchor, int base) {
        size = 1;
        token[0] = anchor;
        pos[0] = base;
        mask[0] = 1;
    }
    int child(int p, int32_t id) const {
        for (int i = p + 1; i < size; ++i)
            if (parent[i] == p && token[i] == id) return i;
        return -1;
    }
    int append(int p, int32_t id) {
        if (p < 0 || p >= size || size == 8 || id < 0) return -1;
        const int found = child(p, id);
        if (found >= 0) return found;
        const int i = size++;
        parent[i] = uint8_t(p);
        token[i] = id;
        pos[i] = pos[p] + 1;
        mask[i] = uint8_t(mask[p] | (1u << i));
        return i;
    }
    int depth(int i) const { return pos[i] - pos[0]; }
    int ancestor(int i, int d) const {
        while (depth(i) > d) i = parent[i];
        return i;
    }
};

struct TreeCommit {
    int32_t path, bonus, accepted, stop;
};
static_assert(sizeof(TreeCommit) == 16, "one verdict packet");

#ifdef __CUDACC__
__host__ __device__
#endif
inline TreeCommit walk_dfly_tree(const DflyTree& t, const int* pred, const int* stop_ids, int stops) {
    int depth = 0;
    int row = 0;
    while (true) {
        const int y = pred[row];
        int stop = 0;
        for (int i = 0; i < stops; ++i) stop |= stop_ids[i] == y;
        int next = -1;
        if (y >= 0 && !stop)
            for (int i = row + 1; i < t.size; ++i)
                if (t.parent[i] == row && t.token[i] == y) { next = i; break; }
        if (next < 0) {
            return {t.mask[row], y, depth, y < 0 ? -1 : stop};
        }
        row = next;
        ++depth;
    }
}

// DFly2.1 predicts slots in parallel. Its correction head is conditioned
// on the main path, so the sibling's later slots are shared proposals,
// never assumed to have the true conditional probability of that branch.
inline DflyTree make_dfly_tree(int anchor, int base, int budget, const int32_t* top,
                               const DflyAlternative* alt, const int32_t* copy, int copied) {
    DflyTree t;
    t.root(anchor, base);
    budget = std::clamp(budget, 0, 7);
    if (!budget) return t;
    // A suffix gets up to two slots. Shared prefixes cost only one row.
    if (copied >= 2 && budget >= 3) {
        int at = 0;
        for (int j = 0; j < 2; ++j) at = t.append(at, copy[j]);
        at = 0;
        for (int j = 0; t.size <= budget && j < budget; ++j) at = t.append(at, top[j]);
        return t;
    }

    // Best first expansion by cumulative log probability. Restrict the
    // fork to the first two predictions and spend the rest on depth.
    struct Leaf { int p, id; float logp; bool sibling; };
    Leaf q[3];
    int n = 0;
    bool forked = false;
    auto expand = [&](int p, float score) {
        const int j = t.depth(p);
        if (j >= budget) return;
        const auto& a = alt[j];
        q[n++] = {p, top[j], score + std::log(std::max(1e-12f, a.p1)), false};
        if (!forked && j < 2 && t.size < budget && a.second >= 0 && a.second != top[j] &&
            a.p1 < 0.82f && a.p2 >= 0.12f) {
            q[n++] = {p, a.second, score + std::log(a.p2), true};
            forked = true;
        }
    };
    expand(0, 0);
    while (n && t.size <= budget) {
        int best = n == 2 && q[1].logp > q[0].logp ? 1 : 0;
        // A confident continuation must not starve an admitted sibling.
        if (t.size == budget && n == 2 && q[1 - best].sibling) best = 1 - best;
        const auto f = q[best];
        q[best] = q[--n];
        const int row = t.append(f.p, f.id);
        if (row < 0) break;
        expand(row, f.logp);
    }
    return t;
}

}  // namespace strata::hy4_flash
