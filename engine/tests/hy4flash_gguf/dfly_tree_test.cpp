#include "strata/hy4flash_gguf/dfly_tree.hpp"
#include <array>
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace strata::hy4_flash;

#define check(ok) do { if (!(ok)) { std::fprintf(stderr, "check failed at %d: %s\n", __LINE__, #ok); std::abort(); } } while (0)
static int shapes, paths;

static void explore(DflyTree t) {
    ++shapes;
    for (int last = 0; last < t.size; ++last) {
        ++paths;
        std::vector<int> path;
        for (int j = last;; j = t.parent[j]) {
            path.push_back(j);
            if (!j) break;
        }
        std::reverse(path.begin(), path.end());
        int expected = 0, pred[8];
        std::fill_n(pred, 8, -1); // Non-finite unused siblings must not affect the walk.
        const int count = int(path.size());
        for (int d = 0; d < count; ++d) {
            const int i = path[d];
            check(i >= d && t.depth(i) == d && t.ancestor(last, d) == i);
            expected |= 1 << i;
            check(t.mask[i] == expected);
            pred[i] = d + 1 == count ? 900 : t.token[path[d + 1]];
        }
        const auto v = walk_dfly_tree(t, pred, nullptr, 0);
        check(!v.stop && v.bonus == 900 && v.path == expected && v.accepted == count - 1);
        const auto stop = walk_dfly_tree(t, pred, pred, 1);
        check(stop.stop == 1 && stop.path == 1 && stop.accepted == 0 && stop.bonus == pred[0]);
        for (int carry = 0; carry < 4; ++carry) {
            std::array<int, 16> ring{};
            int stage[8]{};
            const int base = 4092 + carry;
            for (int i = 0; i < t.size; ++i) {
                ring[(base + i) & 15] = t.token[i];
                if ((base + t.depth(i) + 1) % 4 == 0) stage[i] = t.token[i];
            }
            int g = 0;
            for (int d = 0; d < count; ++d) {
                const int src = t.ancestor(last, d);
                ring[(base+d)&15] = ring[(base+src)&15];
                if ((base+d+1) % 4 == 0) {
                    stage[g] = stage[src];
                    check(stage[g++] == t.token[path[d]]);
                }
                check(ring[(base+d)&15] == t.token[path[d]]);
            }
            check(g == (carry + count) / 4);
        }
    }
    if (t.size == 8) return;
    for (int i = 0; i < t.size; ++i) {
        DflyTree next = t;
        check(next.append(i, 100 + t.size) == t.size);
        explore(next);
    }
}

int main() {
    DflyTree t;
    t.root(99, 4095);
    explore(t);
    check(shapes == 5914);
    const int32_t ids[] = {1,2,3,4,5,6,7}, copy[] = {9,11};
    DflyAlternative a[7];
    t = make_dfly_tree(0, 10, 7, ids, a, nullptr, 0);
    check(t.size == 8 && t.mask[7] == 255);
    a[0] = {8, .55f, .45f};
    a[1] = {10, .6f, .4f};
    a[2].p1 = .5f;
    t = make_dfly_tree(0, 10, 7, ids, a, nullptr, 0);
    check(t.size == 8 && t.child(0, 8) > 0 && t.child(t.child(0, 8), 2) > 0);
    t = make_dfly_tree(0, 10, 3, ids, a, copy, 2);
    check(t.size == 4 && t.child(0, 1) > 0 && t.child(1, 11) == 2);
    t = make_dfly_tree(0, 10, 7, ids, a, ids, 2);
    check(t.size == 8 && t.mask[7] == 255);
    std::printf("PASS %d topologies, %d paths, all carries\n", shapes, paths);
}
