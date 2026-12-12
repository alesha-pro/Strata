// Host-only checks for the verifier's graph selection. qsa_topk_parity checks the device's selected ids.
#include "strata/core/qsa_topk_policy.hpp"

#include <cstdio>
#include <cstdlib>

using namespace strata::core;

namespace {
void check(bool value, const char* description) {
    if (!value) { std::fprintf(stderr, "FAIL: %s\n", description); std::exit(1); }
}
}  // namespace

int main() {
    constexpr int64_t capacity = 131072;
    const char* invalid[] = {nullptr, "", "0", "-1", "1024k", " 65536", "131073", "9223372036854775808"};
    for (const char* value : invalid)
        check(qsa_split_threshold(value, capacity, nullptr, nullptr, false) == 0, "unset or invalid threshold");
    check(qsa_split_threshold("131072", capacity, nullptr, nullptr, false) == capacity, "threshold at capacity");
    check(qsa_split_threshold("65536", capacity, "0", nullptr, false) == 0, "split pinned off");
    check(qsa_split_threshold("65536", capacity, "1", nullptr, false) == 0, "split pinned on");
    check(qsa_split_threshold("65536", capacity, nullptr, "1", false) == 0, "reference kernel wins");
    check(qsa_split_threshold("65536", capacity, nullptr, nullptr, true) == 0, "long select wins");

    const int64_t at = qsa_split_threshold("65536", capacity, nullptr, nullptr, false);
    check(at == 65536, "valid threshold");
    check(!qsa_use_split_graph(0, capacity - 1, 1), "off by default");
    check(!qsa_use_split_graph(at, at - 17, 16), "last cell below threshold");
    check(qsa_use_split_graph(at, at - 16, 16), "16 rows reach threshold exactly");
    check(!qsa_use_split_graph(at, at - 16, 17), "17 rows keep the original graph above threshold");
    check(qsa_use_split_graph(at, capacity - 1, 1), "single-row decode above threshold");
    check(!qsa_use_split_graph(at, 0, 1), "return to a short context");
    std::puts("qsa_topk_policy_test: PASS");
    return 0;
}
