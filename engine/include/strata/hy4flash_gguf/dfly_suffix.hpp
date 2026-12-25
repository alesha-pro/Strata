#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>

namespace strata::hy4_flash {

// One index per request. Insert a five-token key only once at least six
// successors are committed. Look back through a bounded chain of collisions,
// preferring the longest exact suffix and the newest one on ties.
class DflySuffix {
    static constexpr int gram = 5, min_copy = 6, buckets = 1 << 16;
    std::vector<int> ends_, previous_;
    std::array<int32_t, 32> chain_{};
    int start_ = 0, predicted_ = 0, issued_ = 0;

    static unsigned bucket(const int32_t* end) {
        uint32_t h = 2166136261u;
        for (int i = -gram; i < 0; ++i) h = (h ^ uint32_t(end[i])) * 16777619u;
        return (h ^ (h >> 16)) & (buckets - 1);
    }

public:
    explicit DflySuffix(bool enabled) : ends_(enabled ? buckets : 0, -1) {}

    // Build during prefill, then extend only with accepted history.
    void index(const std::vector<int32_t>& history, int reserve = 0) {
        if (ends_.empty()) return;
        if (reserve > 0) previous_.reserve(reserve);
        const int limit = (int) history.size() - min_copy;
        for (int end = gram + (int) previous_.size(); end <= limit; ++end) {
            int& last = ends_[bucket(history.data() + end)];
            previous_.push_back(last);
            last = end;
        }
    }

    // Call with a monotonically growing history, including the anchor.
    int propose(const std::vector<int32_t>& history, int cap, int32_t* out) {
        if (ends_.empty() || cap < min_copy || history.size() < gram + min_copy) return 0;
        index(history);
        const int n = (int) history.size();
        const auto* h = history.data();
        int pos = ends_[bucket(h + n)], best = 0, longest = gram - 1;
        for (int probe = 0; pos >= gram && probe < 16; ++probe, pos = previous_[pos - gram]) {
            int matched = 0;
            while (matched < std::min(pos, 32) && h[n - matched - 1] == h[pos - matched - 1]) ++matched;
            if (matched > longest) {
                best = pos;
                longest = matched;
                if (matched == 32) break;
            }
        }
        if (!best) return 0;
        const int count = std::min(cap, n - best);
        std::copy_n(h + best, count, out);
        return count;
    }

    // A long copy can span several eight-row verification windows. Reuse
    // the continuation only when every preceding token, including the
    // target's bonus token, matches the committed history.
    int next(const std::vector<int32_t>& history, int cap, int remaining, int32_t* out) {
        if (ends_.empty() || cap < 1 || remaining < 1) return 0;
        int used = int(history.size()) - start_;
        if (used != issued_ + 1 || used >= predicted_ ||
            !std::equal(chain_.begin(), chain_.begin() + used, history.begin() + start_)) {
            start_ = int(history.size());
            used = 0;
            predicted_ = propose(history, std::min<int>(chain_.size(), remaining), chain_.data());
        }
        const int take = std::min({remaining, cap, predicted_ - used});
        std::copy_n(chain_.data() + used, take, out);
        issued_ = used + take;
        return take;
    }
};

}  // namespace strata::hy4_flash
