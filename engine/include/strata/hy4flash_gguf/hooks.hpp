#pragma once

#include "strata/hy4flash_gguf/dfly_suffix.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace strata::hy4_flash {

// Borrowed device storage. Enqueue work on stream before returning. The
// predictor sees the normalized FFN input before the router, with null ids
// and weights. The cache sees the actual top-k, in token-major order.
struct RouteTap {
    int block, position, tokens, hidden_dim, experts, top_k;
    const float* hidden;
    const int32_t* ids;
    const float* weights;
    void* stream;
};
// Borrowed host spans until prefetch returns. The last committed token
// ends history and starts inputs. All subsequent inputs are unverified.
struct DraftLookahead {
    const std::vector<int32_t>& history;
    const std::vector<int32_t>& inputs;
};
struct IExpertPredictor {
    virtual ~IExpertPredictor() = default;
    virtual void lookahead(const RouteTap&) = 0;
    virtual void prefetch(const DraftLookahead&) {}
};
struct SmartExpertCache {
    virtual ~SmartExpertCache() = default;
    virtual void routed(const RouteTap&) = 0;
};

// Global row ids including repeats. Fill count * row_bytes on the host
// synchronously, in order, using the original GGUF encoding.
struct EngramBatch {
    const int64_t* ids;
    std::size_t count;
    uint32_t row_bytes, type;
    uint8_t* destination;
};
struct EngramProvider {
    virtual ~EngramProvider() = default;
    virtual bool gather(const EngramBatch&, std::string& error) = 0;
    virtual void prefetch(const DraftLookahead&) {}
};

struct SpecDrafter {
    virtual ~SpecDrafter() = default;
    virtual void begin(const std::vector<int32_t>&, int) {}
    // History includes the last committed token. No rejected guesses survive.
    virtual std::vector<int32_t> propose(const std::vector<int32_t>& history, int limit) = 0;
};

struct Hooks {
    IExpertPredictor* predictor = nullptr;
    SmartExpertCache* cache = nullptr;
    EngramProvider* engram = nullptr;
    SpecDrafter* drafter = nullptr;
    bool observes_routes() const { return predictor || cache; }
    void prefetch(const DraftLookahead& batch) const {
        if (predictor) predictor->prefetch(batch);
        if (engram) engram->prefetch(batch);
    }
};

class SuffixDrafter final : public SpecDrafter {
    bool indexed_;
    DflySuffix lookup_{false};

public:
    explicit SuffixDrafter(bool indexed = false) : indexed_(indexed) {}
    void begin(const std::vector<int32_t>& prompt, int reserve) override {
        if (!indexed_) return;
        lookup_ = DflySuffix(true);
        lookup_.index(prompt, reserve);
    }
    std::vector<int32_t> propose(const std::vector<int32_t>& h, int limit) override {
        if (indexed_) {
            int32_t ids[7];
            const int k = lookup_.propose(h, std::min(limit, 7), ids);
            return {ids, ids + k};
        }
        if (limit <= 0 || h.size() < 3) return {};
        // Longest suffix first, most recent occurrence on ties. Bound scan
        // time independently of the size of the model's context window.
        const auto begin = h.end() - std::min<std::size_t>(h.size(), 8192);
        for (int n = static_cast<int>(std::min<std::size_t>(16, h.size() - 1)); n >= 2; --n) {
            for (auto end = h.end() - 1; end >= begin + n; --end) {
                if (std::equal(end - n, end, h.end() - n))
                    return {end, end + std::min<std::ptrdiff_t>(limit, h.end() - end)};
            }
        }
        return {};
    }
};

inline std::vector<int32_t> checked_draft(SpecDrafter& d, const std::vector<int32_t>& history,
                                          int limit, int64_t vocab) {
    if (limit <= 0) return {};
    auto ids = d.propose(history, limit);
    if (ids.size() > static_cast<std::size_t>(limit))
        throw std::runtime_error("Hy4 drafter exceeded the verification window");
    for (auto id : ids)
        if (id < 0 || id >= vocab) throw std::runtime_error("Hy4 drafter returned an invalid token");
    return ids;
}
} // namespace strata::hy4_flash
