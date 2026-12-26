#pragma once

#include <cstdint>
#include <list>
#include <memory>
#include <vector>

namespace strata::hy4_flash {

struct ServeState;

// Host images of committed pool-aligned prefixes. A single serving thread owns
// this store. The device allocations remain in place for captured CUDA graphs.
class ConversationCache {
public:
    ConversationCache(int mib, int slots);
    ~ConversationCache();
    void reserve(const ServeState& state, int slots);
    void finish(uint64_t rng, bool complete = true) {
        rng_ = rng;
        rng_complete_ = complete;
    }
    bool restored_rng(uint64_t& rng) const {
        if (!rng_valid_) return false;
        rng = rng_;
        return true;
    }
    int resume(const ServeState& state, float* hidden, const std::vector<int32_t>& live,
               const std::vector<int32_t>& prompt, bool keep_turn);
    void clear();

private:
    struct Pinned;
    std::unique_ptr<Pinned> pinned_;
    uint64_t rng_ = 0;
    bool rng_valid_ = false;
    bool rng_complete_ = false;
    struct Image {
        std::vector<int32_t> ids;
        std::unique_ptr<unsigned char[]> rows;
        size_t bytes = 0;
        int first_reusable = 0;
    };
    void event(const char* name, int tokens) const;
    std::list<Image> entries_;
    int first_reusable_ = 0;
    size_t budget_, slots_, used_ = 0, evictions_ = 0;
};

} // namespace strata::hy4_flash
