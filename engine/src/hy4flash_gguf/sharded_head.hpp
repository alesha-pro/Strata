// SPDX-License-Identifier: MIT
#pragma once

#include <memory>

namespace strata::hy4_flash::own {

// One immutable vocabulary partition per EP rank. Owned by the same
// residency as the CUDA graphs, so replay needs no host pointer updates.
class ShardedHead {
    struct Impl;
    std::unique_ptr<Impl> impl;
public:
    // One MMVQ grid can process two eight-column tiles per rank.
    static constexpr int kMaxRows = 16;
    ShardedHead();
    ~ShardedHead();
    static int mode();
    bool prepare(int ranks, const void* weights, int type, int input, int vocab, void* stream);
    void run(const void* q8, float* logits, int rows, int candidates, void* stream);
};

}  // namespace strata::hy4_flash::own
