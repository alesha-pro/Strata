// SPDX-License-Identifier: MIT
// Diagnostic-only parallel top three. Equal scores prefer the smaller ID.
#include <cub/block/block_reduce.cuh>
#include <cfloat>

namespace trace_head {
struct Choice {
    int token;
    float logit;
};
struct Triple {
    Choice choices[3];
    __host__ __device__ void insert(Choice c) {
        for (int i = 0; i < 3; ++i) {
            Choice other = choices[i];
            if (c.logit > other.logit || (c.logit == other.logit && c.token < other.token)) {
                choices[i] = c;
                c = other;
            }
        }
    }
};
struct Combine {
    __device__ Triple operator()(Triple a, Triple b) const {
        for (auto c : b.choices) a.insert(c);
        return a;
    }
};
static __global__ void top3_tiles(const float* x, Triple* y, int vocab) {
    using Reduce = cub::BlockReduce<Triple, 256>;
    __shared__ typename Reduce::TempStorage tmp;
    Triple local = {{{-1,-FLT_MAX}, {-1,-FLT_MAX}, {-1,-FLT_MAX}}};
    for (int t = blockIdx.x*256 + threadIdx.x; t < vocab; t += 8*256) {
        float logit = x[blockIdx.y*vocab+t];
        if (logit > local.choices[2].logit) local.insert({t, logit});
    }
    Triple result = Reduce(tmp).Reduce(local, Combine{});
    if (!threadIdx.x) y[blockIdx.y*8+blockIdx.x] = result;
}
} // namespace trace_head
