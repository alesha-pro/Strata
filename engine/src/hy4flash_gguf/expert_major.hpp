// CUDA GGUF: one expert transfer per logical block, independently tiled attention.
#pragma once

#include "strata/hy4flash_gguf/attention.hpp"
#include <vector>
#include <utility>

namespace strata::hy4_flash {

// Map a nonempty byte range of the compact DMA image to the half-open
// range of (plane, expert) jobs whose payload intersects it.
std::pair<int,int> prefill_packet_jobs(int n, const std::size_t* plane, const std::size_t* stride,
                                       std::size_t lo, std::size_t hi);
void copy_prefill_plane(char* dst, const char* src, std::size_t bytes);

struct ExpertMajor {
    int tokens = 0, tile = 0, hidden = 0, hc = 0, dim = 0, ff = 0, experts = 0, k = 0;
    // The caller lends one contiguous region. No per-layer cudaMalloc, no persistent
    // references into decode slots after the prefill -> decode transition.
    float *state = nullptr, *post = nullptr, *shared = nullptr, *weights = nullptr;
    int32_t *ids = nullptr;
    void *input = nullptr;
    float *parts = nullptr, *latent = nullptr, *output = nullptr, *next = nullptr;
    void *quant = nullptr;
    int32_t *counts = nullptr, *starts = nullptr, *entries = nullptr, *bounds = nullptr;
    void *xq = nullptr, *hq = nullptr;
    float *gate = nullptr, *up = nullptr;
    int row_cap = 0;
    struct PrefillProfile* profile = nullptr;
    int promotion_limit = -1;
    std::vector<unsigned char> promote;
    // EP ranks own their own sorted GEMM scratch and FP32 partials.
    // Reserve only the compact attention staging image on the primary.
    std::size_t peer_stage=0;
    // Whole cold banks already requested while the attention tiles ran.
    std::vector<int32_t> early_ids;
    // Intersection of copy events with disjoint trunk intervals, in ms.
    double copy_overlap_ms() const;
    std::vector<int32_t> histogram(int rows,void* stream);
    bool fp16() const;
    bool supports(int gu, int up, int dn) const;
    bool tile_supported(int n) const;
    std::size_t layout(void* arena = nullptr);
    LatentMoeTile view(int at) const;
    // Return active counts by original id, so the caller can warm the decode tier.
    // Only this histogram, never the full B*k route table, crosses to the CPU.
    std::vector<int32_t> run(const LatentMoeWeights& w, const int32_t* host_slot,
                             float clamp, bool full_tier, void* stream);
};

} // namespace strata::hy4_flash
