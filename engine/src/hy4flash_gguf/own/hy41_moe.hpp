// SPDX-License-Identifier: MIT
#pragma once
#include "strata/hy4flash_gguf/attention.hpp"

namespace strata::hy4_flash::sm86 {
constexpr int D = 1536, E = 512, K = 16;
constexpr int FirstMma = 256;
struct Tile { int slot, start, count; };
#ifdef __CUDACC__
__host__ __device__
#endif
constexpr int block_bytes(int t) {
    // Storage per 256 elements. NVFP4 has four 64-element blocks.
    switch (t) {
        case 11: return 110;
        case 12: return 144;
        case 13: return 176;
        case 14: return 210;
        case 16: return 66;
        case 18: return 98;
        case 22: return 82;
        case 23: return 136;
        case 40: return 144;
        default: return 0;
    }
}
constexpr size_t bytes(int t) { return size_t(D) * D / 256 * block_bytes(t); }
// Opt-in two-launch decode. The weighted variant reduces only this rank's
// active picks, in router order. Null slots denote a fully resident layer.
bool fused_window();
int mma_min_tokens();
// Fully resident EP windows. Each recipient has space for m Q8 rows,
// m*K physical slots followed by m masks, and m*K router weights.
struct PeerWindow { void* input; int* slots; float* weights; };
struct PeerTargets { PeerWindow rank[4]; };
void publish_window(PeerTargets targets, int ranks, const int* placement, const float* x,
                    const int* ids, const float* weights, int m, void* stream);
void peer_window(ExpertGroup planes, int gu, int dn, PeerWindow local, float* y,
                 int m, float clamp, void* workspace, void* stream, int ranks);
void weighted(ExpertGroup planes, int gu, int dn, const float* x, const int* ids,
              const int* slot_of, const float* weights, float* y, int m,
              float clamp, void* workspace, void* stream, int ep_ranks = 1);
size_t scratch(int m, bool fp32 = false);

// Planes must be at least two-byte aligned. ids[m,16] are router expert ids,
// slot_of[512] optionally maps them into a larger pool. Negative slots skip
// the pair, leaving parts untouched. All top-16 picks per token are distinct.
// planes.index can instead supply m*16 physical slots
// directly (including masked hit / miss phases). No host sync or allocation.
void run(ExpertGroup planes, int gu, int dn, const float* x, const int* ids, const int* slot_of,
         float* parts, int m, float clamp, void* workspace, void* stream, bool fp32 = false);
void combine(const float* parts, const float* weights, float* y, int m, void* stream);
// Contiguous quantized weights [outputs, inputs] times FP32 [rows, inputs].
// The caller supplies rows*inputs*2 bytes of 16-byte aligned staging.
void dense_int8(int type, const void* weight, const float* x, int inputs, int outputs,
                int rows, float* y, void* packed, void* stream);
// Expert-major prompt: one packed row per token. Each 64-column tile indexes
// the current batch's list of original (token, rank) entries. Only the packed
// SwiGLU scratch uses local indices; final results scatter to the original ranks.
void pack_prompt(const float* x, void* half_input, int m, void* stream);
// Reuse the exact pack_prompt image (2*D bytes per row) on an expert owner.
void run_packed(ExpertGroup planes, int gu, int dn, void* input, const int* ids, const int* slot_of,
                float* parts, int m, float clamp, void* workspace, void* stream);
void run_sorted(ExpertGroup planes, int gu, int dn, void* half_input, int* pairs,
                Tile* tiles, int count, void* hidden, float* parts, float clamp, void* stream);
}  // namespace strata::hy4_flash::sm86
