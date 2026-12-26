// SPDX-License-Identifier: MIT
#pragma once
#include <cstdlib>
#include <cstdint>

namespace strata::hy4_flash {
struct MlaPerQuery;
struct KvCache;
namespace peer {

// 1 = prompt, 2 = decode/verify, 3 = both. Add 4 to shard QB and RoPE,
// 8 to publish the union of selected linear keys during verification.
// Add 16 to cache verifier prefixes on peers with enough memory, or
// 32 to synchronize resident graph stages through posted step words.
inline int attention_mode() {
    static const int mode = [] {
        const char* ep = std::getenv("STRATA_HY4_FLASH_EP");
        const char* v = std::getenv("STRATA_HY4_FLASH_EP_HEADS");
        return ep && std::atoi(ep) > 1 && v ? std::atoi(v) : 0;
    }();
    return mode;
}

inline bool sequence_parallel() {
    static const bool enabled = [] {
        const char* flag = std::getenv("STRATA_HY4_EP_SEQ_PAR");
        return flag && std::atoi(flag) == 1;
    }();
    return enabled;
}

struct SequenceShape {
    int block, heads, rows, stride, ring, window, max_sel;
    int qt, kt, vt, gate_type, wo_type;
    int qa_type = -1, kva_type = -1;
};

struct SequenceInput {
    int block, rows, base, qa_type, kva_type;
    const uint16_t* hidden;
    const void *qa, *kva;
    const float *qn, *kn;
    const int32_t* positions;
    float eps, rope_base;
    KvCache* cache;
    float* residual;
    void* quantized;
};

struct SequenceOutput {
    const uint16_t* hidden;
    const void *gate, *wo;
    int gate_type, wo_type;
    float* result;
    bool prepared = false;
    // Optional ungated full-width rows for device parity diagnostics.
    float* raw = nullptr;
};

struct AttentionTile {
    int block, heads, rows, n_kv, stride, window, ring;
    const float *query, *rope, *sinks;
    const void *kb, *vb, *lat, *pe;
    int kt, vt;
    const int32_t *pos, *kv_pos, *length, *sel;
    int n_sel, max_sel;
    bool linear, slots;
    const MlaPerQuery* pq;
    float* result;
    // Contiguous linear Q8 rows already present on every peer, in this
    // layer of this superchunk. No reuse across calls or graph replays.
    int resident_rows = 0;
    // Optional 1024-wide normalized latent and the global QB matrix.
    const void* qb = nullptr;
    const void* latent = nullptr;
    int qt = 0;
    float rope_base = 0;
};

} // namespace peer
} // namespace strata::hy4_flash
