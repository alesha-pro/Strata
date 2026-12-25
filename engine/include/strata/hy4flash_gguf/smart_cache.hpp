#pragma once
#include "strata/hy4flash_gguf/cpu_experts.hpp"
#include <memory>
#include <vector>

namespace strata::hy4_flash { struct ExpertGroup; }

namespace strata::hy4_flash::smart {

// Capturable dispatch. The attention-only test binaries do not link a CPU
// pool, so the call site depends on this narrow interface only.
struct Runner {
    virtual void run(int block, const float* input, const int32_t* ids, const float* weights,
                     float* parts, float* latent, int tokens, void* stream) const = 0;
    virtual ~Runner() = default;
};

struct Weights {
    int block = 0;
    cpu::NativeFmt fmt;
    const uint8_t* plane[3] = {};
    std::shared_ptr<const void> locked;  // optional aligned copy shared across all blocks
};
// Called on model load, before READY, so pinning does not delay the first decode row.
void lock_planes(std::vector<Weights>& layers);
struct Hints;
struct Config {
    std::shared_ptr<Hints[]> hints;
    int hint_blocks=0;
    int pin_pct=50, min_picks=2, moves=8;
    int peer=-1;
    size_t peer_bytes=0;
    bool canonical=false;
    bool freeze=false, locked_ram=false, pinned_source=false;
    // Optional high end of the primary arena reserved for a cold prompt.
    size_t prompt_bytes=0;
    bool seed_from_prompt=false;
    std::string profile, save_profile;
};
struct Stats {
    uint64_t layers=0, picks=0, hits=0, pinned_hits=0, peer_hits=0;
    uint64_t jobs=0, cpu_ns=0, return_bytes=0, moves=0, evictions=0, dma_bytes=0;
    uint64_t unique=0, committed=0, seed_bytes=0, peer_bytes=0;
    uint64_t prompt_d2d_bytes=0;
    int capacity=0, resident=0;
};

// Owns its peer allocation and service threads. The caller retains the
// primary VRAM arena, CPU pool and host weights until after destruction.
class SmartExpertCache final : public Runner {
public:
    SmartExpertCache(const std::vector<Weights>& layers, void* arena, size_t bytes,
                     CpuExperts& cpu, const Config& config);
    ~SmartExpertCache() override;
    SmartExpertCache(const SmartExpertCache&)=delete;
    SmartExpertCache& operator=(const SmartExpertCache&)=delete;
    void run(int block, const float* input, const int32_t* ids, const float* weights,
             float* parts, float* latent, int tokens, void* stream) const override;
    // Primary GPU only. Read committed slots on the same trunk stream.
    // The int32 map is borrowed until the next call; no prompt admissions.
    const int32_t* prefill_view(int block, ExpertGroup& group, int& slots, void* stream) const;
    // Change the loan only between synchronized forward passes. Returning
    // space preserves both the committed map and any unpublished spare.
    // During a grouped pass, refill the returned space from its cold banks.
    // Always call lend_prompt(0) after draining the trunk before decode.
    void lend_prompt(size_t bytes, bool from_banks = false);
    // Supply every bank in order on the consumer stream before releasing it.
    // Finish each layer even if it had no cold routes.
    void restore_bank(int block, const ExpertGroup& bank, const int32_t* ids, int n, void* stream);
    void finish_prompt_layer(int block, void* stream);
    int prompt_slots(int block, ExpertGroup& group, int32_t* slots) const;
    // After synchronization of the caller's inference stream.
    bool check(std::string& error) const;
    Stats stats() const;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
bool enabled();
// The small-window native product uses Q8_1; the indexed fallback uses rule E.
bool uses_q8_1(int gate_type, int down_type);
Config config_from_env();
} // namespace strata::hy4_flash::smart
