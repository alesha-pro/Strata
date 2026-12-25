// SPDX-License-Identifier: MIT
#pragma once
#include "own/hy41_moe.hpp"
#include "strata/hy4flash_gguf/hooks.hpp"
#include <memory>

namespace strata::hy4_flash::sm86 {
// One instance per serial forward workspace. Captured passes keep their
// own per-layer map and read live activations and routes on every launch.
class Hybrid final : public SmartExpertCache {
public:
    explicit Hybrid(int workers, int blocks);
    ~Hybrid();
    void bind(ExpertGroup gpu, const int* slots, int slot_count,
              const uint8_t* const host[3], int gu, int dn, float clamp, SmartExpertCache* next);
    void routed(const RouteTap&) override;
    void execute(const float* input, float* parts, float* latent, void* scratch);
    bool finish(std::string& error);
    struct Picks { uint64_t hits=0, misses=0; };
    Picks picks() const; // read after stream synchronization
private:
    struct Impl;
    std::unique_ptr<Impl> p;
};
} // namespace strata::hy4_flash::sm86
