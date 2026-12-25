// SPDX-License-Identifier: MIT
#pragma once
#include "own/hy41_moe.hpp"
#include "strata/hy4flash_gguf/hooks.hpp"
#include <memory>

namespace strata::hy4_flash::sm86 {
// One instance per eager forward workspace. The map is snapshotted once
// per layer, before the routing callbacks and both devices see the picks.
class Hybrid final : public SmartExpertCache {
public:
    explicit Hybrid(int workers);
    ~Hybrid();
    void bind(ExpertGroup gpu, const int* slots, int slot_count,
              const uint8_t* const host[3], int gu, int dn, float clamp, SmartExpertCache* next);
    void routed(const RouteTap&) override;
    void execute(const float* input, float* parts, float* latent, void* scratch);
private:
    struct Impl;
    std::unique_ptr<Impl> p;
};
} // namespace strata::hy4_flash::sm86
