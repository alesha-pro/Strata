#pragma once

#include "strata/hy4flash_gguf/cpu/native_expert.hpp"
#include "strata/hy4flash_gguf/window.hpp"
#include <cstdint>
#include <memory>
#include <string>

namespace strata::hy4_flash {

/// Persistent CPU expert pool. Rule E by default; native sm86 smart layers request Q8_1.
class CpuExperts {
public:
    explicit CpuExperts(int workers = 8, bool spread_ccx = false);
    ~CpuExperts();
    CpuExperts(const CpuExperts&) = delete;
    CpuExperts& operator=(const CpuExperts&) = delete;

    static bool make_format(int gu_type, int down_type, int64_t dim, int64_t ff, float clamp,
                            cpu::NativeFmt& out, std::string& err, bool gpu_compatible = false);
    /// Plane pointers are indexed by job. ranks[j] selects the destination for job j.
    bool compute(const cpu::NativeFmt& layer,
                 const uint8_t* const gates[16], const uint8_t* const ups[16],
                 const uint8_t* const downs[16], const int* ranks, int count,
                 const float* input, float* parts, std::string& err);
    // One weight triple per distinct CPU expert. Each routed token owns a separate output.
    struct WindowJob {
        const uint8_t* plane[3]={};
        int entries[kWindowTokens]={};
        int count=0;
    };
    bool compute_window(const cpu::NativeFmt& layer, const WindowJob* jobs,
                        int count, int tokens, const float* input, float* parts, std::string& err,
                        const void* packed_q81 = nullptr);
    // Reduce just the masked ranks in router order. Only one half vector per
    // token crosses the bus; unselected parts are never read.
    static bool weighted_half(const float* parts, const float* weights, const uint32_t* masks,
                              int tokens, int dim, uint16_t* sums);
    // Three contiguous GGUF planes, 512 experts each. Bit j of masks[t]
    // selects rank j of token t. Repeated experts share the weight pass.
    // Optional rank_parts receives unweighted FP32 rows instead of sums.
    // packed_q81 supplies contiguous ActBlock rows instead of float input.
    bool compute_masked(const cpu::NativeFmt& layer, const uint8_t* const planes[3],
                        const int32_t* ids, const float* weights, const uint32_t* masks,
                        int tokens, const float* input, uint16_t* sums, std::string& err,
                        int* unique = nullptr, float* rank_parts = nullptr, const void* packed_q81 = nullptr);
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace strata::hy4_flash
