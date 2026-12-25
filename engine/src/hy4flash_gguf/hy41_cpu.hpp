#pragma once
#include "own/swiglu_math.hpp"
#include "strata/quant/act.hpp"
#include "strata/quant/dot.hpp"
#include <algorithm>
#include <array>
#include <stdexcept>

namespace strata::hy4_flash {

// Reference path for mixed GGUF expert types. Use the original encoded rows
// directly. All three planes have shape [1536, 1536, 512] in this family.
struct Hy41CpuPlane {
    static constexpr int dim = 1536;
    const uint8_t* data;
    const quant::DotKernel* dot;
    std::size_t row;

    Hy41CpuPlane(const void* ptr, int type) :
        data(static_cast<const uint8_t*>(ptr)),
        dot(quant::dot_kernel(static_cast<quant::Type>(type), quant::Arith::Avx2)),
        row(quant::row_bytes(type, dim)) {
        if (!dot) dot = quant::dot_kernel(static_cast<quant::Type>(type), quant::Arith::Generic);
        if (!data || !row || !dot || dot->act != quant::Type::Q8_K)
            throw std::runtime_error("Hy4.1 CPU reference requires a Q8_K dot for GGUF type " + std::to_string(type));
    }
    float product(int id, int r, const void* x) const {
        float result;
        dot->fn(dim, &result, data + (std::size_t(id) * dim + r) * row, x);
        return result;
    }
};

struct Hy41CpuExpert {
    Hy41CpuPlane gate, up, down;
    float clamp;

    void compute(int id, const float* input, float* parts) const {
        constexpr int dim = Hy41CpuPlane::dim;
        alignas(64) uint8_t act[dim / 256 * quant::kBlockQ8_K];
        alignas(64) float mid[dim];
        quant::quantize_q8_K_ref(input, act, dim);
        for (int r = 0; r < dim; ++r) {
            const float g = std::fmin(clamp, gate.product(id, r, act));
            const float u = std::clamp(up.product(id, r, act), -clamp, clamp);
            mid[r] = own::own_silu(g) * u;
        }
        quant::quantize_q8_K_ref(mid, act, dim);
        for (int r = 0; r < dim; ++r) parts[r] = down.product(id, r, act);
    }
};
} // namespace strata::hy4_flash
