#pragma once
#if !defined(__HIPCC__)
#include "strata/core/emulate.hpp"
#include <cuda_runtime.h>
#include <cstdlib>

namespace strata::kernels {

inline unsigned w2_3090_mask() {
    static const unsigned requested = [] {
        const char* p = std::getenv("STRATA_W2_3090");
        return p ? static_cast<unsigned>(std::strtoul(p, nullptr, 0)) : 0u;
    }();
    if (!requested) return 0;

    int dev;
    if (cudaGetDevice(&dev) != cudaSuccess) return 0;
    static thread_local int last = -1;
    static thread_local bool match = false;
    if (dev != last) {
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess) return 0;
        match = (prop.major == 8 && prop.minor == 6 && prop.multiProcessorCount == 82) ||
                (!strata::emulated_cc() && prop.major == 8 && prop.minor == 9 && prop.multiProcessorCount == 128);
        last = dev;
    }
    return match ? requested : 0u;
}

template<int V>
__device__ __forceinline__ void w2_stage(uint4 (&dst)[V],
                                         const uint4* src, int lane) {
#pragma unroll
    for (int i = lane; i < V; i += 32) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(dst + i));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                     :: "r"(addr), "l"(src + i) : "memory");
#else
        dst[i] = src[i];
#endif
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n\tcp.async.wait_group 0;" ::: "memory");
#endif
    __syncwarp();
}

}  // namespace strata::kernels
#endif
