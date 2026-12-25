// Eight 32-value rule-E products per GGUF superblock. Use Strata's MIT
// format tables, not a second set of grids. No BMI2 on the Zen 2 path.
#pragma once
#include <cstdint>
#if defined(__CUDACC__)
#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#define HY4_ROW __device__ __forceinline__
#else
#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#define HY4_ROW inline
#endif
#include "strata/quant/strata-quant-common.h"

namespace strata::hy4_flash::lowbit {

#if defined(__CUDACC__)
__host__
#endif
HY4_ROW constexpr int bytes(int t) {
    return t == 11 ? 110 : t == 16 ? 66 : t == 17 ? 74 : t == 18 ? 98 :
           t == 21 ? 110 : t == 22 ? 82 : t == 13 ? 176 : t == 23 ? 136 : t == 40 ? 144 : 0;
}

HY4_ROW uint16_t u16(const uint8_t* p) { return p[0] | (uint16_t(p[1]) << 8); }
HY4_ROW uint32_t u32(const uint8_t* p) { return u16(p) | (uint32_t(u16(p + 2)) << 16); }

template<int T> HY4_ROW constexpr float unit() {
    return T == 18 ? 0.25f : (T == 16 || T == 17 || T == 22) ? 0.125f : 1.0f;
}
// Q3_K stores its half at the end; all i-quants start with it.
template<int T> HY4_ROW uint16_t d(const uint8_t* p) { return u16(p + (T == 11 ? 108 : 0)); }

template<int T> HY4_ROW int scale(const uint8_t* p, int g, int half) {
    if constexpr (T == 11) {
        const int i = 2*g + half;
        return ((p[96 + (i & 7)] >> (4 * (i >> 3))) & 15) +
               16 * ((p[104 + (i & 3)] >> (2 * (i >> 2))) & 3) - 32;
    }
    if constexpr (T == 13) {
        const uint8_t* s = p + 4;
        return g < 4 ? s[g] & 63 : (s[g+4] & 15) | ((s[g-4] >> 6) << 4);
    }
    if constexpr (T == 23)
        return (((p[4+g/2] >> (4*(g&1))) & 15) | (((u16(p+2) >> (2*g)) & 3) << 4)) - 32;
    int q=0;
    if constexpr (T == 16) q = p[9 + 8*g] >> 4;
    if constexpr (T == 18) q = p[69 + 4*g] >> 4;
    if constexpr (T == 21) q = (p[106 + g/2] >> (4*(g & 1))) & 15;
    if constexpr (T == 17 || T == 22) q = (p[(T == 17 ? 66 : 74) + g] >> (4*half)) & 15;
    return 2*q + 1;
}

HY4_ROW int q5_min(const uint8_t* p, int g) {
    const uint8_t* s = p + 4;
    return g < 4 ? s[g+4] & 63 : (s[g+4] >> 4) | ((s[g] >> 6) << 4);
}

// Four 64-element NVFP4 blocks per 256 weights. The codebook stores
// doubled E2M1 values, so the unsigned E4M3 multiplier includes 1/2.
HY4_ROW float nv_scale(const uint8_t* p, int g, int part) {
    int v = p[36*(g/2) + 2*(g&1) + part] & 127;
    int e = v >> 3;
    if (v == 127) return 0.f;
    return float(e ? (8 + (v&7)) << (e-1) : (v&7)) * (1.f / 1024);
}

struct Grid8 { uint64_t mag; uint8_t neg; };
template<int T> HY4_ROW Grid8 grid(const uint8_t* p, int g, int i) {
    if constexpr (T == 16) {
        return {iq2xxs_grid[p[2 + 8*g + i]], ksigns_iq2xs[(u32(p + 6 + 8*g) >> (7*i)) & 127]};
    } else if constexpr (T == 17) {
        const int code = u16(p + 2 + 8*g + 2*i);
        return {iq2xs_grid[code & 511], ksigns_iq2xs[code >> 9]};
    } else if constexpr (T == 22) {
        const int code = p[2 + 4*g + i] + 256*((p[66 + g] >> (2*i)) & 3);
        return {iq2s_grid[code], p[34 + 4*g + i]};
    } else {
        const uint8_t* pair = p + 2 + 8*g + 2*i;
        if constexpr (T == 18) {
            return {iq3xxs_grid[pair[0]] | (uint64_t(iq3xxs_grid[pair[1]]) << 32),
                    ksigns_iq2xs[(u32(p + 66 + 4*g) >> (7*i)) & 127]};
        } else {
            const int high = p[66 + g] >> (2*i);
            return {iq3s_grid[pair[0] + 256*(high & 1)] |
                    (uint64_t(iq3s_grid[pair[1] + 128*(high & 2)]) << 32), p[74 + 4*g + i]};
        }
    }
}

// Four signed bytes per lane. Lane 8*(group mod 4)+i owns quants 4*i..4*i+3.
template<int T> HY4_ROW uint32_t word(const uint8_t* p, int g, int i) {
    uint32_t out = 0;
    if constexpr (T == 11) {
        for (int j = 0; j < 4; ++j) {
            const int l = 4*i+j;
            const int q = ((p[32 + 32*(g/4) + l] >> (2*(g&3))) & 3) - ((p[l] >> g) & 1 ? 0 : 4);
            out |= uint32_t(uint8_t(q)) << (8*j);
        }
    } else if constexpr (T == 13 || T == 23 || T == 40) {
        for (int j = 0; j < 4; ++j) {
            const int l = 4*i + j;
            int q;
            if constexpr (T == 13)
                q = ((p[48+32*(g/2)+l] >> (4*(g&1))) & 15) | (((p[16+l] >> g) & 1) << 4);
            if constexpr (T == 23)
                q = kvalues_iq4nl[(p[8+16*g+(l&15)] >> (4*(l/16))) & 15];
            if constexpr (T == 40) {
                const auto byte = p[36*(g/2)+4+16*(g&1)+8*(l/16)+(l&7)];
                q = kvalues_fp4[(byte >> (4*((l/8)&1))) & 15];
            }
            out |= uint32_t(uint8_t(q)) << (8*j);
        }
    } else {
        const auto x = grid<T>(p, g, i/2);
        for (int j = 0; j < 4; ++j) {
            const int l = 4*(i&1)+j, q = (x.mag >> (8*l)) & 255;
            out |= uint32_t(uint8_t((x.neg >> l) & 1 ? -q : q)) << (8*j);
        }
    }
    return out;
}
} // namespace strata::hy4_flash::lowbit
#undef HY4_ROW
