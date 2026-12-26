// src/hy4flash_gguf/engram_unpack.cpp - Engram row decoders (scalar reference sequence + AVX2).
//
// Every path reproduces the bit pattern of the existing decoders:
//   F8_E4M3: the 256-entry LUT of fp8.hpp (dequant_f8_e4m3_row), optionally multiplied elementwise by the row's
//            BF16 scale in fp32 (the HPC reference applies v *= scale[row] before the RMSNorm).
//   Q8_0:    the fp16 delta and int8 multiply of dequant_q8_0_row in forward.cu.
// The AVX2 versions load the same table floats and use the same single-precision multiply, so they are bitwise
// equal to the scalar path (checked by hy4_flash_engram_provider_test over all 256 byte values and edge rows).
#include "strata/hy4flash_gguf/engram_provider.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif

namespace strata::hy4_flash {
namespace {

const std::array<float, 256>& f8_values() {
    static const std::array<float, 256> values = [] {
        std::array<float, 256> table{};
        for (int i = 0; i < 256; ++i) {
            const int magnitude = i & 127, exponent = magnitude >> 3, mantissa = magnitude & 7;
            const float value = magnitude == 127 ? std::numeric_limits<float>::quiet_NaN() :
                exponent == 0 ? std::ldexp(float(mantissa), -9) :
                                std::ldexp(1.f + float(mantissa) / 8.f, exponent - 7);
            table[i] = i & 128 ? -value : value;
        }
        return table;
    }();
    return values;
}

// fp16 -> fp32 exactly as dequant_q8_0_row in forward.cu builds it (subnormals included).
inline float q8_delta(const uint8_t* src) {
    uint16_t h;
    std::memcpy(&h, src, 2);
    const uint32_t sign = (uint32_t) (h & 0x8000u) << 16;
    const int exp = (h >> 10) & 0x1f;
    const uint32_t man = h & 0x3ffu;
    if (exp == 0) {
        float d = (float) man * 5.9604645e-8f;
        if (sign) d = -d;
        return d;
    }
    const uint32_t bits = sign | (uint32_t) ((exp - 15 + 127) << 23) | (man << 13);
    float d;
    std::memcpy(&d, &bits, 4);
    return d;
}

#if defined(__x86_64__) || defined(__i386__)
// The E4M3 magnitude fits exactly in the low four exponent bits and
// high three fraction bits of binary16. Correct its bias by an exact
// power of two *before* the BF16 multiply, including subnormal values.
// Magnitude 127 is a signed quiet NaN, not a finite binary16 value.
__attribute__((target("avx2,f16c")))
void f8_96(const uint8_t* src, float scale, float* dst) {
    const auto vs = _mm256_set1_ps(scale);
    for (int i = 0; i < 96; i += 8) {
        const auto bytes = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(src+i));
        const auto u = _mm_cvtepu8_epi16(bytes);
        const auto m = _mm_and_si128(u, _mm_set1_epi16(127));
        const auto nan = _mm_cmpeq_epi16(m, _mm_set1_epi16(127));
        const auto h = _mm_or_si128(_mm_slli_epi16(_mm_and_si128(u, _mm_set1_epi16(128)), 8),
                                     _mm_blendv_epi8(_mm_slli_epi16(m, 7), _mm_set1_epi16(0x7e00), nan));
        const auto v = _mm256_mul_ps(_mm256_cvtph_ps(h), _mm256_set1_ps(256.f));
        _mm256_storeu_ps(dst+i, _mm256_mul_ps(v, vs));
    }
}

__attribute__((target("avx2"))) void f8_avx2(const uint8_t* src, int n, bool scaled, float scale, float* dst) {
    if (n == 96 && __builtin_cpu_supports("f16c")) return f8_96(src, scale, dst);
    const float* table = f8_values().data();
    const __m256 vs = _mm256_set1_ps(scale);
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m128i bytes = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(src + i));
        const __m256i idx = _mm256_cvtepu8_epi32(bytes);
        __m256 v = _mm256_i32gather_ps(table, idx, 4);
        if (scaled) v = _mm256_mul_ps(v, vs);
        _mm256_storeu_ps(dst + i, v);
    }
    for (; i < n; ++i) dst[i] = scaled ? table[src[i]] * scale : table[src[i]];
}

__attribute__((target("avx2"))) void q8_avx2(const uint8_t* src, int n, float* dst) {
    for (int b = 0; b * 32 < n; ++b) {
        const float d = q8_delta(src + (std::size_t) b * 34);
        const uint8_t* q = src + (std::size_t) b * 34 + 2;
        const int count = n - b * 32 < 32 ? n - b * 32 : 32;
        const __m256 vd = _mm256_set1_ps(d);
        int i = 0;
        for (; i + 8 <= count; i += 8) {
            const __m128i bytes = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(q + i));
            const __m256i vi = _mm256_cvtepi8_epi32(bytes);
            const __m256 v = _mm256_mul_ps(_mm256_cvtepi32_ps(vi), vd);
            _mm256_storeu_ps(dst + b * 32 + i, v);
        }
        for (; i < count; ++i) dst[b * 32 + i] = d * (float) (int8_t) q[i];
    }
}
#endif

} // namespace

float engram_bf16_to_f32(uint16_t bits) {
    const uint32_t u = (uint32_t) bits << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

void engram_dequant_f8_e4m3_row(const uint8_t* src, int n, float* dst) {
    const float* values = f8_values().data();
    for (int i = 0; i < n; ++i) dst[i] = values[src[i]];
}

void engram_dequant_f8_e4m3_scaled_row(const uint8_t* src, int n, float scale, float* dst) {
    const float* values = f8_values().data();
    for (int i = 0; i < n; ++i) dst[i] = values[src[i]] * scale;
}

void engram_dequant_q8_0_row(const uint8_t* src, int n, float* dst) {
    for (int b = 0; b * 32 < n; ++b) {
        const float d = q8_delta(src + (std::size_t) b * 34);
        const int8_t* q = reinterpret_cast<const int8_t*>(src + (std::size_t) b * 34 + 2);
        for (int i = 0; i < 32 && b * 32 + i < n; ++i) dst[b * 32 + i] = d * (float) q[i];
    }
}

void engram_dequant_f8_e4m3_plain_row_avx2(const uint8_t* src, int n, float* dst) {
#if defined(__x86_64__) || defined(__i386__)
    f8_avx2(src, n, false, 1.0f, dst);
#else
    engram_dequant_f8_e4m3_row(src, n, dst);
#endif
}

void engram_dequant_f8_e4m3_row_avx2(const uint8_t* src, int n, float scale, float* dst) {
#if defined(__x86_64__) || defined(__i386__)
    f8_avx2(src, n, true, scale, dst);
#else
    engram_dequant_f8_e4m3_scaled_row(src, n, scale, dst);
#endif
}

void engram_dequant_q8_0_row_avx2(const uint8_t* src, int n, float* dst) {
#if defined(__x86_64__) || defined(__i386__)
    q8_avx2(src, n, dst);
#else
    engram_dequant_q8_0_row(src, n, dst);
#endif
}

#if defined(__x86_64__) || defined(__i386__)
__attribute__((target("avx2,f16c")))
static void f8_half(const uint8_t* src, int n, float scale, uint16_t* dst) {
    const auto factor = _mm256_set1_ps(scale);
    const float* table = f8_values().data();
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        const auto bytes = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(src + i));
        const auto v = _mm256_i32gather_ps(table, _mm256_cvtepu8_epi32(bytes), 4);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i),
                         _mm256_cvtps_ph(_mm256_mul_ps(v, factor), _MM_FROUND_TO_NEAREST_INT));
    }
    for (; i < n; ++i) dst[i] = _cvtss_sh(table[src[i]] * scale, _MM_FROUND_TO_NEAREST_INT);
}
#endif

bool engram_f8_to_half(const uint8_t* src, int n, uint16_t scale, uint16_t* out) {
#if defined(__x86_64__) || defined(__i386__)
    if (engram_provider_avx2() && __builtin_cpu_supports("f16c")) {
        f8_half(src, n, engram_bf16_to_f32(scale), out);
        return true;
    }
#endif
    return false;
}

bool engram_provider_avx2() {
#if defined(__x86_64__) || defined(__i386__)
    static const bool available = [] {
        __builtin_cpu_init();
        return __builtin_cpu_supports("avx2") != 0;
    }();
    return available;
#else
    return false;
#endif
}

} // namespace strata::hy4_flash
