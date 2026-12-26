// Bulk expert planes are consumed by DMA, not read again by the CPU.
#include <cstddef>
#include <cstring>
#include <utility>
#include <cstdint>
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#endif

namespace strata::hy4_flash {

std::pair<int,int> prefill_packet_jobs(int n, const std::size_t* plane, const std::size_t* stride,
                                       std::size_t lo, std::size_t hi) {
    // Mixed layers may have different plane widths. Only dispatch tasks
    // touching this packet, even if a split falls halfway through a row.
    const auto job = [&](std::size_t pos) {
        const int r = pos >= plane[2] ? 2 : pos >= plane[1] ? 1 : 0;
        return r*n + int((pos-plane[r])/stride[r]);
    };
    return {job(lo), job(hi-1)+1};
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx2")))
static void stream_plane(char* dst, const char* src, std::size_t bytes) {
    for (; bytes >= 128; bytes -= 128, src += 128, dst += 128) {
        for (int j = 0; j < 4; ++j) {
            const auto x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + 32*j));
            _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + 32*j), x);
        }
    }
    if (bytes) std::memcpy(dst, src, bytes);
    _mm_sfence(); // publish this worker's non-temporal stores before signalling completion
}
#endif

void copy_prefill_plane(char* dst, const char* src, std::size_t bytes) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    static const bool avx2 = __builtin_cpu_supports("avx2");
    if (avx2 && bytes >= 65536 && !(reinterpret_cast<std::uintptr_t>(dst) & 31))
        return stream_plane(dst, src, bytes);
#endif
    std::memcpy(dst, src, bytes);
}
} // namespace strata::hy4_flash
