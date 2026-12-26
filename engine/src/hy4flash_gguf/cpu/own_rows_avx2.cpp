// AVX2 + F16C tier of Strata's own CPU row kernels (see own_rows_x86.inc).  Compiled with /arch:AVX2 or -mavx2 -mf16c,
// floating-point contraction off.  Only called after own_rows.cpp's cpuid probe says the CPU has the features.
#if defined(_MSC_VER)
#pragma fp_contract(off)
#endif
#define OWN_VNNI 0
#include "own_rows_x86.inc"
#include "own/lowbit.hpp"
#include "own/swiglu_math.hpp"
#include <initializer_list>

namespace strata::hy4_flash::cpu::own_rows {
namespace {
// Decode a weight group once, irrespective of how many rows of a verify
// window chose it. AVX2 maddubs cannot saturate here: magnitudes <= 127,
// activations in [-127,127]. The signed scale enters the widening madd.
template<int T>
inline __m256i unpack(const uint8_t* p, int g) {
    if constexpr (T == 11) {
        const auto lo = _mm256_and_si256(_mm256_srli_epi16(load256(p+32+32*(g/4)), 2*(g&3)), _mm256_set1_epi8(3));
        // Align the sign plane with bit 2. A cleared high bit subtracts 4.
        const auto h = g>=2 ? _mm256_srli_epi16(load256(p),g-2) : _mm256_slli_epi16(load256(p),2-g);
        return _mm256_sub_epi8(lo,_mm256_andnot_si256(h,_mm256_set1_epi8(4)));
    } else if constexpr (T == 13) {
        const auto lo = _mm256_and_si256(_mm256_srli_epi16(load256(p+48+32*(g/2)), 4*(g&1)), _mm256_set1_epi8(15));
        const auto hi = _mm256_and_si256(_mm256_srli_epi16(load256(p+16), g), _mm256_set1_epi8(1));
        return _mm256_or_si256(lo, _mm256_slli_epi16(hi, 4));
    } else if constexpr (T == 23 || T == 40) {
        const auto* src = T == 23 ? p+8+16*g : p+36*(g/2)+4+16*(g&1);
        const auto* table = T == 23 ? kvalues_iq4nl : kvalues_fp4;
        auto v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src));
        auto codes = _mm256_set_m128i(_mm_srli_epi16(v, 4), v);
        if constexpr (T == 40) codes = _mm256_permute4x64_epi64(codes, 0xd8);
        const auto lut = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(table)));
        return _mm256_shuffle_epi8(lut, _mm256_and_si256(codes, _mm256_set1_epi8(15)));
    } else {
        const auto a = lowbit::grid<T>(p,g,0), b = lowbit::grid<T>(p,g,1);
        const auto c = lowbit::grid<T>(p,g,2), d = lowbit::grid<T>(p,g,3);
        const auto mag = _mm256_set_epi64x(d.mag,c.mag,b.mag,a.mag);
        const auto sign = _mm256_set_epi64x(d.neg,c.neg,b.neg,a.neg);
        const auto bits = _mm256_shuffle_epi8(sign, _mm256_set_epi64x(0x0808080808080808LL,0,0x0808080808080808LL,0));
        const auto sel = _mm256_set1_epi64x(0x8040201008040201ULL);
        const auto neg = _mm256_cmpeq_epi8(_mm256_and_si256(bits,sel),sel);
        return _mm256_sub_epi8(_mm256_xor_si256(mag,neg),neg);
    }
}

struct DotBytes { __m256i magnitude, sign; uint32_t xxs = 0; };

template<int T>
inline DotBytes dot_bytes(const uint8_t* p, int g) {
    if constexpr (T == 22) {
        // Four independent scalar loads avoid a microcoded AVX2 qword gather.
        const auto* codes = p+2+4*g;
        const unsigned hi = p[66+g];
        const auto mag = _mm256_set_epi64x(iq2s_grid[codes[3] | ((hi&192)<<2)],
                                            iq2s_grid[codes[2] | ((hi&48)<<4)],
                                            iq2s_grid[codes[1] | ((hi&12)<<6)],
                                            iq2s_grid[codes[0] | ((hi&3)<<8)]);
        const auto bits = _mm256_shuffle_epi8(_mm256_set1_epi32(lowbit::u32(p+34+4*g)),
            _mm256_set_epi64x(0x0303030303030303LL,0x0202020202020202LL,0x0101010101010101LL,0));
        const auto sel = _mm256_set1_epi64x(0x8040201008040201ULL);
        const auto neg = _mm256_cmpeq_epi8(_mm256_and_si256(bits,sel),sel);
        return {mag, _mm256_or_si256(neg,_mm256_set1_epi8(1))};
    } else if constexpr (T == 16 || T == 18) {
        // Each XXS group has four parity-coded signs and one shared scale.
        // IQ2 stores them after four indices into the 8-byte grid. IQ3 uses a
        // separate plane and eight indices into the 4-byte grid.
        const auto* codes = p+2+8*g;
        const auto word = lowbit::u32(T == 16 ? codes+4 : p+66+4*g);
        __m256i mag;
        if constexpr (T == 16) {
            mag = _mm256_set_epi64x(iq2xxs_grid[codes[3]],iq2xxs_grid[codes[2]],
                                    iq2xxs_grid[codes[1]],iq2xxs_grid[codes[0]]);
        } else {
            mag = _mm256_set_epi32(iq3xxs_grid[codes[7]],iq3xxs_grid[codes[6]],
                                   iq3xxs_grid[codes[5]],iq3xxs_grid[codes[4]],
                                   iq3xxs_grid[codes[3]],iq3xxs_grid[codes[2]],
                                   iq3xxs_grid[codes[1]],iq3xxs_grid[codes[0]]);
        }
        // PSIGNB needs +/-1. Leave the magnitudes unsigned for MADDUBSW.
        const auto neg = _mm256_set_epi64x(ksigns64[(word>>21)&127],ksigns64[(word>>14)&127],
                                            ksigns64[(word>>7)&127],ksigns64[word&127]);
        return {mag,_mm256_or_si256(neg,_mm256_set1_epi8(1)),word};
    } else {
        const auto q = unpack<T>(p,g);
        return {_mm256_abs_epi8(q),q};
    }
}

template<int T>
inline __m256i group_scale(const uint8_t* p, int g, const DotBytes& q) {
    if constexpr (T == 16 || T == 18) {
        return _mm256_set1_epi16(short(2*(q.xxs>>28)+1));
    } else if constexpr (T == 11) {
        // Read the two adjacent half-group scales together. A byte shuffle
        // broadcasts the two six-bit values to their respective 128-bit halves.
        const int lo = lowbit::u16(p+96+2*(g&3)) >> (g&4);
        const int hi = lowbit::u16(p+104+2*(g&1)) >> (g&6);
        const int pair = (lo & 0x0f0f) | ((hi & 0x0303)<<4);
        // 0x80 in each odd byte zero-extends the shuffled byte.
        const auto mask = _mm256_set_m128i(_mm_set1_epi16(short(0x8001)), _mm_set1_epi16(short(0x8000)));
        return _mm256_sub_epi16(_mm256_shuffle_epi8(_mm256_set1_epi16(short(pair)),mask), _mm256_set1_epi16(32));
    } else {
        return _mm256_set_m128i(_mm_set1_epi16(short(lowbit::scale<T>(p,g,1))),
                                 _mm_set1_epi16(short(lowbit::scale<T>(p,g,0))));
    }
}

template<int T, int N>
inline void dot_chunk(const uint8_t* w, size_t stride, int64_t k, const void* const* act,
                      int r0, int r1, float* const* out) {
    for (int r=r0; r<r1; ++r) {
        __m256 sums[N][4] = {};
        for (int b=0; b<k/256; ++b) {
            const auto* p = w + stride*r + b*lowbit::bytes(T);
            if constexpr (N > 1 && (T == 11 || T == 16 || T == 18 || T == 22)) {
                if (b+2 < k/256) _mm_prefetch(reinterpret_cast<const char*>(p+2*lowbit::bytes(T)), _MM_HINT_T0);
            }
            const float d = h2f(lowbit::d<T>(p)) * lowbit::unit<T>();
            // The shift counts, half-scale fields and four accumulator
            // indices are all constant for a given superblock group.
#if defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 8
#pragma GCC unroll 8
#endif
            for (int step=0; step<8; ++step) {
                // Visit both groups of one lane before changing lanes. This
                // keeps the tile's M accumulators live across both FMAs without
                // changing the per-lane order (0,4), (1,5), (2,6), (3,7).
                constexpr bool paired = N > 1 && (T == 11 || T == 16 || T == 18 || T == 22);
                const int g = paired ? step/2 + 4*(step&1) : step;
                const auto q = dot_bytes<T>(p,g);
                const auto scale = group_scale<T>(p,g,q);
                for (int t=0; t<N; ++t) {
                    const auto& a = ab(act[t])[8*b+g];
                    const auto pairs = _mm256_maddubs_epi16(q.magnitude,_mm256_sign_epi8(load256(a.q),q.sign));
                    auto& s = sums[t][g&3];
                    const auto dots = _mm256_cvtepi32_ps(_mm256_madd_epi16(pairs,scale));
                    if constexpr (T == 40) {
                        const auto ds = _mm256_set_m128(_mm_set1_ps(lowbit::nv_scale(p,g,1)),
                                                       _mm_set1_ps(lowbit::nv_scale(p,g,0)));
                        s = _mm256_fmadd_ps(dots, _mm256_mul_ps(ds,_mm256_set1_ps(a.d)), s);
                    } else {
                        s = _mm256_fmadd_ps(dots,_mm256_set1_ps(d*a.d),s);
                        if constexpr (T == 13) {
                            const float bias = -h2f(lowbit::u16(p+2)) * lowbit::q5_min(p,g);
                            s = _mm256_fmadd_ps(_mm256_setr_ps(bias,0,0,0,0,0,0,0), _mm256_set1_ps(a.s), s);
                        }
                    }
                }
            }
        }
        for (int t=0; t<N; ++t) out[t][r] = butterfly_x4(sums[t][0],sums[t][1],sums[t][2],sums[t][3]);
    }
}

// Store each token's activation in group order. Only the d field enters
// these symmetric dots. The per-block activation sum is unused.
template<int M>
struct ActTile {
    __m256i q[96][M];
    float d[96][M];
};

template<int T, int M, int L>
inline void lane_dot(const uint8_t* row, int blocks, const ActTile<M>& x, __m256 (&out)[4][M]) {
    // A short tile can keep two independent lanes live. Reuse the header
    // and interleave the table lookups without changing either FMA chain.
    constexpr int lanes = M <= 2 ? 2 : 1;
    __m256 acc[lanes*M] = {};
    for (int b=0; b<blocks; ++b) {
        const auto* p = row + b*lowbit::bytes(T);
        const float d = h2f(lowbit::d<T>(p))*lowbit::unit<T>();
#if defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 8
#pragma GCC unroll 4
#endif
        for (int step=0; step<2*lanes; ++step) {
            const int lane = step%lanes;
            const int g = L+lane+4*(step/lanes);
            const auto q = dot_bytes<T>(p,g);
            const auto scale = group_scale<T>(p,g,q);
            const int i = 8*b+g;
#if defined(__GNUC__) && !defined(__clang__) && defined(__x86_64__)
            // Keep the eight sums in registers at the unpack/dot boundary.
            // Without this constraint GCC spills live sums to schedule the
            // next unpack early. No instructions or memory fence emitted.
            if constexpr (M == 8) {
                __asm__("" : "+x"(acc[0]), "+x"(acc[1]), "+x"(acc[2]), "+x"(acc[3]),
                             "+x"(acc[4]), "+x"(acc[5]), "+x"(acc[6]), "+x"(acc[7])
                           : "x"(q.sign), "x"(q.magnitude), "x"(scale));
            }
#endif
            for (int t=0; t<M; ++t) {
                const auto pairs = _mm256_maddubs_epi16(q.magnitude,_mm256_sign_epi8(x.q[i][t],q.sign));
                const auto dot = _mm256_cvtepi32_ps(_mm256_madd_epi16(pairs,scale));
                auto& sum = acc[lane*M+t];
                sum = _mm256_fmadd_ps(dot,_mm256_set1_ps(d*x.d[i][t]),sum);
            }
#if defined(__GNUC__) && !defined(__clang__) && defined(__x86_64__)
            // IQ3 needs eight independent table loads on the next unpack.
            if constexpr (M == 8 && T == 18) {
                __asm__("" : "+x"(acc[0]), "+x"(acc[1]), "+x"(acc[2]), "+x"(acc[3]),
                             "+x"(acc[4]), "+x"(acc[5]), "+x"(acc[6]), "+x"(acc[7]));
            }
#endif
        }
    }
    for (int l=0; l<lanes; ++l)
        for (int t=0; t<M; ++t) out[L+l][t]=acc[l*M+t];
}

template<int T, int M>
void tiled_rows(const uint8_t* w, size_t stride, int64_t k, const void* const* act,
                int r0, int r1, float* const* out) {
    ActTile<M> x;
    for (int i=0; i<k/32; ++i) {
        for (int t=0; t<M; ++t) {
            const auto& a = ab(act[t])[i];
            x.q[i][t] = load256(a.q);
            x.d[i][t] = a.d;
        }
    }
    // A whole encoded row fits in L1. Walk one or two lanes through all
    // superblocks at a time, keeping at most eight accumulators live.
    for (int r=r0; r<r1; ++r) {
        __m256 sums[4][M];
        const auto* row = w + r*stride;
        lane_dot<T,M,0>(row,k/256,x,sums);
        lane_dot<T,M,2>(row,k/256,x,sums);
        if constexpr (M>2) {
            lane_dot<T,M,1>(row,k/256,x,sums);
            lane_dot<T,M,3>(row,k/256,x,sums);
        }
        for (int t=0; t<M; ++t)
            out[t][r] = butterfly_x4(sums[0][t],sums[1][t],sums[2][t],sums[3][t]);
    }
}

template<int T>
void dot_lowbit(const uint8_t* w, size_t stride, int64_t k, const void* const* act,
                int nt, int r0, int r1, float* const* out) {
    if constexpr (T == 11 || T == 16 || T == 18 || T == 22) {
        if (k==1536 || k==3072) {
            if constexpr (T == 16 || T == 18) {
                if (nt==1) return tiled_rows<T,1>(w,stride,k,act,r0,r1,out);
                if (nt==2) return tiled_rows<T,2>(w,stride,k,act,r0,r1,out);
            }
            if (nt==4) return tiled_rows<T,4>(w,stride,k,act,r0,r1,out);
            if (nt==8) return tiled_rows<T,8>(w,stride,k,act,r0,r1,out);
        }
    }
    // Widths up to eight share the same weight pass. Only the N=1 case
    // needs to keep the four lane accumulators resident at all times.
    while (nt >= 8) {
        dot_chunk<T,8>(w,stride,k,act,r0,r1,out);
        act += 8; out += 8; nt -= 8;
    }
    switch (nt) {
        case 1: return dot_chunk<T,1>(w,stride,k,act,r0,r1,out);
        case 2: return dot_chunk<T,2>(w,stride,k,act,r0,r1,out);
        case 3: return dot_chunk<T,3>(w,stride,k,act,r0,r1,out);
        case 4: return dot_chunk<T,4>(w,stride,k,act,r0,r1,out);
        case 5: return dot_chunk<T,5>(w,stride,k,act,r0,r1,out);
        case 6: return dot_chunk<T,6>(w,stride,k,act,r0,r1,out);
        case 7: return dot_chunk<T,7>(w,stride,k,act,r0,r1,out);
    }
}
} // namespace

void quant_q8_1_avx2(const float* x, std::int64_t k, void* out) { quant_vector<true>(x, k, out); }

// Same operations as own_silu. Keep the uncommon exp underflow and
// overflow cases on the scalar implementation, including a two-step 2^128.
void swiglu_avx2(const float* gate, const float* up, float* out, int n, float clamp) {
    const auto c=[](float x){return _mm256_set1_ps(x);};
    for (int j=0;j<n;j+=8) {
        const auto g=_mm256_min_ps(_mm256_loadu_ps(gate+j),c(clamp));
        const auto u=_mm256_max_ps(_mm256_min_ps(_mm256_loadu_ps(up+j),c(clamp)),c(-clamp));
        const auto x=_mm256_xor_ps(g,c(-0.f));
        if (_mm256_movemask_ps(_mm256_cmp_ps(x,c(87.f),_CMP_GT_OQ))) {
            for (int i=j;i<j+8;++i)
                out[i]=own::own_silu(std::fmin(gate[i],clamp))*std::fmax(-clamp,std::fmin(up[i],clamp));
            continue;
        }
        const auto k=_mm256_floor_ps(_mm256_add_ps(_mm256_mul_ps(x,c(1.44269504088896341f)),c(.5f)));
        auto r=_mm256_fnmadd_ps(k,c(.693145751953125f),x);
        r=_mm256_fnmadd_ps(k,c(1.42860677e-06f),r);
        auto p=c(1.9875691500e-4f);
        for (float a:{1.3981999507e-3f,8.3334519073e-3f,4.1665795894e-2f,1.6666665459e-1f,.5f})
            p=_mm256_fmadd_ps(p,r,c(a));
        const auto y=_mm256_add_ps(_mm256_fmadd_ps(p,_mm256_mul_ps(r,r),r),c(1.f));
        const auto scale=_mm256_castsi256_ps(_mm256_slli_epi32(
            _mm256_add_epi32(_mm256_cvttps_epi32(k),_mm256_set1_epi32(127)),23));
        const auto den=_mm256_add_ps(c(1.f),_mm256_mul_ps(y,scale));
        _mm256_storeu_ps(out+j,_mm256_mul_ps(_mm256_div_ps(g,den),u));
    }
}

bool weighted_half_avx2(const float* parts, const float* weights, uint32_t mask, int dim, uint16_t* sums) {
    __m128i bad = _mm_setzero_si128();
    const auto exp = _mm_set1_epi16(0x7c00);
    for (int i=0; i<dim; i+=8) {
        __m256 sum = _mm256_setzero_ps();
        for (unsigned j=0, bits=mask; bits; ++j, bits>>=1) if (bits&1)
            sum = _mm256_fmadd_ps(_mm256_loadu_ps(parts + size_t(j)*dim + i), _mm256_set1_ps(weights[j]), sum);
        const auto v = _mm256_cvtps_ph(sum, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        bad = _mm_or_si128(bad, _mm_cmpeq_epi16(_mm_and_si128(v,exp),exp));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(sums+i), v);
    }
    return !_mm_movemask_epi8(bad);
}

DotRowsFn lowbit_avx2(int type) {
    switch (type) {
#ifdef STRATA_HY41_SM86_MOE
        case 13: return dot_lowbit<13>;
        case 23: return dot_lowbit<23>;
        case 40: return dot_lowbit<40>;
#endif
        case 11: return dot_lowbit<11>;
        case 16: return dot_lowbit<16>;
        case 17: return dot_lowbit<17>;
        case 18: return dot_lowbit<18>;
        case 21: return dot_lowbit<21>;
        case 22: return dot_lowbit<22>;
        default: return nullptr;
    }
}

const Kernels& avx2_kernels() {
    static const Kernels k = {Tier::Avx2, "avx2", quant_x86, q4k_rows, q6k_rows, q8_0_rows};
    return k;
}
}  // namespace strata::hy4_flash::cpu::own_rows
