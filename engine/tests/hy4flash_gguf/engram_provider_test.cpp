// tests/hy4flash_gguf/engram_provider_test.cpp - Engram row provider: decoder parity, tickets, both backends.
//
// Checks, bitwise:
//   - the F8_E4M3 decoder (scalar and AVX2) against the fp8.hpp LUT over all 256 byte values, with and without
//     a BF16 row scale;
//   - the Q8_0 decoder (scalar and AVX2) against a copy of dequant_q8_0_row from forward.cu;
//   - the Ram (mmap + pool) and Direct (PleReader O_DIRECT) providers: multi-ticket issue/collect, out-of-order
//     collect, out-of-range and negative ids to zero rows, per-row scales, split row ranges, gather_raw.
#include "strata/hy4flash_gguf/engram_provider.hpp"
#include "strata/ngram/ple_reader.hpp"
#include "strata/hy4flash_gguf/engram.hpp"

#include "strata/hy4flash_gguf/fp8.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include <sys/stat.h>
#include <unistd.h>

using namespace strata::hy4_flash;

namespace {

int g_checks = 0;
int g_failures = 0;

#define CHECK(cond)                                                                                                    \
    do {                                                                                                               \
        ++g_checks;                                                                                                    \
        if (!(cond)) {                                                                                                 \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                                                \
            ++g_failures;                                                                                              \
        }                                                                                                              \
    } while (0)

bool same_bits(const float* a, const float* b, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i) {
        uint32_t x, y;
        std::memcpy(&x, a + i, 4);
        std::memcpy(&y, b + i, 4);
        if (x != y) return false;
    }
    return true;
}

uint32_t bits_of(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}

uint64_t g_rng = 0x9E3779B97F4A7C15ull;
uint64_t next_u64() {
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 7;
    g_rng ^= g_rng << 17;
    return g_rng;
}
uint8_t next_byte() { return (uint8_t) (next_u64() >> 32); }

float bf16_to_f32(uint16_t b) {
    const uint32_t u = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

uint16_t random_bf16_scale() {
    // Exponents 118..130 -> about 2^-9 .. 2^3, both signs, random mantissa. No inf/NaN.
    const uint16_t sign = (uint16_t) ((next_u64() & 1) << 15);
    const uint16_t exp = (uint16_t) (118 + (next_u64() % 13));
    const uint16_t man = (uint16_t) (next_u64() & 0x7f);
    return (uint16_t) (sign | (exp << 7) | man);
}

const std::array<float, 256>& reference_f8_table() {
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

// Copy of dequant_q8_0_row in engine/src/hy4flash_gguf/forward.cu.
void reference_q8_0_row(const uint8_t* src, int n, float* out) {
    for (int b = 0; b * 32 < n; ++b) {
        uint16_t h;
        std::memcpy(&h, src + (std::size_t) b * 34, 2);
        const uint32_t sign = (uint32_t) (h & 0x8000u) << 16;
        const int exp = (h >> 10) & 0x1f;
        const uint32_t man = h & 0x3ffu;
        float d;
        if (exp == 0) {
            d = (float) man * 5.9604645e-8f;
            if (sign) d = -d;
        } else {
            const uint32_t bits = sign | (uint32_t) ((exp - 15 + 127) << 23) | (man << 13);
            std::memcpy(&d, &bits, 4);
        }
        for (int i = 0; i < 32 && b * 32 + i < n; ++i)
            out[b * 32 + i] = d * (float) (int8_t) src[(std::size_t) b * 34 + 2 + (std::size_t) i];
    }
}

void test_decoders() {
    const int n = 96;
    std::vector<uint8_t> rows(4 * n);
    for (int r = 0; r < 3; ++r)
        for (int i = 0; i < n; ++i) rows[(std::size_t) r * n + i] = (uint8_t) (r * n + i);
    for (int i = 0; i < n; ++i) rows[(std::size_t) 3 * n + i] = next_byte();

    const bool avx2 = engram_provider_avx2();
    std::printf("engram_provider_test: avx2=%d\n", (int) avx2);

    // F8_E4M3, no scale: our scalar and AVX2 decoders against fp8.hpp's dequant_f8_e4m3_row.
    for (int r = 0; r < 4; ++r) {
        const uint8_t* src = rows.data() + (std::size_t) r * n;
        std::vector<float> ref(n), got(n), avx(n);
        dequant_f8_e4m3_row(src, n, ref.data()); // fp8.hpp reference
        engram_dequant_f8_e4m3_row(src, n, got.data());
        CHECK(same_bits(ref.data(), got.data(), n));
        if (avx2) {
            engram_dequant_f8_e4m3_plain_row_avx2(src, n, avx.data());
            CHECK(same_bits(got.data(), avx.data(), n));
        }
    }

    // F8_E4M3 scaled: scalar and AVX2 against table * scale in fp32, several scales and sub-widths.
    const float scales[] = {1.0f, -1.0f, 0.5f, 2.0f, 0.125f, -3.25f, 0.0f, 0.0009765625f, 4096.0f};
    for (float s : scales) {
        const uint16_t sb = (uint16_t) (bits_of(s) >> 16);
        for (int width : {n, 40, 31, 7}) {
            for (int r = 0; r < 4; ++r) {
                const uint8_t* src = rows.data() + (std::size_t) r * n;
                std::vector<float> ref(width), got(width), avx(width);
                for (int i = 0; i < width; ++i)
                    ref[i] = reference_f8_table()[src[i]] * bf16_to_f32(sb);
                engram_dequant_f8_e4m3_scaled_row(src, width, s, got.data());
                CHECK(same_bits(ref.data(), got.data(), (std::size_t) width));
                if (avx2) {
                    engram_dequant_f8_e4m3_row_avx2(src, width, s, avx.data());
                    CHECK(same_bits(got.data(), avx.data(), (std::size_t) width));
                }
            }
        }
    }

    // bf16 conversion bits.
    CHECK(bits_of(engram_bf16_to_f32(0x3F80)) == bits_of(1.0f));
    CHECK(bits_of(engram_bf16_to_f32(0xBF80)) == bits_of(-1.0f));
    CHECK(bits_of(engram_bf16_to_f32(0x3F00)) == bits_of(0.5f));
    CHECK(bits_of(engram_bf16_to_f32(0x0000)) == bits_of(0.0f));
    CHECK(bits_of(engram_bf16_to_f32(0x8000)) == bits_of(-0.0f));
    CHECK(bits_of(engram_bf16_to_f32(0x7F7F)) == bits_of(bf16_to_f32(0x7F7F)));

    // Q8_0: 12 delta patterns x 8 random int8 tails, widths 96, 40, 32 and 7.
    const uint16_t deltas[] = {0x0000, 0x8000, 0x0001, 0x8001, 0x03FF, 0x0400, 0x3C00, 0xBC00,
                               0x7BFF, 0xFBFF, 0x3555, 0x2E00};
    for (uint16_t h : deltas) {
        for (int width : {96, 40, 32, 7}) {
            const int blocks = (width + 31) / 32;
            std::vector<uint8_t> src((std::size_t) blocks * 34);
            for (int b = 0; b < blocks; ++b) {
                std::memcpy(src.data() + (std::size_t) b * 34, &h, 2);
                for (int j = 0; j < 32; ++j) src[(std::size_t) b * 34 + 2 + j] = next_byte();
            }
            // Width 7 reads fewer than 32 values from the single block; keep the block layout.
            std::vector<float> ref(width), got(width), avx(width);
            reference_q8_0_row(src.data(), width, ref.data());
            engram_dequant_q8_0_row(src.data(), width, got.data());
            CHECK(same_bits(ref.data(), got.data(), (std::size_t) width));
            if (avx2) {
                engram_dequant_q8_0_row_avx2(src.data(), width, avx.data());
                CHECK(same_bits(got.data(), avx.data(), (std::size_t) width));
            }
        }
    }
}

bool write_file(const std::string& path, const std::vector<uint8_t>& data) {
    FILE* f = std::fopen(path.c_str(), "wb");
    if (f == nullptr) return false;
    const bool ok = data.empty() || std::fwrite(data.data(), 1, data.size(), f) == data.size();
    std::fclose(f);
    return ok;
}

struct TableData {
    std::vector<uint8_t> rows;
    std::vector<uint8_t> scales;
    uint64_t n_rows = 0;
    uint32_t row_bytes = 0;
    EngramRowFormat format = EngramRowFormat::F8_E4M3;
    bool has_scales = false;
};

TableData make_table(uint64_t n_rows, EngramRowFormat format, int head_dim, bool with_scales) {
    TableData t;
    t.n_rows = n_rows;
    t.format = format;
    t.row_bytes = format == EngramRowFormat::F8_E4M3 ? (uint32_t) head_dim : (uint32_t) ((head_dim + 31) / 32) * 34;
    t.rows.resize((std::size_t) (n_rows * t.row_bytes));
    for (std::size_t i = 0; i < t.rows.size(); ++i) t.rows[i] = next_byte();
    if (format == EngramRowFormat::Q8_0) {
        // Keep deltas finite (avoid fp16 inf/NaN) so the reference is well defined.
        for (uint64_t r = 0; r < n_rows; ++r) {
            for (uint32_t b = 0; b < t.row_bytes; b += 34) {
                uint16_t h = (uint16_t) ((next_u64() & 0x83FF) | (10u + (next_u64() % 20)) << 10);
                if ((next_u64() & 7) == 0) h = (uint16_t) (h & 0x7FFF);
                std::memcpy(&t.rows[(std::size_t) r * t.row_bytes + b], &h, 2);
            }
        }
    }
    t.has_scales = with_scales;
    if (with_scales) {
        t.scales.resize((std::size_t) (n_rows * 2));
        for (uint64_t r = 0; r < n_rows; ++r) {
            const uint16_t s = random_bf16_scale();
            std::memcpy(&t.scales[(std::size_t) r * 2], &s, 2);
        }
    }
    return t;
}

void reference_rows(const TableData& t, int head_dim, const int64_t* ids, int n, float* out) {
    for (int i = 0; i < n; ++i) {
        const int64_t id = ids[i];
        float* dst = out + (std::size_t) i * head_dim;
        if (id < 0 || (uint64_t) id >= t.n_rows) {
            std::memset(dst, 0, sizeof(float) * (std::size_t) head_dim);
            continue;
        }
        const uint8_t* src = t.rows.data() + (std::size_t) ((uint64_t) id * t.row_bytes);
        const uint16_t* scale = nullptr;
        uint16_t sb = 0;
        if (t.has_scales) {
            std::memcpy(&sb, t.scales.data() + (std::size_t) ((uint64_t) id * 2), 2);
            scale = &sb;
        }
        if (t.format == EngramRowFormat::F8_E4M3) {
            const auto& table = reference_f8_table();
            const float s = scale != nullptr ? bf16_to_f32(sb) : 0.0f;
            for (int e = 0; e < head_dim; ++e) dst[e] = scale != nullptr ? table[src[e]] * s : table[src[e]];
        } else {
            reference_q8_0_row(src, head_dim, dst);
        }
    }
}

std::string g_dir;

EngramTableFile describe(const std::string& name, const std::string& path, const TableData& t, uint64_t row_base) {
    EngramTableFile f;
    f.path = path;
    f.offset = 0;
    f.row_base = row_base;
    f.n_rows = t.n_rows;
    f.row_bytes = t.row_bytes;
    f.format = t.format;
    if (t.has_scales) {
        f.scales_path = path + ".scales.bf16";
        f.scales_offset = 0;
    }
    (void) name;
    return f;
}

void test_single_table(const std::string& dir, EngramProviderMode mode, const std::string& label,
                       EngramRowFormat format, int head_dim, bool with_scales) {
    const uint64_t n_rows = 4096;
    TableData t = make_table(n_rows, format, head_dim, with_scales);
    const std::string path = dir + "/single_" + label + ".bin";
    CHECK(write_file(path, t.rows));
    if (with_scales) CHECK(write_file(path + ".scales.bf16", t.scales));
    const EngramTableFile file = describe(label, path, t, 0);

    EngramProviderOptions opt;
    opt.mode = mode;
    opt.threads = 4;
    opt.cache_rows = 1024;
    EngramRowProvider p;
    std::string err;
    CHECK(p.open({file}, head_dim, opt, err));
    if (!p.is_open()) {
        std::printf("open failed (%s): %s\n", label.c_str(), err.c_str());
        return;
    }
    CHECK(p.mode() == mode);

    // 1) One batch with valid, duplicate, out-of-range and negative ids; compare bitwise to the reference.
    std::vector<int64_t> idsA = {0, 1, 4095, 17, 17, 4096, 5000, -1, 2048, 3, 0, 4094, 100, -77, 7, 8};
    std::vector<int64_t> idsB = {4095, 4096, 0, -1, 12, 13, 14, 15};
    const int nA = (int) idsA.size(), nB = (int) idsB.size();
    std::vector<float> refA((std::size_t) nA * head_dim), refB((std::size_t) nB * head_dim);
    reference_rows(t, head_dim, idsA.data(), nA, refA.data());
    reference_rows(t, head_dim, idsB.data(), nB, refB.data());
    std::vector<float> outA(refA.size(), -1.0f), outB(refB.size(), -1.0f);

    // 2) Two tickets issued before either is collected; collect B then A (out of order).
    const auto tA = p.issue(idsA.data(), nA, head_dim, outA.data());
    const auto tB = p.issue(idsB.data(), nB, head_dim, outB.data());
    CHECK(tA.serial != 0 && tB.serial != 0);
    CHECK(p.collect(tB, err));
    CHECK(p.collect(tA, err));
    CHECK(same_bits(refA.data(), outA.data(), refA.size()));
    CHECK(same_bits(refB.data(), outB.data(), refB.size()));
    // A collected ticket cannot be collected again; an unknown serial fails.
    CHECK(!p.collect(tA, err));
    CHECK(!p.collect(EngramRowProvider::Ticket{999999}, err));

    // 3) gather() helper.
    std::vector<float> outG(refA.size(), 0.0f);
    CHECK(p.gather(idsA.data(), nA, head_dim, outG.data(), err));
    CHECK(same_bits(refA.data(), outG.data(), refA.size()));

    // 4) Zero rows is a valid, immediately collectable ticket.
    const auto tZ = p.issue(idsA.data(), 0, head_dim, outA.data());
    CHECK(tZ.serial != 0);
    CHECK(p.collect(tZ, err));

    // 5) gather_raw returns the stored bytes in request order, zeros outside the table.
    std::vector<uint8_t> raw((std::size_t) nA * t.row_bytes, 0xAB);
    CHECK(p.gather_raw(idsA.data(), idsA.size(), t.row_bytes,
                       format == EngramRowFormat::F8_E4M3 ? 43u : 8u, raw.data(), err));
    for (int i = 0; i < nA; ++i) {
        const int64_t id = idsA[i];
        const uint8_t* want = nullptr;
        std::vector<uint8_t> zero(t.row_bytes, 0);
        if (id >= 0 && (uint64_t) id < n_rows) want = t.rows.data() + (std::size_t) id * t.row_bytes;
        else want = zero.data();
        CHECK(std::memcmp(raw.data() + (std::size_t) i * t.row_bytes, want, t.row_bytes) == 0);
    }
    // Wrong type or width is rejected.
    CHECK(!p.gather_raw(idsA.data(), idsA.size(), t.row_bytes, format == EngramRowFormat::F8_E4M3 ? 8u : 43u,
                        raw.data(), err));
    CHECK(!p.gather_raw(idsA.data(), idsA.size(), t.row_bytes + 1, format == EngramRowFormat::F8_E4M3 ? 43u : 8u,
                        raw.data(), err));

    // 6) Stats: tickets 4 (A, B, gather, zero), rows nA + nB + nA, raw bytes rows * row_bytes.
    const EngramRowProvider::Stats& st = p.stats();
    CHECK(st.tickets == 4);
    CHECK(st.rows == (uint64_t) (nA + nB + nA));
    CHECK(st.raw_bytes == st.rows * t.row_bytes);

    // Direct mode: a second gather of the same ids is served from the hot row cache (except zero rows).
    if (mode == EngramProviderMode::Direct || mode == EngramProviderMode::Nvme) {
        p.reset_stats();
        std::vector<float> again(refA.size(), 0.0f);
        CHECK(p.gather(idsA.data(), nA, head_dim, again.data(), err));
        CHECK(same_bits(refA.data(), again.data(), refA.size()));
        const auto* rs = p.direct_stats();
        CHECK(rs != nullptr);
        if (rs != nullptr) {
            std::printf("  direct %s: requests=%llu cache_hits=%llu reads=%llu\n", label.c_str(),
                        (unsigned long long) rs->requests, (unsigned long long) rs->cache_hits,
                        (unsigned long long) rs->reads);
            CHECK(rs->cache_hits > 0);
        }
    }

    p.close();
    CHECK(!p.is_open());
    // After close: issue gives serial 0 and gather fails.
    CHECK(p.issue(idsA.data(), nA, head_dim, outA.data()).serial == 0);
    CHECK(!p.gather(idsA.data(), nA, head_dim, outA.data(), err));
    std::remove(path.c_str());
    if (with_scales) std::remove((path + ".scales.bf16").c_str());
}

void test_split_tables(const std::string& dir) {
    const int head_dim = 96;
    TableData a = make_table(256, EngramRowFormat::F8_E4M3, head_dim, true);
    TableData b = make_table(200, EngramRowFormat::Q8_0, head_dim, false);
    const std::string pa = dir + "/split_a.bin", pb = dir + "/split_b.bin";
    CHECK(write_file(pa, a.rows));
    CHECK(write_file(pa + ".scales.bf16", a.scales));
    CHECK(write_file(pb, b.rows));
    EngramTableFile fa = describe("a", pa, a, 0), fb = describe("b", pb, b, 1000);

    EngramProviderOptions opt;
    opt.mode = EngramProviderMode::Ram;
    opt.threads = 6;
    EngramRowProvider p;
    std::string err;
    CHECK(p.open({fb, fa}, head_dim, opt, err)); // deliberately unsorted input
    if (!p.is_open()) {
        std::printf("split open failed: %s\n", err.c_str());
        return;
    }
    // 255 last of A, 256 first gap -> zero, 999 gap -> zero, 1000 first of B, 1199 last of B, 1200 oob -> zero.
    std::vector<int64_t> ids = {0, 255, 256, 999, 1000, 1199, 1200, -3, 50, 1100, 1100, 7};
    const int n = (int) ids.size();
    std::vector<float> ref((std::size_t) n * head_dim, -2.0f), out((std::size_t) n * head_dim, -1.0f);
    for (int i = 0; i < n; ++i) {
        const int64_t id = ids[i];
        float* dst = ref.data() + (std::size_t) i * head_dim;
        if (id >= 0 && id < 256) reference_rows(a, head_dim, &id, 1, dst);
        else if (id >= 1000 && id < 1200) {
            const int64_t local = id - 1000;
            reference_rows(b, head_dim, &local, 1, dst);
        } else std::memset(dst, 0, sizeof(float) * (std::size_t) head_dim);
    }
    CHECK(p.gather(ids.data(), n, head_dim, out.data(), err));
    CHECK(same_bits(ref.data(), out.data(), ref.size()));

    // Overlapping ranges are rejected.
    EngramTableFile overlap = fa;
    overlap.row_base = 100;
    EngramRowProvider bad;
    CHECK(!bad.open({fa, overlap}, head_dim, opt, err));
    // Direct mode requires one contiguous table file.
    EngramProviderOptions dopt;
    dopt.mode = EngramProviderMode::Direct;
    EngramRowProvider bad2;
    CHECK(!bad2.open({fa, fb}, head_dim, dopt, err));
    // Off mode is rejected.
    EngramProviderOptions oopt;
    oopt.mode = EngramProviderMode::Off;
    EngramRowProvider bad3;
    CHECK(!bad3.open({fa}, head_dim, oopt, err));
    // Row width too small for head_dim is rejected.
    EngramTableFile narrow = fa;
    narrow.row_bytes = 90;
    EngramRowProvider bad4;
    CHECK(!bad4.open({narrow}, head_dim, opt, err));
    // Missing file is rejected with a message.
    EngramTableFile missing = fa;
    missing.path = dir + "/does-not-exist.bin";
    EngramRowProvider bad5;
    CHECK(!bad5.open({missing}, head_dim, opt, err));
    CHECK(!err.empty());

    p.close();
    std::remove(pa.c_str());
    std::remove((pa + ".scales.bf16").c_str());
    std::remove(pb.c_str());
}

// Host BF16 scales (the buffer forward.cu loads for --hy41-scales) match the sidecar-scale path bitwise, and a
// batch larger than 64 rows exercises Direct's sorted read + scatter back to request order.
void test_host_scales(const std::string& dir) {
    const uint64_t n_rows = 4096;
    const int head_dim = 96;
    TableData t = make_table(n_rows, EngramRowFormat::F8_E4M3, head_dim, true);
    const std::string path = dir + "/host_scales.bin";
    CHECK(write_file(path, t.rows));
    std::vector<uint16_t> host_scales(n_rows);
    for (uint64_t r = 0; r < n_rows; ++r) std::memcpy(&host_scales[(std::size_t) r], t.scales.data() + r * 2, 2);

    std::vector<int64_t> ids = {0, 4095, 17, 17, 4096, 5000, -1, 2048, 3, 0, 4094};
    for (int i = 0; i < 300; ++i) ids.push_back((int64_t) (next_u64() % n_rows));
    ids.push_back(1234); // last request: compared to forward.cu's dequant_job formula below
    const int n = (int) ids.size();
    const int fwd_slot = n - 1;
    std::vector<float> ref((std::size_t) n * head_dim);
    reference_rows(t, head_dim, ids.data(), n, ref.data());

    // forward.cu's dequant_job for one row: dequant_f8_e4m3_row (fp8.hpp LUT), then dst[c] *= bf16 scale in fp32.
    std::vector<float> fwd_row(head_dim);
    dequant_f8_e4m3_row(t.rows.data() + (std::size_t) (1234 * t.row_bytes), head_dim, fwd_row.data());
    const float fwd_scale = bf16_to_f32(host_scales[1234]);
    for (int e = 0; e < head_dim; ++e) fwd_row[(std::size_t) e] *= fwd_scale;

    for (EngramProviderMode mode : {EngramProviderMode::Ram, EngramProviderMode::Direct}) {
        EngramTableFile f;
        f.path = path;
        f.offset = 0;
        f.row_base = 0;
        f.n_rows = n_rows;
        f.row_bytes = (uint32_t) head_dim;
        f.format = EngramRowFormat::F8_E4M3; // no scales_path: scales come only from scales_host

        EngramProviderOptions opt;
        opt.mode = mode;
        opt.threads = 4;
        opt.cache_rows = 1024;
        opt.scales_host = host_scales.data();
        opt.scales_rows = n_rows;

        EngramRowProvider p;
        std::string err;
        CHECK(p.open({f}, head_dim, opt, err));
        if (!p.is_open()) {
            std::printf("host scales open failed: %s\n", err.c_str());
            continue;
        }
        std::vector<float> out(ref.size(), -1.0f);
        const auto tk = p.issue(ids.data(), n, head_dim, out.data());
        CHECK(tk.serial != 0);
        CHECK(p.collect(tk, err));
        CHECK(same_bits(ref.data(), out.data(), ref.size()));
        CHECK(same_bits(fwd_row.data(), out.data() + (std::size_t) fwd_slot * head_dim, (std::size_t) head_dim));
        CHECK(p.stats().rows == (uint64_t) n);
        p.close();

        // Too few host scales is rejected rather than reading past the caller's buffer.
        opt.scales_rows = n_rows - 1;
        EngramRowProvider bad;
        CHECK(!bad.open({f}, head_dim, opt, err));
        CHECK(!err.empty());
        opt.scales_rows = 0;
        CHECK(!bad.open({f}, head_dim, opt, err));
    }
    std::remove(path.c_str());
}

void test_tree_and_pages(const std::string& dir) {
    constexpr int width = 96;
    const auto data = make_table(8193, EngramRowFormat::F8_E4M3, width, true);
    std::vector<uint8_t> file(224, 0x6a); // physical Maya GGUF alignment
    file.insert(file.end(), data.rows.begin(), data.rows.end());
    const std::string path = dir + "/unaligned.gguf";
    CHECK(write_file(path, file));
    CHECK(write_file(path + ".scales.bf16", data.scales));
    auto desc = describe("tree", path, data, 0);
    desc.offset = 224;
    EngramRowProvider providers[3];
    const EngramProviderMode modes[] = {EngramProviderMode::Ram, EngramProviderMode::AsyncRam,
                                        EngramProviderMode::Nvme};
    std::string err;
    for (int m = 0; m < 3; ++m) {
        EngramProviderOptions opts;
        opts.mode = modes[m];
        opts.cache_rows = 256;
        opts.threads = 4;
        CHECK(providers[m].open({desc}, width, opts, err));
        if (!providers[m].is_open()) return;
    }
    auto check_rows = [&](const std::vector<int64_t>& ids) {
        std::vector<float> expected(ids.size()*width), got(expected.size());
        reference_rows(data, width, ids.data(), int(ids.size()), expected.data());
        for (auto& p : providers) {
            std::fill(got.begin(), got.end(), -1.f);
            CHECK(p.gather(ids.data(), int(ids.size()), width, got.data(), err));
            CHECK(same_bits(expected.data(), got.data(), got.size()));
        }
    };
    // Row 40 straddles the first page, and the last row ends exactly at EOF.
    check_rows({0, 1, 40, 40, 41, 8192, 8193, -1});
    auto* stats = providers[2].direct_stats();
    CHECK(stats && stats->reads == 2 && stats->bytes == 3 * 4096 && stats->dedup_rows == 5);
    providers[2].reset_stats();
    check_rows({40, 40, 8192, 41, 0});
    CHECK(stats && stats->reads == 0 && stats->cache_hits == 5);
    // Overlap two complete prefill requests. The first one's split row is
    // repeated across worker slices. Consume the tickets out of FIFO order.
    for (auto& p : providers) {
        p.reset_stats();
        std::vector<int64_t> a(512*16, 40), b(2048*16);
        for (int i = 0; i < int(b.size()); ++i) b[i] = (73*i % 521)-1;
        std::vector<float> x(a.size()*width), y(b.size()*width), oracle(y.size());
        const auto ta = p.issue(a.data(), int(a.size()), width, x.data());
        const auto tb = p.issue(b.data(), int(b.size()), width, y.data());
        CHECK(ta.serial && tb.serial && ta.serial != tb.serial);
        CHECK(p.collect(tb, err));
        CHECK(p.collect(ta, err));
        reference_rows(data, width, a.data(), int(a.size()), oracle.data());
        CHECK(same_bits(x.data(), oracle.data(), x.size()));
        reference_rows(data, width, b.data(), int(b.size()), oracle.data());
        CHECK(same_bits(y.data(), oracle.data(), y.size()));
        if (const auto* s = p.direct_stats()) {
            CHECK(s->requests == a.size()+b.size());
            CHECK(s->dedup_rows >= a.size()-1 + b.size()-521);
        }
    }
    std::vector<int64_t> random_ids(17011);
    for (auto& id : random_ids) id = int64_t(next_u64() % 8200) - 3;
    check_rows(random_ids);
    std::reverse(random_ids.begin(), random_ids.end());
    check_rows(random_ids);

    int32_t map[] = {0, 1, 3, -1, 4, 2, 6, 6, 9, 10, 7, 12};
    EngramHashParams h{3, 2, 4, 0, {812345678901234567ull, 52345678901234567ull, 64678901234567ull},
                       {2017, 2039, 2029, 2039}, {0, 2017, 4056, 6085}, map, 12};
    const int32_t tok[] = {2, 3, 1, 8, 6, 11, 10, 9};
    const int32_t history[] = {4, 1, 8, 5, 6, 10, 7, 0};
    const int32_t parents[][8] = {{-1,0,0,1,1,2,3,6}, {6,0,1,0,3,6,-1,4},
                                  {-1,0,1,2,3,4,5,6}, {-1,-1,-1,-1,-1,-1,-1,-1}};
    std::vector<int64_t> tree, expected;
    std::vector<float> valid, mask;
    // Turn 2 truncates a longer history. Every branch has a separate linear oracle.
    for (auto& parent : parents) for (int len : {8, 3, 1, 0}) {
        CHECK(engram_tree_row_ids(h, tok, parent, 8, history, len, tree, valid, err));
        for (int i = 0; i < 8; ++i) {
            std::vector<int32_t> path(history, history + len);
            for (int a = parent[i]; a >= 0; a = parent[a]) path.insert(path.begin()+len, tok[a]);
            int32_t pos = int32_t(path.size());
            path.insert(path.begin(), 2, 0);
            CHECK(engram_row_ids(h, tok+i, &pos, path.data()+pos, nullptr, 1, expected, mask, err));
            CHECK(std::equal(expected.begin(), expected.end(), tree.begin() + 4*i));
            CHECK(std::equal(mask.begin(), mask.end(), valid.begin() + 4*i));
        }
        check_rows(tree);
    }
    int32_t invalid[] = {1, 2, 0};
    CHECK(!engram_tree_row_ids(h, tok, invalid, 3, nullptr, 0, tree, valid, err));
    CHECK(!engram_tree_row_ids(h, tok, invalid, 1, nullptr, 0, tree, valid, err));
    CHECK(!engram_tree_row_ids(h, tok, invalid, 9, nullptr, 0, tree, valid, err));
    CHECK(!engram_tree_row_ids(h, tok, invalid, 2, nullptr, 2, tree, valid, err));
    for (auto& p : providers) p.close();
    // A short read after opening must never admit a partly supplied row.
    EngramProviderOptions opts;
    opts.mode = EngramProviderMode::Nvme;
    opts.threads = 2;
    err.clear();
    CHECK(providers[2].open({desc}, width, opts, err));
    CHECK(::truncate(path.c_str(), file.size() - 1) == 0);
    int64_t last = 8192;
    float out[width];
    CHECK(!providers[2].gather(&last, 1, width, out, err));
    CHECK(!providers[2].gather(&last, 1, width, out, err));
    providers[2].close();
    std::remove(path.c_str());
    std::remove(desc.scales_path.c_str());
}

// More than 4096 disjoint pages exercises batched native AIO, including
// the final partial submission. Each row straddles a page boundary.
void test_large_scatter(const std::string& dir) {
    constexpr size_t count = 4099, width = 96;
    const std::string path = dir + "/large-scatter";
    std::vector<int64_t> ids;
    std::vector<uint8_t> expected(count * width), out(expected.size());
    for (auto& byte : expected) byte = next_byte();
    FILE* f = std::fopen(path.c_str(), "wb");
    CHECK(f);
    if (!f) return;
    bool ok = true;
    for (size_t i = 0; i < count; ++i) {
        const int64_t row = 40 + i * 128;
        ids.push_back(row);
        if (std::fseek(f, 224 + row * width, SEEK_SET) ||
            std::fwrite(expected.data()+i*width, 1, width, f) != width) ok = false;
    }
    CHECK(std::fclose(f) == 0 && ok);
    EngramTableFile desc;
    desc.path = path;
    desc.row_bytes = width;
    desc.n_rows = uint64_t(ids.back()) + 1;
    desc.offset = 224;
    auto duplicates = ids;
    ids.insert(ids.end(), duplicates.rbegin(), duplicates.rend());
    for (unsigned cap : {0u, 4u}) {
        EngramProviderOptions opts;
        opts.mode = EngramProviderMode::Nvme;
        opts.threads = 4;
        opts.cache_rows = 1024;
        opts.max_inflight = cap;
        EngramRowProvider p;
        std::string err;
        CHECK(p.open({desc}, width, opts, err));
        if (!p.is_open()) break;
        out.resize(ids.size()*width);
        std::fill(out.begin(), out.end(), 0);
        CHECK(p.gather_raw(ids.data(), ids.size(), width, 43, out.data(), err));
        CHECK(p.direct_stats()->reads == count);
        CHECK(p.direct_stats()->bytes == 2 * count * 4096);
        CHECK(std::equal(expected.begin(), expected.end(), out.begin()));
        bool reverse_ok = true;
        for (size_t i = 0; i < count; ++i)
            reverse_ok &= std::memcmp(expected.data()+i*width, out.data()+(ids.size()-1-i)*width, width) == 0;
        CHECK(reverse_ok);

        // Fresh cache for a verify-sized batch. Exercise the four-slot
        // worker window, including a partial refill and non-page-aligned
        // rows, and compare with the explicit pread cap.
        p.close();
        CHECK(p.open({desc}, width, opts, err));
        if (!p.is_open()) break;
        constexpr size_t window = 127;
        std::fill(out.begin(), out.end(), 0);
        CHECK(p.gather_raw(ids.data(), window, width, 43, out.data(), err));
        CHECK(p.direct_stats()->reads == window);
        CHECK(p.direct_stats()->bytes == 2 * window * 4096);
        CHECK(std::equal(expected.begin(), expected.begin() + window * width, out.begin()));

        // The planner may still be admitting rows when collect returns.
        // Overwrite the caller's IDs and decoded rows before asking for
        // those exact raw bytes, which must now come from the hot cache.
        auto fresh = ids;
        std::vector<float> decoded(window * width);
        CHECK(p.gather(fresh.data()+window, window, width, decoded.data(), err));
        std::fill(fresh.begin(), fresh.end(), -1);
        std::fill(decoded.begin(), decoded.end(), 0.f);
        std::fill(out.begin(), out.end(), 0);
        const auto hits = p.direct_stats()->cache_hits;
        CHECK(p.gather_raw(ids.data()+window, window, width, 43, out.data(), err));
        CHECK(p.direct_stats()->cache_hits > hits);
        CHECK(std::equal(expected.begin()+window*width, expected.begin()+2*window*width, out.begin()));
    }
    std::remove(path.c_str());
}

void test_half() {
    // Exact binary16 encodings of signed zero, min E4M3 subnormal, +/-1,
    // max finite, and half-scale cases. The odd tail checks scalar conversion.
    const uint8_t in[] = {0,128,1,56,184,126,254,48,64};
    uint16_t out[9]{};
    if (!engram_f8_to_half(in, 9, 0x3f00, out)) return;
    const uint16_t ref[] = {0,0x8000,0x1400,0x3800,0xb800,0x5b00,0xdb00,0x3400,0x3c00};
    for (int i = 0; i < 9; ++i) CHECK(out[i] == ref[i]);
}

void test_resolve_mode() {
    auto set = [](const char* v) {
        if (v == nullptr) unsetenv("STRATA_HY4_FLASH_ENGRAM_PROVIDER");
        else setenv("STRATA_HY4_FLASH_ENGRAM_PROVIDER", v, 1);
    };
    set(nullptr);
    CHECK(engram_provider_resolve_mode(1024) == EngramProviderMode::Off);
    set("");
    CHECK(engram_provider_resolve_mode(1024) == EngramProviderMode::Off);
    set("off");
    CHECK(engram_provider_resolve_mode(1024) == EngramProviderMode::Off);
    set("0");
    CHECK(engram_provider_resolve_mode(1024) == EngramProviderMode::Off);
    set("bogus");
    CHECK(engram_provider_resolve_mode(1024) == EngramProviderMode::Off);
    set("ram");
    CHECK(engram_provider_resolve_mode(std::numeric_limits<uint64_t>::max()) == EngramProviderMode::Ram);
    set("direct");
    CHECK(engram_provider_resolve_mode(1024) == EngramProviderMode::Direct);
    set("async-ram");
    CHECK(engram_provider_resolve_mode(0) == EngramProviderMode::AsyncRam);
    set("nvme");
    CHECK(engram_provider_resolve_mode(0) == EngramProviderMode::Nvme);
#if defined(__linux__)
    constexpr auto low = EngramProviderMode::Nvme;
#else
    constexpr auto low = EngramProviderMode::Direct;
#endif
    for (const char* v : {"auto", "1", "on"}) {
        set(v);
        // --hy41-direct is the direct GGUF weight loader, not a low-RAM signal: ample host RAM picks Ram.
        const auto selected = engram_provider_resolve_mode(1024);
        CHECK(selected == EngramProviderMode::Ram || selected == low);
        CHECK(engram_provider_resolve_mode(std::numeric_limits<uint64_t>::max()) == low);
    }
    set(nullptr);
}

} // namespace

int main() {
    test_decoders();
    test_half();

    const char* tmp = std::getenv("TMPDIR");
    g_dir = std::string(tmp != nullptr && *tmp != '\0' ? tmp : "/tmp") + "/hy4_engram_provider_test_" +
            std::to_string((long) ::getpid());
    if (::mkdir(g_dir.c_str(), 0700) != 0) {
        std::printf("cannot create %s\n", g_dir.c_str());
        return 2;
    }

    test_single_table(g_dir, EngramProviderMode::Ram, "f8_scales_ram", EngramRowFormat::F8_E4M3, 96, true);
    test_single_table(g_dir, EngramProviderMode::Direct, "f8_scales_direct", EngramRowFormat::F8_E4M3, 96, true);
    test_single_table(g_dir, EngramProviderMode::Ram, "f8_plain_ram", EngramRowFormat::F8_E4M3, 96, false);
    test_single_table(g_dir, EngramProviderMode::Direct, "f8_plain_direct", EngramRowFormat::F8_E4M3, 96, false);
    test_single_table(g_dir, EngramProviderMode::Ram, "q8_ram", EngramRowFormat::Q8_0, 96, false);
    test_single_table(g_dir, EngramProviderMode::Direct, "q8_direct", EngramRowFormat::Q8_0, 96, false);
    test_single_table(g_dir, EngramProviderMode::AsyncRam, "async_ram", EngramRowFormat::F8_E4M3, 96, true);
#if defined(__linux__)
    test_tree_and_pages(g_dir);
    test_large_scatter(g_dir);
    test_single_table(g_dir, EngramProviderMode::Nvme, "nvme_f8", EngramRowFormat::F8_E4M3, 96, true);
    test_single_table(g_dir, EngramProviderMode::Nvme, "nvme_q8", EngramRowFormat::Q8_0, 96, false);
#endif
    test_split_tables(g_dir);
    test_host_scales(g_dir);
    test_resolve_mode();
    ::rmdir(g_dir.c_str());

    std::printf("engram_provider_test: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
