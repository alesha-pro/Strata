// include/strata/hy4flash_gguf/engram_provider.hpp - the Engram table row source for Hy4.1-flash.
//
// The n-gram row ids of all four Engram tables depend only on the input token ids (engram_row_ids), not on any
// hidden state. A step can therefore issue every table's row fetches the moment the token ids are known (before
// layer 0), and collect each table only at the block that injects it.
//
// Four modes, one asynchronous contract, and no persistent device memory:
//
//   Ram    - mmap the tables (512 GB rig mode) and decode rows on a thread pool; rows land in caller-owned host
//            memory, ready for an async copy into a small transient ring.
//   AsyncRam - RAM with row and scale prefetch, also used by the CUDA pipeline.
//   Nvme - Linux aligned pread pool with a 2 GiB LFU row cache, including tags.
//   Direct - O_DIRECT reads through ngram::PleReader (NVMe2 mode) with its bounded hot-row cache, then the same
//            pool decodes the rows.
//
// The provider never touches the GPU. The caller owns the destination buffer (page-locked if it feeds
// cudaMemcpyAsync into a ring that the layer consumes) and the small device ring, so keeping the provider open
// costs 0 bytes of VRAM.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#if defined(__has_include)
#if __has_include("strata/hy4flash_gguf/hooks.hpp")
#include "strata/hy4flash_gguf/hooks.hpp"
#define STRATA_HY4_FLASH_ENGRAM_HAS_HOOKS 1
#endif
#endif

namespace strata::ngram {
struct ReaderStats;
}

namespace strata::hy4_flash {

enum class EngramProviderMode {
    Off,
    Ram,
    Direct,
    AsyncRam,
    Nvme,
};

/// Reads STRATA_HY4_FLASH_ENGRAM_PROVIDER: "ram", "async-ram", "nvme" or "direct". The default is Off,
/// so a build or run without the variable takes the original path.
EngramProviderMode engram_provider_mode();
/// Resolve the provider mode for forward.cu. Explicit "ram"/"direct" behave like engram_provider_mode();
/// "auto", "1" or "on" use NVMe below 96 GiB total RAM or when the table plus 16 GiB will not fit.
/// Otherwise they pick Ram. The direct GGUF weight loader (--hy41-direct) does not force the O_DIRECT provider. Unset/off/0
/// stay Off so the default path is unchanged.
EngramProviderMode engram_provider_resolve_mode(uint64_t required_bytes);
const char* engram_provider_mode_name(EngramProviderMode mode);

enum class EngramRowFormat {
    F8_E4M3, ///< one byte per element, OCP E4M3FN (GGUF tensor type 43)
    Q8_0,    ///< 34 bytes per 32 elements: fp16 delta + 32 int8 (GGUF tensor type 8)
};

/// A contiguous range of GLOBAL Engram row ids stored in one file. Row ids from engram_row_ids already include
/// the per-head offsets, so one GGUF tensor that holds all four tables is one descriptor (row_base 0). A table
/// split across files is one descriptor per range. Ranges must not overlap.
struct EngramTableFile {
    std::string path;
    uint64_t offset = 0;      ///< byte offset of global row `row_base` in `path`
    uint64_t row_base = 0;    ///< first global row id of this range
    uint64_t n_rows = 0;      ///< number of rows in this range
    uint32_t row_bytes = 0;   ///< bytes per stored row (96 for F8_E4M3, 102 for Q8_0 with head_dim 96)
    EngramRowFormat format = EngramRowFormat::F8_E4M3;
    /// Optional per-row BF16 scale sidecar (Hy4.1-Flash-engram-scales.bf16). When `scales_path` is non-empty the
    /// decoded value of element e of global row r is f8e4m3(row[e]) * bf16(scale[r]); this matches the HPC
    /// reference (hy4_rows_kernel: v = f8(byte); v *= scale[row] before the lookup RMSNorm). Empty means no scale.
    std::string scales_path;
    uint64_t scales_offset = 0; ///< byte offset of the BF16 scale for global row `row_base` in `scales_path`
};

struct EngramProviderOptions {
    EngramProviderMode mode = EngramProviderMode::Ram;
    int threads = 0;              ///< decode threads; 0 = hardware concurrency capped at 32
    uint64_t cache_rows = 0;      ///< Direct: PleReader hot-row cache capacity in rows; 0 = 1M in Direct or up to 2 GiB in Nvme
    uint32_t max_inflight = 0;    ///< Direct: outstanding SSD reads; 0 = 256 (PleReader default)
    double keepalive_ms = 0;      ///< Direct: SSD keep-alive period (0 = off; PleReader::set_keepalive)
    bool lock = false;            ///< Ram: mlock the mapped tables at open (512 GB rig mode)
    bool prefetch = false;        ///< Ram: ask the kernel to fault the mapped tables in at open
    /// Borrowed host BF16 scales, one per GLOBAL row (forward.cu's --hy41-scales buffer). F8_E4M3 tables only; when
    /// non-null it replaces scales_path and each table must end within the first scales_rows entries.
    const uint16_t* scales_host = nullptr;
    uint64_t scales_rows = 0;
};

class EngramRowProvider
#if defined(STRATA_HY4_FLASH_ENGRAM_HAS_HOOKS)
    : public EngramProvider
#endif
{
public:
    /// A fetch in flight. The ids array and the output buffer passed to issue() must stay alive until collect()
    /// returns for that ticket. Tickets are independent: issuing all four tables before layer 0 and collecting
    /// them in layer order is the intended use, and collecting out of order is allowed.
    struct Ticket {
        uint64_t serial = 0;
    };

    struct Stats {
        uint64_t tickets = 0;   ///< issue() calls
        uint64_t rows = 0;      ///< rows requested (including zero rows and out-of-range ids)
        uint64_t raw_bytes = 0; ///< rows * row_bytes, the logical table bytes behind those rows
        uint64_t unpack_ns = 0; ///< worker time decoding and scaling rows into the caller buffer
    };

    EngramRowProvider();
    ~EngramRowProvider();
    EngramRowProvider(const EngramRowProvider&) = delete;
    EngramRowProvider& operator=(const EngramRowProvider&) = delete;

    /// Map or open the table ranges. `head_dim` is the row width in elements the caller will decode (96 for
    /// Hy4.1-flash); row_bytes must hold exactly head_dim values in the declared format.
    bool open(const std::vector<EngramTableFile>& tables, int head_dim, const EngramProviderOptions& options,
              std::string& error);
    void close();
    bool is_open() const;
    EngramProviderMode mode() const;

    /// Start decoding `n_rows` rows (already multiplied out: n_tokens * columns) of `head_dim` floats each into
    /// `out`. Returns immediately. Before layer 0 one can issue the tickets of every Engram table; the work queue
    /// is FIFO in issue order, so the table injected first gets decoded first. Out-of-range ids decode to zeros.
    Ticket issue(const int64_t* ids, int n_rows, int head_dim, float* out);

    /// Wait until `ticket`'s rows are in its output buffer (other tickets may still be running). Returns false on
    /// an I/O error.
    bool collect(Ticket ticket, std::string& error);

    /// Blocking issue+collect, for callers that just want the rows.
    bool gather(const int64_t* ids, int n_rows, int head_dim, float* out, std::string& error);

    /// Blocking gather of the original stored bytes, in request order, in the GGUF encoding (the hooks.hpp
    /// EngramProvider contract: type 43 = F8_E4M3, 8 = Q8_0). Out-of-range ids fill zeros.
    bool gather_raw(const int64_t* ids, std::size_t count, uint32_t row_bytes, uint32_t type, uint8_t* dst,
                    std::string& error);

#if defined(STRATA_HY4_FLASH_ENGRAM_HAS_HOOKS)
    bool gather(const EngramBatch& batch, std::string& error) override {
        return gather_raw(batch.ids, batch.count, batch.row_bytes, batch.type, batch.destination, error);
    }
#endif

    const Stats& stats() const;
    void reset_stats();
    /// Direct or Nvme mode, after collection: the underlying reader's counters (cache hits, dedup, reads, bytes, latency percentiles).
    /// Returns null in Ram mode or when closed.
    const ngram::ReaderStats* direct_stats() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

/// Row decoders (engram_unpack.cpp). The bit patterns match dequant_f8_e4m3_row and dequant_q8_0_row in
/// fp8.hpp / forward.cu exactly; the x86 build also has AVX2 paths behind a runtime check.
float engram_bf16_to_f32(uint16_t bits);
void engram_dequant_f8_e4m3_row(const uint8_t* src, int n, float* dst);
void engram_dequant_f8_e4m3_scaled_row(const uint8_t* src, int n, float scale, float* dst);
void engram_dequant_q8_0_row(const uint8_t* src, int n, float* dst);
/// AVX2 row decoders: bitwise equal to the scalar ones above (all 256 F8 values come from the same table).
void engram_dequant_f8_e4m3_plain_row_avx2(const uint8_t* src, int n, float* dst);
void engram_dequant_f8_e4m3_row_avx2(const uint8_t* src, int n, float scale, float* dst);
void engram_dequant_q8_0_row_avx2(const uint8_t* src, int n, float* dst);
/// Optional rounded binary16 output. Returns false without writing if AVX2/F16C
/// is unavailable. The FP32 lookup path must not round before its RMS reduction.
bool engram_f8_to_half(const uint8_t* src, int n, uint16_t scale, uint16_t* out);
/// True when the running CPU executes the AVX2 paths (x86 with AVX2/FMA; false on aarch64 and older x86).
bool engram_provider_avx2();

} // namespace strata::hy4_flash
