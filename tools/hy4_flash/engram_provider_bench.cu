// tools/hy4_flash/engram_provider_bench.cu - measures the Hy4.1-flash Engram row provider.
//
// What it measures, with the provider from engine/include/strata/hy4flash_gguf/engram_provider.hpp:
//   1. Parity: sample rows decoded by the provider (Ram and Direct backends) against the scalar reference
//      decoders (all 256 F8_E4M3 values in memory, plus rows read back from the table file with their BF16
//      scales), bitwise.
//   2. Fetch latency for M = 1 (decode), M = 8 (speculative verify) and M = 32768 (prefill): four Engram tables
//      (blocks 1, 11, 21, 31), 16 columns per token, 96 values per row. Fresh random ids every iteration, so the
//      Direct backend's row cache does not fake a warm hit; a separate "hot" run reuses the same ids to show
//      what the cache does for recurring n-grams.
//   3. GPU overlap: issue all four tickets, launch a layer-0 proxy (the three dense FFN GEMMs of block 0:
//      3072 -> 2 x 13824 -> 3072, fp16 tensor cores) on the compute stream, collect each table while the GPU
//      runs, copy it pinned -> device ring on a second stream, and read the device timeline events. The exposed
//      stall is max(0, ready(device) - end of layer-0 GEMMs) over all four tables: a conservative bound (the
//      real tables are consumed at blocks 1, 11, 21 and 31, after more GPU work). The ring is the only device
//      memory the provider path needs: 24 KiB at M=1, 196 KiB at M=8, 805 MiB at M=32768 (the engine's existing
//      kEngramRows scratch size); the provider itself adds 0 bytes of VRAM, checked with cudaMemGetInfo.
//   4. --layer0-us repeats the layer-0 GEMMs to match a given per-layer budget (e.g. 440 us = 18.6 ms/token
//      over 42 layers, the 1x3090 Maya Q3_K decode row on LEADERBOARD.md), so the overlap claim can be read
//      against a realistic block-0 time as well as against the bare GEMM pass.
//
// The table can be synthetic (--gen writes --bytes of deterministic rows to --table, plus --gen-scales BF16
// scales) or a real GGUF shard slice (--table/--offset/--rows/--format q8|f8, --scales/--scales-offset).
//
// Usage example (rig, under the GPU lane lock):
//   hy4_flash_engram_provider_bench --gen --bytes 17179869184 --table /mnt/nvme2/scratch/.../engram_f8_16g.bin \
//       --scales /mnt/nvme2/models/hy4.1-flash/peasantsmith/Engram/Hy4.1-Flash-engram-scales.bf16 \
//       --rows 178956970 --tokens 1,8,32768 --threads 32 --layer0-us 440 --json result.json
#include "strata/hy4flash_gguf/engram_provider.hpp"
#include "strata/ngram/ple_reader.hpp"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

using namespace strata::hy4_flash;

namespace {

using Clock = std::chrono::steady_clock;

double now_ms() { return std::chrono::duration<double, std::milli>(Clock::now().time_since_epoch()).count(); }

#define CUDA_CHECK(expr)                                                                                               \
    do {                                                                                                               \
        const cudaError_t e_ = (expr);                                                                                 \
        if (e_ != cudaSuccess) {                                                                                       \
            std::fprintf(stderr, "CUDA error: %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__);            \
            std::exit(1);                                                                                              \
        }                                                                                                              \
    } while (0)

#define CUBLAS_CHECK(expr)                                                                                             \
    do {                                                                                                               \
        const cublasStatus_t s_ = (expr);                                                                              \
        if (s_ != CUBLAS_STATUS_SUCCESS) {                                                                             \
            std::fprintf(stderr, "cuBLAS error: %d at %s:%d\n", (int) s_, __FILE__, __LINE__);                        \
            std::exit(1);                                                                                              \
        }                                                                                                              \
    } while (0)

struct Args {
    std::string dir = "/mnt/nvme2/scratch/hy41-strata-opt/w07-engram";
    std::string table;
    std::string scales;
    uint64_t rows = 0;          // 0 -> derived from --bytes / row_bytes
    uint64_t bytes = 16ull << 30; // synthetic table size
    uint64_t offset = 0;
    uint64_t scales_offset = 0;
    std::string format = "f8";
    int head_dim = 96;
    int columns = 16;
    int layers = 4;
    int threads = 32;
    uint64_t cache_rows = 1u << 20;
    uint32_t max_inflight = 256;
    std::vector<std::string> modes = {"ram", "direct"};
    std::vector<int> tokens = {1, 8, 32768};
    bool gen = false;
    bool gen_scales = false;
    bool gpu = true;
    int gpu_id = 0;
    double layer0_us = 440.0; // extra overlap run with a stretched layer-0 budget; 0 = skip
    std::string json_path;
    int hidden = 3072;
    int ff = 13824;
    double hot_frac = 0.25;
    bool lock = false;
    bool prefetch = false;
    int ram_iters = 0; // 0 = per-token defaults
    int chunk_tokens = 2048; // double-buffered chunked prefill for M > chunk_tokens; 0 = single-shot ring
    int proxy_blocks = 32;   // full-model proxy passes per chunk in the chunked run
};

void usage() {
    std::printf(
        "hy4_flash_engram_provider_bench options:\n"
        "  --dir <path>            scratch dir (default %s)\n"
        "  --table <path>          table file (default <dir>/engram_<format>_<bytes>.bin)\n"
        "  --scales <path>         BF16 scale sidecar (optional)\n"
        "  --offset <bytes>        byte offset of row 0 in --table (default 0)\n"
        "  --rows <n>              rows in the range (default --bytes / row_bytes)\n"
        "  --bytes <n>             synthetic table size when --gen (default 16 GiB)\n"
        "  --format f8|q8          row format (default f8)\n"
        "  --head-dim <n>          values per row (default 96)\n"
        "  --columns <n>           columns per token (default 16 = (3-1)*8)\n"
        "  --layers <n>            Engram tables (default 4: blocks 1, 11, 21, 31)\n"
        "  --threads <n>           provider decode threads (default 32)\n"
        "  --cache-rows <n>        Direct hot-row cache rows (default 1048576)\n"
        "  --modes ram,direct      backends to measure\n"
        "  --tokens 1,8,32768      token counts to measure\n"
        "  --iters 1:300,8:100     iterations per token count (default 1:300, 8:100, 32768:3)\n"
        "  --gen                   generate the synthetic table if missing\n"
        "  --gen-scales            generate <table>.scales.bf16 if --scales is not given and file missing\n"
        "  --no-gpu                skip CUDA (fetch only)\n"
        "  --gpu <id>              device (default 0)\n"
        "  --layer0-us <us>        second overlap run with layer-0 stretched to this budget (default 440, 0 off)\n"
        "  --hot-frac <f>          fraction of hot-id rows in the hot run (default 0.25)\n"
        "  --lock                  mlock mapped tables in Ram mode\n"
        "  --prefetch              madvise(WILLNEED) mapped tables in Ram mode\n"
        "  --json <path>           write the measurements as JSON\n"
        "  --hidden <n> --ff <n>   dense FFN proxy dims (default 3072, 13824)\n"
        "  --chunk-tokens <n>      double-buffered prefill chunk for M > n (default 2048, 0 = off)\n"
        "  --proxy-blocks <n>      proxy layer passes per prefill chunk (default 32)\n",
        Args{}.dir.c_str());
}

int parse_int(const char* s) { return std::atoi(s); }
uint64_t parse_u64(const char* s) { return std::strtoull(s, nullptr, 10); }

Args parse_args(int argc, char** argv) {
    Args a;
    for (int i = 1; i < argc; ++i) {
        const std::string k = argv[i];
        auto need = [&](const char* name) -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "missing value for %s\n", name);
                std::exit(2);
            }
            return argv[++i];
        };
        if (k == "--dir") a.dir = need("--dir");
        else if (k == "--table") a.table = need("--table");
        else if (k == "--scales") a.scales = need("--scales");
        else if (k == "--offset") a.offset = parse_u64(need("--offset"));
        else if (k == "--rows") a.rows = parse_u64(need("--rows"));
        else if (k == "--bytes") a.bytes = parse_u64(need("--bytes"));
        else if (k == "--scales-offset") a.scales_offset = parse_u64(need("--scales-offset"));
        else if (k == "--format") a.format = need("--format");
        else if (k == "--head-dim") a.head_dim = parse_int(need("--head-dim"));
        else if (k == "--columns") a.columns = parse_int(need("--columns"));
        else if (k == "--layers") a.layers = parse_int(need("--layers"));
        else if (k == "--threads") a.threads = parse_int(need("--threads"));
        else if (k == "--cache-rows") a.cache_rows = parse_u64(need("--cache-rows"));
        else if (k == "--modes") {
            a.modes.clear();
            std::string v = need("--modes");
            size_t p = 0;
            while (p <= v.size()) {
                const size_t q = v.find(',', p);
                const std::string m = v.substr(p, q == std::string::npos ? std::string::npos : q - p);
                if (!m.empty()) a.modes.push_back(m);
                if (q == std::string::npos) break;
                p = q + 1;
            }
        } else if (k == "--tokens") {
            a.tokens.clear();
            std::string v = need("--tokens");
            size_t p = 0;
            while (p <= v.size()) {
                const size_t q = v.find(',', p);
                const std::string m = v.substr(p, q == std::string::npos ? std::string::npos : q - p);
                if (!m.empty()) a.tokens.push_back(std::atoi(m.c_str()));
                if (q == std::string::npos) break;
                p = q + 1;
            }
        } else if (k == "--gen") a.gen = true;
        else if (k == "--gen-scales") a.gen_scales = true;
        else if (k == "--no-gpu") a.gpu = false;
        else if (k == "--gpu") a.gpu_id = parse_int(need("--gpu"));
        else if (k == "--layer0-us") a.layer0_us = std::atof(need("--layer0-us"));
        else if (k == "--hot-frac") a.hot_frac = std::atof(need("--hot-frac"));
        else if (k == "--lock") a.lock = true;
        else if (k == "--prefetch") a.prefetch = true;
        else if (k == "--json") a.json_path = need("--json");
        else if (k == "--hidden") a.hidden = parse_int(need("--hidden"));
        else if (k == "--ff") a.ff = parse_int(need("--ff"));
        else if (k == "--chunk-tokens") a.chunk_tokens = parse_int(need("--chunk-tokens"));
        else if (k == "--proxy-blocks") a.proxy_blocks = parse_int(need("--proxy-blocks"));
        else if (k == "--help" || k == "-h") {
            usage();
            std::exit(0);
        } else {
            std::fprintf(stderr, "unknown option %s\n", k.c_str());
            std::exit(2);
        }
    }
    return a;
}

bool write_all(int fd, const void* data, size_t n) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    while (n > 0) {
        const ssize_t w = ::write(fd, p, n);
        if (w <= 0) return false;
        p += w;
        n -= (size_t) w;
    }
    return true;
}

bool pread_all(int fd, void* dst, size_t n, uint64_t off) {
    uint8_t* p = static_cast<uint8_t*>(dst);
    while (n > 0) {
        const ssize_t r = ::pread(fd, p, n, (off_t) off);
        if (r <= 0) return false;
        p += r;
        n -= (size_t) r;
        off += (uint64_t) r;
    }
    return true;
}

uint64_t file_size(const std::string& path) {
    struct stat st;
    if (::stat(path.c_str(), &st) != 0) return 0;
    return (uint64_t) st.st_size;
}

// Deterministic table. F8_E4M3: random bytes. Q8_0: random bytes with finite fp16 deltas (exponent 10..29).
bool gen_table(const std::string& path, uint64_t n_rows, uint32_t row_bytes, bool q8, uint64_t bytes) {
    const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) {
        std::fprintf(stderr, "cannot create %s\n", path.c_str());
        return false;
    }
    // Q8_0 chunks are a multiple of 34 bytes so every block delta is patched consistently across chunks.
    const size_t chunk = q8 ? (size_t) 34 * 131072 : (size_t) 8u << 20;
    std::vector<uint8_t> buf(chunk);
    uint64_t state = 0x243F6A8885A308D3ull;
    uint64_t left = bytes;
    (void) n_rows;
    (void) row_bytes;
    while (left > 0) {
        const size_t n = (size_t) std::min<uint64_t>(left, chunk);
        uint64_t* w = reinterpret_cast<uint64_t*>(buf.data());
        const size_t q = n / 8;
        for (size_t i = 0; i < q; ++i) {
            state = state * 6364136223846793005ull + 1442695040888963407ull;
            w[i] = state ^ (state >> 29);
        }
        for (size_t i = q * 8; i < n; ++i) buf[i] = (uint8_t) (state >> ((i & 7) * 8));
        if (q8) {
            for (size_t i = 0; i + 2 <= n; i += 34) {
                state = state * 6364136223846793005ull + 1442695040888963407ull;
                const uint16_t sign = (uint16_t) ((state >> 7) & 0x8000);
                const uint16_t exp = (uint16_t) (10 + ((state >> 13) % 20));
                const uint16_t man = (uint16_t) ((state >> 21) & 0x3FF);
                const uint16_t h = (uint16_t) (sign | (exp << 10) | man);
                buf[i] = (uint8_t) (h & 0xFF);
                buf[i + 1] = (uint8_t) (h >> 8);
            }
        }
        if (!write_all(fd, buf.data(), n)) {
            ::close(fd);
            return false;
        }
        left -= n;
    }
    ::fsync(fd);
    ::close(fd);
    return true;
}

bool gen_scales(const std::string& path, uint64_t n_rows) {
    const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) return false;
    const size_t chunk = 4u << 20;
    std::vector<uint16_t> buf(chunk / 2);
    uint64_t state = 0x13198A2E03707344ull;
    uint64_t left = n_rows;
    while (left > 0) {
        const size_t n = (size_t) std::min<uint64_t>(left, buf.size());
        for (size_t i = 0; i < n; ++i) {
            state = state * 6364136223846793005ull + 1442695040888963407ull;
            const uint16_t sign = (uint16_t) ((state >> 7) & 0x8000);
            const uint16_t exp = (uint16_t) (118 + ((state >> 13) % 13));
            const uint16_t man = (uint16_t) ((state >> 21) & 0x7F);
            buf[i] = (uint16_t) (sign | (exp << 7) | man);
        }
        if (!write_all(fd, buf.data(), n * 2)) {
            ::close(fd);
            return false;
        }
        left -= n;
    }
    ::fsync(fd);
    ::close(fd);
    return true;
}

// ---- host buffers ----------------------------------------------------------------------------------------

struct HostBufs {
    std::vector<float*> p;
    size_t per_layer_floats = 0;
    bool pinned = false;
    bool alloc(int layers, size_t floats_per_layer, bool pin) {
        p.assign((size_t) layers, nullptr);
        per_layer_floats = floats_per_layer;
        pinned = pin;
        for (int l = 0; l < layers; ++l) {
            if (pin) {
                if (cudaHostAlloc((void**) &p[(size_t) l], floats_per_layer * sizeof(float), cudaHostAllocDefault) !=
                    cudaSuccess)
                    return false;
            } else {
                p[(size_t) l] = static_cast<float*>(std::aligned_alloc(64, ((floats_per_layer * sizeof(float) + 63) / 64) * 64));
                if (p[(size_t) l] == nullptr) return false;
            }
        }
        return true;
    }
    void free_all() {
        for (float* q : p) {
            if (q == nullptr) continue;
            if (pinned) cudaFreeHost(q);
            else std::free(q);
        }
        p.clear();
    }
    ~HostBufs() { free_all(); }
};

// ---- workloads -------------------------------------------------------------------------------------------

struct Workload {
    int tokens = 0, n_rows = 0, layers = 0, iters = 0;
    bool reuse = false;
    std::vector<int64_t> ids;
    const int64_t* layer_ids(int it, int l) const {
        const size_t base = reuse ? 0 : (size_t) it * (size_t) layers * (size_t) n_rows;
        return ids.data() + base + (size_t) l * (size_t) n_rows;
    }
};

uint64_t splitmix(uint64_t& s) {
    s += 0x9E3779B97F4A7C15ull;
    uint64_t z = s;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

Workload make_workload(const Args& a, int tokens, int iters, bool reuse, double hot_frac, uint64_t seed) {
    Workload w;
    w.tokens = tokens;
    w.n_rows = tokens * a.columns;
    w.layers = a.layers;
    w.iters = iters;
    w.reuse = reuse;
    const size_t slices = reuse ? 1 : (size_t) iters;
    w.ids.resize(slices * (size_t) a.layers * (size_t) w.n_rows);
    uint64_t s = seed * 0x9E3779B97F4A7C15ull + 0x1234567ull;
    const uint64_t hot_set = std::min<uint64_t>(a.rows, 4096);
    const uint64_t hot_thresh = (uint64_t) std::llround(hot_frac * 10000.0);
    for (size_t i = 0; i < w.ids.size(); ++i) {
        const uint64_t r = splitmix(s);
        if (hot_thresh > 0 && (r % 10000) < hot_thresh) w.ids[i] = (int64_t) (splitmix(s) % hot_set);
        else w.ids[i] = (int64_t) (splitmix(s) % a.rows);
    }
    return w;
}

// ---- results ---------------------------------------------------------------------------------------------

struct FetchRow {
    std::string mode, kind;
    int tokens = 0, n_rows = 0, iters = 0;
    uint64_t rows_total = 0, raw_bytes = 0;
    double mean_ms = 0, min_ms = 0, p50_ms = 0, max_ms = 0;
    double ready_ms[4] = {0, 0, 0, 0};
    double unpack_ms = 0;
    uint64_t cache_hits = 0, dedup_rows = 0, reads = 0, read_bytes = 0, requests = 0;
    double read_p50_us = 0, read_p99_us = 0, wait_us = 0;
};

struct OverlapRow {
    std::string mode, kind;
    int tokens = 0, iters = 0, reps = 1;
    double l0_ms = 0;        // mean layer-0 GPU time (events)
    double exposed_ms = 0;   // mean of max(0, max_l ready(device after l0 end)) over iterations
    double exposed_min_ms = 0;
    double host_ms = 0;      // mean host wall per step (issue..all copies submitted + sync)
    double ready_rel_ms[4] = {0, 0, 0, 0}; // mean device-timeline ready(l) - l0_end
    uint64_t ring_bytes = 0;
    double ring_copy_ms = 0; // mean time from l0 end to last copy done (device timeline)
    int chunk_tokens = 0;    // nonzero for the double-buffered chunked pipeline
};

std::vector<FetchRow> g_fetch;
std::vector<OverlapRow> g_overlap;
std::string g_parity_summary;
uint64_t g_vram_before_open = 0, g_vram_after_open = 0;

// ---- GPU proxy -------------------------------------------------------------------------------------------

struct Gpu {
    cublasHandle_t cb = nullptr;
    cudaStream_t s = nullptr, scopy = nullptr;
    __half *a = nullptr, *b_up = nullptr, *b_gate = nullptr, *b_down = nullptr;
    __half *c_up = nullptr, *c_gate = nullptr, *d_out = nullptr;
    int max_m = 0, hidden = 0, ff = 0;

    bool init(int max_tokens, int h, int f) {
        hidden = h;
        ff = f;
        max_m = max_tokens;
        CUBLAS_CHECK(cublasCreate(&cb));
        CUDA_CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
        CUDA_CHECK(cudaStreamCreateWithFlags(&scopy, cudaStreamNonBlocking));
        CUBLAS_CHECK(cublasSetStream(cb, s));
        // Fill constants for the weights and activations on the host once, then upload.
        const size_t w_up = (size_t) hidden * (size_t) ff;
        const size_t act = (size_t) max_m * (size_t) std::max(hidden, ff);
        std::vector<__half> hw(w_up * 2);
        uint64_t st = 0xC0FFEE123456789ull;
        for (size_t i = 0; i < hw.size(); ++i) {
            const float v = ((float) ((splitmix(st) >> 40) & 0xFF) - 127.5f) * 1e-4f;
            hw[i] = __float2half(v);
        }
        CUDA_CHECK(cudaMalloc(&b_up, w_up * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&b_gate, w_up * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&b_down, w_up * sizeof(__half)));
        CUDA_CHECK(cudaMemcpy(b_up, hw.data(), w_up * sizeof(__half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(b_gate, hw.data() + w_up, w_up * sizeof(__half), cudaMemcpyHostToDevice));
        // Down projection: [ff, hidden], same element count.
        std::vector<__half> hd(w_up);
        for (size_t i = 0; i < hd.size(); ++i) hd[i] = hw[(i * 7 + 3) % hw.size()];
        CUDA_CHECK(cudaMemcpy(b_down, hd.data(), w_up * sizeof(__half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&a, act * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&c_up, (size_t) max_m * (size_t) ff * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&c_gate, (size_t) max_m * (size_t) ff * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&d_out, (size_t) max_m * (size_t) hidden * sizeof(__half)));
        CUDA_CHECK(cudaMemset(a, 0x3C, act * sizeof(__half)));
        CUDA_CHECK(cudaDeviceSynchronize());
        return true;
    }
    void free_all() {
        if (cb) cublasDestroy(cb);
        cb = nullptr;
        cudaStreamDestroy(s);
        cudaStreamDestroy(scopy);
        cudaFree(a); cudaFree(b_up); cudaFree(b_gate); cudaFree(b_down);
        cudaFree(c_up); cudaFree(c_gate); cudaFree(d_out);
        a = b_up = b_gate = b_down = c_up = c_gate = d_out = nullptr;
    }
};

// Row-major C[M,N] = A[M,K] * B[K,N] in fp16 with fp32 accumulate.
void gemm_row(cublasHandle_t cb, int M, int N, int K, const __half* B, const __half* A, __half* C) {
    // With CUBLAS_COMPUTE_32F the scaling factors are host floats, even when A, B and C are fp16.
    const float alpha = 1.f, beta = 0.f;
    CUBLAS_CHECK(cublasGemmEx(cb, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha, B, CUDA_R_16F, N, A, CUDA_R_16F, K,
                              &beta, C, CUDA_R_16F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

// The three dense FFN GEMMs of block 0: up, gate, down.
void layer0_pass(Gpu& g, int M) {
    gemm_row(g.cb, M, g.ff, g.hidden, g.b_up, g.a, g.c_up);
    gemm_row(g.cb, M, g.ff, g.hidden, g.b_gate, g.a, g.c_gate);
    gemm_row(g.cb, M, g.hidden, g.ff, g.b_down, g.c_up, g.d_out);
}

double measure_layer0_ms(Gpu& g, int M, int reps) {
    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));
    for (int i = 0; i < 2; ++i) layer0_pass(g, M);
    CUDA_CHECK(cudaStreamSynchronize(g.s));
    const int n = M > 4096 ? 2 : 10;
    double best = 1e30;
    for (int i = 0; i < n; ++i) {
        CUDA_CHECK(cudaEventRecord(e0, g.s));
        for (int r = 0; r < reps; ++r) layer0_pass(g, M);
        CUDA_CHECK(cudaEventRecord(e1, g.s));
        CUDA_CHECK(cudaEventSynchronize(e1));
        float ms = 0;
        CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
        best = std::min(best, (double) ms);
    }
    CUDA_CHECK(cudaEventDestroy(e0));
    CUDA_CHECK(cudaEventDestroy(e1));
    return best;
}

// ---- fetch-only run --------------------------------------------------------------------------------------

FetchRow run_fetch(EngramRowProvider& p, const Args& a, const Workload& w, const std::string& mode,
                   const std::string& kind, HostBufs& out) {
    const int L = a.layers, n = w.n_rows, hd = a.head_dim;
    std::vector<double> totals(w.iters);
    std::vector<double> ready((size_t) L, 0.0);
    std::vector<EngramRowProvider::Ticket> tk((size_t) L);
    p.reset_stats();
    for (int it = 0; it < w.iters; ++it) {
        const double t0 = now_ms();
        for (int l = 0; l < L; ++l) tk[(size_t) l] = p.issue(w.layer_ids(it, l), n, hd, out.p[(size_t) l]);
        for (int l = 0; l < L; ++l) {
            std::string err;
            if (!p.collect(tk[(size_t) l], err)) {
                std::fprintf(stderr, "collect failed: %s\n", err.c_str());
                std::exit(1);
            }
            ready[(size_t) l] += now_ms() - t0;
        }
        totals[(size_t) it] = now_ms() - t0;
    }
    std::vector<double> srt = totals;
    std::sort(srt.begin(), srt.end());
    FetchRow r;
    r.mode = mode;
    r.kind = kind;
    r.tokens = w.tokens;
    r.n_rows = n;
    r.iters = w.iters;
    r.rows_total = (uint64_t) w.iters * (uint64_t) L * (uint64_t) n;
    r.raw_bytes = r.rows_total * (uint64_t) (a.format == "f8" ? hd : (hd + 31) / 32 * 34);
    double sum = 0;
    for (double v : totals) sum += v;
    r.mean_ms = sum / (double) totals.size();
    r.min_ms = srt.front();
    r.max_ms = srt.back();
    r.p50_ms = srt[srt.size() / 2];
    for (int l = 0; l < L; ++l) r.ready_ms[l] = ready[(size_t) l] / (double) w.iters;
    const auto& st = p.stats();
    r.unpack_ms = (double) st.unpack_ns / 1e6 / (double) w.iters;
    if (const auto* ds = p.direct_stats()) {
        r.requests = ds->requests;
        r.cache_hits = ds->cache_hits;
        r.dedup_rows = ds->dedup_rows;
        r.reads = ds->reads;
        r.read_bytes = ds->bytes;
        r.wait_us = ds->wait_us;
        r.read_p50_us = ds->percentile(0.5);
        r.read_p99_us = ds->percentile(0.99);
    }
    std::printf("fetch %-6s %-9s M=%-5d rows/layer=%-7d iters=%-4d mean=%.3f ms p50=%.3f min=%.3f max=%.3f "
                "raw=%.1f MB/s unpack=%.3f ms ready=[%.3f %.3f %.3f %.3f] ms",
                mode.c_str(), kind.c_str(), w.tokens, n, w.iters, r.mean_ms, r.p50_ms, r.min_ms, r.max_ms,
                r.raw_bytes / (r.mean_ms * 1e3), r.unpack_ms, r.ready_ms[0], r.ready_ms[1], r.ready_ms[2],
                r.ready_ms[3]);
    if (p.mode() == EngramProviderMode::Direct)
        std::printf(" | io: req=%llu hit=%llu dedup=%llu reads=%llu bytes=%.1f MB p50=%.1f us p99=%.1f us",
                    (unsigned long long) r.requests, (unsigned long long) r.cache_hits,
                    (unsigned long long) r.dedup_rows, (unsigned long long) r.reads, (double) r.read_bytes / 1e6,
                    r.read_p50_us, r.read_p99_us);
    std::printf("\n");
    std::fflush(stdout);
    return r;
}

// ---- GPU overlap run -------------------------------------------------------------------------------------

OverlapRow run_overlap(EngramRowProvider& p, const Args& a, const Workload& w, HostBufs& out, Gpu& g,
                       const std::string& mode, const std::string& kind, int reps, int iters) {
    const int L = a.layers, n = w.n_rows, hd = a.head_dim;
    const size_t slot_floats = (size_t) n * (size_t) hd;
    const size_t slot_bytes = slot_floats * sizeof(float);
    const uint64_t ring_bytes = (uint64_t) slot_bytes * (uint64_t) L;
    float* ring = nullptr;
    CUDA_CHECK(cudaMalloc(&ring, ring_bytes));
    std::vector<cudaEvent_t> e_ready((size_t) L);
    for (int l = 0; l < L; ++l) CUDA_CHECK(cudaEventCreate(&e_ready[(size_t) l]));
    cudaEvent_t e_l0_start, e_l0_end, e_copy_end;
    CUDA_CHECK(cudaEventCreate(&e_l0_start));
    CUDA_CHECK(cudaEventCreate(&e_l0_end));
    CUDA_CHECK(cudaEventCreate(&e_copy_end));

    std::vector<EngramRowProvider::Ticket> tk((size_t) L);
    double sum_l0 = 0, sum_exp = 0, sum_host = 0, sum_copy_end = 0;
    double min_exp = 1e30;
    std::vector<double> ready_rel((size_t) L, 0.0);
    p.reset_stats();
    for (int it = 0; it < iters; ++it) {
        const double th0 = now_ms();
        for (int l = 0; l < L; ++l) tk[(size_t) l] = p.issue(w.layer_ids(it, l), n, hd, out.p[(size_t) l]);
        // Layer-0 proxy on the compute stream; reps repeats the three GEMMs to match a per-layer budget.
        CUDA_CHECK(cudaEventRecord(e_l0_start, g.s));
        for (int r = 0; r < reps; ++r) layer0_pass(g, w.tokens);
        CUDA_CHECK(cudaEventRecord(e_l0_end, g.s));
        for (int l = 0; l < L; ++l) {
            std::string err;
            if (!p.collect(tk[(size_t) l], err)) {
                std::fprintf(stderr, "collect failed: %s\n", err.c_str());
                std::exit(1);
            }
            CUDA_CHECK(cudaMemcpyAsync(ring + (size_t) l * slot_floats, out.p[(size_t) l], slot_bytes,
                                       cudaMemcpyHostToDevice, g.scopy));
            CUDA_CHECK(cudaEventRecord(e_ready[(size_t) l], g.scopy));
        }
        CUDA_CHECK(cudaEventRecord(e_copy_end, g.scopy));
        CUDA_CHECK(cudaStreamSynchronize(g.scopy));
        CUDA_CHECK(cudaStreamSynchronize(g.s));
        sum_host += now_ms() - th0;
        float ms = 0;
        CUDA_CHECK(cudaEventElapsedTime(&ms, e_l0_start, e_l0_end));
        const double l0 = ms;
        double worst = 0;
        for (int l = 0; l < L; ++l) {
            float r = 0;
            CUDA_CHECK(cudaEventElapsedTime(&r, e_l0_end, e_ready[(size_t) l]));
            ready_rel[(size_t) l] += r;
            worst = std::max(worst, (double) r);
        }
        float ce = 0;
        CUDA_CHECK(cudaEventElapsedTime(&ce, e_l0_end, e_copy_end));
        sum_copy_end += ce;
        // First iteration: check the copy landed (sample).
        if (it == 0) {
            float sample_host[8], sample_dev[8];
            std::memcpy(sample_host, out.p[0], sizeof(sample_host));
            CUDA_CHECK(cudaMemcpy(sample_dev, ring, sizeof(sample_dev), cudaMemcpyDeviceToHost));
            if (std::memcmp(sample_host, sample_dev, sizeof(sample_host)) != 0) {
                std::fprintf(stderr, "ring copy verification failed for %s M=%d\n", mode.c_str(), w.tokens);
                std::exit(1);
            }
        }
        sum_l0 += l0;
        sum_exp += worst;
        min_exp = std::min(min_exp, worst);
    }
    OverlapRow r;
    r.mode = mode;
    r.kind = kind;
    r.tokens = w.tokens;
    r.iters = iters;
    r.reps = reps;
    r.l0_ms = sum_l0 / iters;
    r.exposed_ms = sum_exp / iters;
    r.exposed_min_ms = min_exp;
    r.host_ms = sum_host / iters;
    r.ring_bytes = ring_bytes;
    r.ring_copy_ms = sum_copy_end / iters;
    for (int l = 0; l < L; ++l) r.ready_rel_ms[l] = ready_rel[(size_t) l] / iters;
    std::printf("overlap %-6s %-9s M=%-5d reps=%-3d iters=%-2d l0=%.3f ms exposed=%.3f ms (min %.3f) ring=%.1f KiB "
                "copy_tail=%.3f ms host=%.3f ms ready_rel=[%.3f %.3f %.3f %.3f] ms\n",
                mode.c_str(), kind.c_str(), w.tokens, reps, iters, r.l0_ms, r.exposed_ms, r.exposed_min_ms,
                (double) ring_bytes / 1024.0, r.ring_copy_ms, r.host_ms, r.ready_rel_ms[0], r.ready_rel_ms[1],
                r.ready_rel_ms[2], r.ready_rel_ms[3]);
    std::fflush(stdout);
    for (int l = 0; l < L; ++l) cudaEventDestroy(e_ready[(size_t) l]);
    cudaEventDestroy(e_l0_start);
    cudaEventDestroy(e_l0_end);
    cudaEventDestroy(e_copy_end);
    cudaFree(ring);
    return r;
}

// ---- chunked double-buffered prefill ----------------------------------------------------------------
//
// One prompt of M tokens is processed as chunk_tokens-token chunks. Two host row buffers and two device
// ring slots alternate: chunk c+1's provider tickets are issued and its rows collected/uploaded while the
// GPU runs the proxy passes of chunk c. Exposed time is the GPU idle gap between chunks plus the first
// chunk's host preparation, measured from stream events, so it is the prefill stall the model would see.
OverlapRow run_overlap_chunked(EngramRowProvider& p, const Args& a, const Workload& w, Gpu& g,
                               const std::string& mode, const std::string& kind, int iters, int chunk_tokens) {
    const int L = a.layers, M = w.tokens, hd = a.head_dim, cols = a.columns;
    const int chunk_rows = chunk_tokens * cols;
    const size_t chunk_floats = (size_t) chunk_rows * (size_t) hd;
    const uint64_t ring_bytes = 2ull * (uint64_t) L * (uint64_t) chunk_floats * sizeof(float);
    float* ring = nullptr;
    CUDA_CHECK(cudaMalloc(&ring, ring_bytes));
    HostBufs hb[2];
    for (int i = 0; i < 2; ++i) {
        if (!hb[i].alloc(L, chunk_floats, true)) {
            std::fprintf(stderr, "chunked pinned host buffer allocation failed\n");
            std::exit(1);
        }
    }
    const int chunks = (M + chunk_tokens - 1) / chunk_tokens;
    std::vector<cudaEvent_t> up_start((size_t) chunks), up_end((size_t) chunks), ch_start((size_t) chunks),
        ch_end((size_t) chunks);
    for (int c = 0; c < chunks; ++c) {
        CUDA_CHECK(cudaEventCreate(&up_start[(size_t) c]));
        CUDA_CHECK(cudaEventCreate(&up_end[(size_t) c]));
        CUDA_CHECK(cudaEventCreate(&ch_start[(size_t) c]));
        CUDA_CHECK(cudaEventCreate(&ch_end[(size_t) c]));
    }
    cudaEvent_t ev_iter_start;
    CUDA_CHECK(cudaEventCreate(&ev_iter_start));
    double sum_gpu = 0, sum_exp = 0, sum_host = 0, sum_copy = 0, min_exp = 1e30;
    float sample_host[8] = {0}, sample_dev[8] = {0};
    const int last_slot0 = ((chunks - 1) % 2 == 0) ? chunks - 1 : chunks - 2;
    std::vector<EngramRowProvider::Ticket> tk((size_t) L);
    p.reset_stats();
    for (int it = 0; it < iters; ++it) {
        const double th0 = now_ms();
        CUDA_CHECK(cudaEventRecord(ev_iter_start, g.s));
        // First chunk: issue all tables, then the loop collects, uploads and launches it.
        int m0 = std::min(chunk_tokens, M);
        for (int l = 0; l < L; ++l)
            tk[(size_t) l] = p.issue(w.layer_ids(it, l), m0 * cols, hd, hb[0].p[(size_t) l]);
        for (int c = 0; c < chunks; ++c) {
            const int slot = c & 1;
            const int tok0 = c * chunk_tokens;
            const int m_c = std::min(chunk_tokens, M - tok0);
            const int n_rows = m_c * cols;
            const size_t copy_bytes = (size_t) n_rows * (size_t) hd * sizeof(float);
            for (int l = 0; l < L; ++l) {
                std::string err;
                if (!p.collect(tk[(size_t) l], err)) {
                    std::fprintf(stderr, "chunked collect failed: %s\n", err.c_str());
                    std::exit(1);
                }
            }
            // The last chunk that lands in slot 0 is still there after the iteration; verify its copy.
            if (it == 0 && c == last_slot0)
                std::memcpy(sample_host, hb[slot].p[0], sizeof(sample_host));
            CUDA_CHECK(cudaEventRecord(up_start[(size_t) c], g.scopy));
            // Slot is reused every two chunks: do not overwrite it until the GPU finished reading it.
            if (c >= 2) CUDA_CHECK(cudaStreamWaitEvent(g.scopy, ch_end[(size_t) (c - 2)], 0));
            for (int l = 0; l < L; ++l)
                CUDA_CHECK(cudaMemcpyAsync(ring + ((size_t) slot * (size_t) L + (size_t) l) * chunk_floats,
                                           hb[slot].p[(size_t) l], copy_bytes, cudaMemcpyHostToDevice, g.scopy));
            CUDA_CHECK(cudaEventRecord(up_end[(size_t) c], g.scopy));
            // GPU work of chunk c starts only once its rows are on the device.
            CUDA_CHECK(cudaStreamWaitEvent(g.s, up_end[(size_t) c], 0));
            CUDA_CHECK(cudaEventRecord(ch_start[(size_t) c], g.s));
            for (int b = 0; b < a.proxy_blocks; ++b) layer0_pass(g, m_c);
            CUDA_CHECK(cudaEventRecord(ch_end[(size_t) c], g.s));
            // Issue the next chunk now so its read/decode runs while the GPU executes chunk c.
            if (c + 1 < chunks) {
                const int ns = (c + 1) & 1;
                const int ntok = (c + 1) * chunk_tokens;
                const int nm = std::min(chunk_tokens, M - ntok);
                if (c >= 1) CUDA_CHECK(cudaEventSynchronize(up_end[(size_t) (c - 1)]));
                for (int l = 0; l < L; ++l)
                    tk[(size_t) l] = p.issue(w.layer_ids(it, l) + (size_t) ntok * (size_t) cols, nm * cols, hd,
                                             hb[ns].p[(size_t) l]);
            }
        }
        CUDA_CHECK(cudaStreamSynchronize(g.scopy));
        CUDA_CHECK(cudaStreamSynchronize(g.s));
        sum_host += now_ms() - th0;
        double gpu_it = 0, exp_it = 0, copy_it = 0;
        for (int c = 0; c < chunks; ++c) {
            float ms = 0, gap = 0;
            CUDA_CHECK(cudaEventElapsedTime(&ms, ch_start[(size_t) c], ch_end[(size_t) c]));
            gpu_it += ms;
            CUDA_CHECK(cudaEventElapsedTime(&ms, up_start[(size_t) c], up_end[(size_t) c]));
            copy_it += ms;
            if (c == 0) CUDA_CHECK(cudaEventElapsedTime(&gap, ev_iter_start, ch_start[0]));
            else CUDA_CHECK(cudaEventElapsedTime(&gap, ch_end[(size_t) (c - 1)], ch_start[(size_t) c]));
            if (gap < 0) gap = 0;
            exp_it += gap;
        }
        sum_gpu += gpu_it;
        sum_exp += exp_it;
        sum_copy += copy_it;
        min_exp = std::min(min_exp, exp_it);
        if (it == 0) {
            CUDA_CHECK(cudaMemcpy(sample_dev, ring, sizeof(sample_dev), cudaMemcpyDeviceToHost));
            if (std::memcmp(sample_host, sample_dev, sizeof(sample_host)) != 0) {
                std::fprintf(stderr, "chunked ring copy verification failed for %s M=%d\n", mode.c_str(), M);
                std::exit(1);
            }
        }
    }
    OverlapRow r;
    r.mode = mode;
    r.kind = kind;
    r.tokens = M;
    r.iters = iters;
    r.reps = 1;
    r.chunk_tokens = chunk_tokens;
    r.l0_ms = sum_gpu / iters;
    r.exposed_ms = sum_exp / iters;
    r.exposed_min_ms = min_exp;
    r.host_ms = sum_host / iters;
    r.ring_bytes = ring_bytes;
    r.ring_copy_ms = sum_copy / iters;
    std::printf("overlap %-6s %-9s M=%-5d chunk=%-5d chunks=%-3d blocks=%-3d iters=%-2d gpu=%.3f ms "
                "exposed=%.3f ms (min %.3f) ring=%.1f MiB copy=%.3f ms host=%.3f ms\n",
                mode.c_str(), kind.c_str(), M, chunk_tokens, chunks, a.proxy_blocks, iters, r.l0_ms,
                r.exposed_ms, r.exposed_min_ms, (double) ring_bytes / (1024.0 * 1024.0), r.ring_copy_ms,
                r.host_ms);
    std::fflush(stdout);
    for (int c = 0; c < chunks; ++c) {
        cudaEventDestroy(up_start[(size_t) c]);
        cudaEventDestroy(up_end[(size_t) c]);
        cudaEventDestroy(ch_start[(size_t) c]);
        cudaEventDestroy(ch_end[(size_t) c]);
    }
    cudaEventDestroy(ev_iter_start);
    cudaFree(ring);
    return r;
}

// ---- parity ----------------------------------------------------------------------------------------------

// Scalar reference: same sequence as fp8.hpp / forward.cu (the test covers all 256 F8 values).
void reference_decode(const uint8_t* src, int n, EngramRowFormat fmt, const uint16_t* scale_bits, float* dst) {
    if (fmt == EngramRowFormat::F8_E4M3) {
        const float s = scale_bits != nullptr ? engram_bf16_to_f32(*scale_bits) : 0.0f;
        for (int i = 0; i < n; ++i) {
            // engr_dequant scalar is the decoder itself; build the reference from the same definition as fp8.hpp.
            const uint8_t b = src[i];
            const int mag = b & 127, e = mag >> 3, m = mag & 7;
            float v;
            if (mag == 127) v = std::nanf("");
            else if (e == 0) v = std::ldexp((float) m, -9);
            else v = std::ldexp(1.f + (float) m / 8.f, e - 7);
            if (b & 128) v = -v;
            dst[i] = scale_bits != nullptr ? v * s : v;
        }
    } else {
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
                dst[b * 32 + i] = d * (float) (int8_t) src[(std::size_t) b * 34 + 2 + (std::size_t) i];
        }
    }
}

bool same_bits(const float* a, const float* b, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        uint32_t x, y;
        std::memcpy(&x, a + i, 4);
        std::memcpy(&y, b + i, 4);
        if (x != y) return false;
    }
    return true;
}

uint64_t fnv1a(const void* data, size_t n) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; ++i) {
        h ^= p[i];
        h *= 1099511628211ull;
    }
    return h;
}

// In-memory decoder parity: all 256 F8 bytes through the provider's decoders vs the fp8.hpp LUT formula.
bool decoder_selfcheck(int head_dim) {
    std::uint8_t row[256];
    for (int i = 0; i < 256; ++i) row[i] = (uint8_t) i;
    std::vector<float> ref(256), got(256);
    const bool avx2 = engram_provider_avx2();
    for (int i = 0; i < 256; ++i) {
        const uint8_t b = row[i];
        const int mag = b & 127, e = mag >> 3, m = mag & 7;
        float v;
        if (mag == 127) v = std::nanf("");
        else if (e == 0) v = std::ldexp((float) m, -9);
        else v = std::ldexp(1.f + (float) m / 8.f, e - 7);
        if (b & 128) v = -v;
        ref[(size_t) i] = v;
    }
    engram_dequant_f8_e4m3_row(row, 256, got.data());
    // 0xFF is -NaN: compare all finite values bitwise and the NaN slots as NaN.
    for (int i = 0; i < 256; ++i) {
        if ((i & 127) == 127) {
            if (!std::isnan(got[(size_t) i])) return false;
        } else {
            uint32_t x, y;
            std::memcpy(&x, &ref[(size_t) i], 4);
            std::memcpy(&y, &got[(size_t) i], 4);
            if (x != y) return false;
        }
    }
    (void) head_dim;
    (void) avx2;
    return true;
}

bool provider_parity(EngramRowProvider& p, const Args& a, int fd, int sfd, bool has_scales) {
    const uint32_t row_bytes = a.format == "f8" ? (uint32_t) a.head_dim : (uint32_t) ((a.head_dim + 31) / 32) * 34;
    const EngramRowFormat fmt = a.format == "f8" ? EngramRowFormat::F8_E4M3 : EngramRowFormat::Q8_0;
    const int n = 64;
    std::vector<int64_t> ids((size_t) n);
    uint64_t s = 0xABCDEF1234567ull;
    for (int i = 0; i < n; ++i) ids[(size_t) i] = (int64_t) (splitmix(s) % a.rows);
    ids[0] = 0;
    ids[1] = (int64_t) (a.rows - 1);
    // Include an out-of-range id (should decode to zero).
    const int valid = n - 1;
    ids[(size_t) valid] = (int64_t) a.rows + 5;
    std::vector<float> got((size_t) n * (size_t) a.head_dim, 0.0f);
    std::string err;
    if (!p.gather(ids.data(), n, a.head_dim, got.data(), err)) {
        std::fprintf(stderr, "parity gather failed: %s\n", err.c_str());
        return false;
    }
    std::vector<uint8_t> raw((size_t) row_bytes);
    std::vector<uint16_t> sb(1);
    std::vector<float> ref((size_t) a.head_dim);
    bool ok = true;
    for (int i = 0; i < n; ++i) {
        const int64_t id = ids[(size_t) i];
        std::vector<float> want((size_t) a.head_dim, 0.0f);
        if (id >= 0 && (uint64_t) id < a.rows) {
            if (!pread_all(fd, raw.data(), row_bytes, a.offset + (uint64_t) id * row_bytes)) return false;
            const uint16_t* sp = nullptr;
            if (has_scales) {
                if (!pread_all(sfd, sb.data(), 2, a.scales_offset + (uint64_t) id * 2)) return false;
                sp = sb.data();
            }
            reference_decode(raw.data(), a.head_dim, fmt, sp, want.data());
        }
        if (!same_bits(want.data(), got.data() + (size_t) i * (size_t) a.head_dim, (size_t) a.head_dim)) {
            std::fprintf(stderr, "parity mismatch at row %d id=%lld\n", i, (long long) id);
            ok = false;
            break;
        }
    }
    if (ok) {
        const uint64_t h = fnv1a(got.data(), got.size() * sizeof(float));
        std::printf("parity %-6s: PASS (%d rows x %d values bitwise, format=%s scales=%d, fnv1a=%016llx)\n",
                    engram_provider_mode_name(p.mode()), n, a.head_dim, a.format.c_str(), (int) has_scales,
                    (unsigned long long) h);
    }
    return ok;
}


EngramProviderMode mode_of(const std::string& m) {
    if (m == "ram") return EngramProviderMode::Ram;
    if (m == "direct") return EngramProviderMode::Direct;
    return EngramProviderMode::Off;
}

std::string json_escape(const std::string& s) { return s; }

void write_json(const Args& a) {
    FILE* f = std::fopen(a.json_path.c_str(), "w");
    if (f == nullptr) return;
    std::fprintf(f, "{\n");
    std::fprintf(f, "  \"table\": \"%s\",\n", json_escape(a.table).c_str());
    std::fprintf(f, "  \"rows\": %llu,\n", (unsigned long long) a.rows);
    std::fprintf(f, "  \"format\": \"%s\",\n", a.format.c_str());
    std::fprintf(f, "  \"head_dim\": %d, \"columns\": %d, \"layers\": %d, \"threads\": %d,\n", a.head_dim, a.columns,
                 a.layers, a.threads);
    std::fprintf(f, "  \"scales\": \"%s\",\n", json_escape(a.scales).c_str());
    std::fprintf(f, "  \"parity\": \"%s\",\n", json_escape(g_parity_summary).c_str());
    std::fprintf(f, "  \"vram_free_before_open\": %llu, \"vram_free_after_open\": %llu,\n",
                 (unsigned long long) g_vram_before_open, (unsigned long long) g_vram_after_open);
    std::fprintf(f, "  \"fetch\": [\n");
    for (size_t i = 0; i < g_fetch.size(); ++i) {
        const FetchRow& r = g_fetch[i];
        std::fprintf(f,
                     "    {\"mode\": \"%s\", \"kind\": \"%s\", \"tokens\": %d, \"rows_per_layer\": %d, \"iters\": %d, "
                     "\"rows_total\": %llu, \"raw_bytes\": %llu, \"mean_ms\": %.6f, \"p50_ms\": %.6f, \"min_ms\": "
                     "%.6f, \"max_ms\": %.6f, \"unpack_ms\": %.6f, \"ready_ms\": [%.6f, %.6f, %.6f, %.6f], "
                     "\"requests\": %llu, \"cache_hits\": %llu, \"dedup_rows\": %llu, \"reads\": %llu, "
                     "\"read_bytes\": %llu, \"read_p50_us\": %.3f, \"read_p99_us\": %.3f}%s\n",
                     r.mode.c_str(), r.kind.c_str(), r.tokens, r.n_rows, r.iters, (unsigned long long) r.rows_total,
                     (unsigned long long) r.raw_bytes, r.mean_ms, r.p50_ms, r.min_ms, r.max_ms, r.unpack_ms,
                     r.ready_ms[0], r.ready_ms[1], r.ready_ms[2], r.ready_ms[3], (unsigned long long) r.requests,
                     (unsigned long long) r.cache_hits, (unsigned long long) r.dedup_rows,
                     (unsigned long long) r.reads, (unsigned long long) r.read_bytes, r.read_p50_us, r.read_p99_us,
                     i + 1 < g_fetch.size() ? "," : "");
    }
    std::fprintf(f, "  ],\n  \"overlap\": [\n");
    for (size_t i = 0; i < g_overlap.size(); ++i) {
        const OverlapRow& r = g_overlap[i];
        std::fprintf(f,
                     "    {\"mode\": \"%s\", \"kind\": \"%s\", \"tokens\": %d, \"iters\": %d, \"reps\": %d, "
                     "\"layer0_ms\": %.6f, \"exposed_ms\": %.6f, \"exposed_min_ms\": %.6f, \"host_ms\": %.6f, "
                     "\"ring_bytes\": %llu, \"copy_tail_ms\": %.6f, \"chunk_tokens\": %d, "
                     "\"ready_rel_ms\": [%.6f, %.6f, %.6f, %.6f]}%s\n",
                     r.mode.c_str(), r.kind.c_str(), r.tokens, r.iters, r.reps, r.l0_ms, r.exposed_ms,
                     r.exposed_min_ms, r.host_ms, (unsigned long long) r.ring_bytes, r.ring_copy_ms, r.chunk_tokens,
                     r.ready_rel_ms[0], r.ready_rel_ms[1], r.ready_rel_ms[2], r.ready_rel_ms[3],
                     i + 1 < g_overlap.size() ? "," : "");
    }
    std::fprintf(f, "  ]\n}\n");
    std::fclose(f);
}

} // namespace

int main(int argc, char** argv) {
    Args a = parse_args(argc, argv);
    if (a.table.empty()) {
        const std::string tag = a.format == "f8" ? "f8" : "q8";
        const double gib = (double) a.bytes / (1024.0 * 1024.0 * 1024.0);
        char buf[64];
        std::snprintf(buf, sizeof(buf), "engram_%s_%.0fgi.bin", tag.c_str(), gib);
        a.table = a.dir + "/" + buf;
    }
    if (a.format != "f8" && a.format != "q8") {
        std::fprintf(stderr, "--format must be f8 or q8\n");
        return 2;
    }
    const uint32_t row_bytes = a.format == "f8" ? (uint32_t) a.head_dim : (uint32_t) ((a.head_dim + 31) / 32) * 34;
    if (a.rows == 0) a.rows = a.bytes / row_bytes;
    if (a.scales.empty() && a.gen_scales) a.scales = a.table + ".scales.bf16";

    std::printf("engram_provider_bench: table=%s rows=%llu row_bytes=%u format=%s head_dim=%d columns=%d layers=%d\n",
                a.table.c_str(), (unsigned long long) a.rows, row_bytes, a.format.c_str(), a.head_dim, a.columns,
                a.layers);
    if (::mkdir(a.dir.c_str(), 0755) != 0 && errno != EEXIST) {
        // The directory may already exist; a missing parent is an error only if creation fails.
    }

    // Generate the synthetic table if requested.
    if (a.gen) {
        const uint64_t want = a.rows * (uint64_t) row_bytes;
        if (file_size(a.table) != want) {
            const double t0 = now_ms();
            std::printf("generating %llu rows x %u B = %.2f GiB at %s ...\n", (unsigned long long) a.rows,
                        row_bytes, (double) want / (1024.0 * 1024.0 * 1024.0), a.table.c_str());
            std::fflush(stdout);
            if (!gen_table(a.table, a.rows, row_bytes, a.format == "q8", want)) return 1;
            std::printf("generated in %.1f s\n", (now_ms() - t0) / 1e3);
        }
    }
    if (file_size(a.table) < a.offset + a.rows * (uint64_t) row_bytes) {
        std::fprintf(stderr, "table %s is missing or too small (need %llu bytes at offset %llu)\n", a.table.c_str(),
                     (unsigned long long) (a.rows * (uint64_t) row_bytes), (unsigned long long) a.offset);
        return 1;
    }
    bool has_scales = !a.scales.empty();
    if (has_scales && file_size(a.scales) < a.scales_offset + a.rows * 2) {
        if (a.gen_scales) {
            std::printf("generating %llu BF16 scales at %s ...\n", (unsigned long long) a.rows, a.scales.c_str());
            if (!gen_scales(a.scales, a.rows)) return 1;
        } else {
            std::fprintf(stderr, "scales file %s is too small\n", a.scales.c_str());
            return 1;
        }
    }

    const int fd = ::open(a.table.c_str(), O_RDONLY);
    if (fd < 0) {
        std::fprintf(stderr, "cannot open %s\n", a.table.c_str());
        return 1;
    }
    int sfd = -1;
    if (has_scales) {
        sfd = ::open(a.scales.c_str(), O_RDONLY);
        if (sfd < 0) {
            std::fprintf(stderr, "cannot open %s\n", a.scales.c_str());
            return 1;
        }
    }

    // CPU environment.
    std::printf("cpu: hw_threads=%u avx2=%d\n", std::thread::hardware_concurrency(), (int) engram_provider_avx2());

    // Decoder self-check in memory (all 256 F8 values).
    const bool self = decoder_selfcheck(a.head_dim);
    std::printf("decoder selfcheck (all 256 F8 values): %s\n", self ? "PASS" : "FAIL");
    if (!self) return 1;

    // GPU initialization.
    bool gpu_ok = false;
    Gpu gpu;
    cudaDeviceProp prop{};
    if (a.gpu) {
        CUDA_CHECK(cudaSetDevice(a.gpu_id));
        CUDA_CHECK(cudaGetDeviceProperties(&prop, a.gpu_id));
        const int max_tokens = *std::max_element(a.tokens.begin(), a.tokens.end());
        if (!gpu.init(max_tokens, a.hidden, a.ff)) return 1;
        gpu_ok = true;
        std::printf("gpu%d: %s, sm_%d%d, %.1f GiB total\n", a.gpu_id, prop.name, prop.major, prop.minor,
                    (double) prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0));
        // Print the bare layer-0 proxy cost for each M now (so the overlap runs can be read without guessing).
        for (int m : a.tokens) {
            const double one = measure_layer0_ms(gpu, m, 1);
            double reps_txt = 1;
            if (a.layer0_us > 0) reps_txt = std::max(1.0, std::round((a.layer0_us / 1000.0) / one));
            std::printf("layer0 proxy (dense FFN 3072->2x%d->3072, fp16 TC) M=%-5d: %.4f ms/pass%s\n", a.ff, m, one,
                        a.layer0_us > 0 ? (", reps for budget " + std::to_string((int) reps_txt)).c_str() : "");
        }
        std::fflush(stdout);
    }

    // Workloads (one per token count, plus a hot-id variant for Direct decode).
    struct WItem {
        int tokens;
        Workload w;
        std::string kind;
    };
    std::vector<WItem> works;
    for (int m : a.tokens) {
        int iters = m <= 1 ? 300 : (m <= 8 ? 100 : (m <= 64 ? 30 : 3));
        Workload w = make_workload(a, m, iters, false, 0.0, 42 + (uint64_t) m);
        works.push_back(WItem{m, std::move(w), "fresh"});
    }

    std::vector<std::string> parity_lines;

    for (const std::string& mname : a.modes) {
        const EngramProviderMode mode = mode_of(mname);
        if (mode == EngramProviderMode::Off) {
            std::fprintf(stderr, "unknown mode %s\n", mname.c_str());
            return 2;
        }
        EngramTableFile tf;
        tf.path = a.table;
        tf.offset = a.offset;
        tf.row_base = 0;
        tf.n_rows = a.rows;
        tf.row_bytes = row_bytes;
        tf.format = a.format == "f8" ? EngramRowFormat::F8_E4M3 : EngramRowFormat::Q8_0;
        if (has_scales) {
            tf.scales_path = a.scales;
            tf.scales_offset = a.scales_offset;
        }
        EngramProviderOptions opt;
        opt.mode = mode;
        opt.threads = a.threads;
        opt.cache_rows = a.cache_rows;
        opt.max_inflight = a.max_inflight;
        opt.lock = a.lock;
        opt.prefetch = a.prefetch;

        size_t vram_before = 0, vram_after = 0;
        if (gpu_ok) {
            size_t total = 0;
            CUDA_CHECK(cudaMemGetInfo(&vram_before, &total));
            CUDA_CHECK(cudaDeviceSynchronize());
        }
        EngramRowProvider p;
        std::string err;
        const double topen = now_ms();
        if (!p.open({tf}, a.head_dim, opt, err)) {
            std::fprintf(stderr, "provider open failed (%s): %s\n", mname.c_str(), err.c_str());
            return 1;
        }
        const double open_ms = now_ms() - topen;
        if (gpu_ok) {
            size_t total = 0;
            CUDA_CHECK(cudaMemGetInfo(&vram_after, &total));
        }
        std::printf("provider mode=%s open=%.1f ms, VRAM free before=%zu after=%zu (delta=%lld bytes)\n", mname.c_str(),
                    open_ms, vram_before, vram_after, (long long) vram_before - (long long) vram_after);
        if (mname == "ram") {
            g_vram_before_open = vram_before;
            g_vram_after_open = vram_after;
        }
        if (!provider_parity(p, a, fd, sfd, has_scales)) return 1;

        // Fetch-only runs (fresh ids each iteration).
        for (const WItem& wi : works) {
            HostBufs out;
            const size_t floats_per_layer = (size_t) wi.w.n_rows * (size_t) a.head_dim;
            if (!out.alloc(a.layers, floats_per_layer, gpu_ok)) {
                std::fprintf(stderr, "host buffer allocation failed\n");
                return 1;
            }
            FetchRow fr = run_fetch(p, a, wi.w, mname, wi.kind, out);
            g_fetch.push_back(fr);

            // Hot-id variant: same ids every iteration; only for decode-sized batches and Direct mode (the cache
            // is a Direct-mode feature; Ram mode already holds the table in memory, so repetition changes little).
            if (mode == EngramProviderMode::Direct && wi.w.tokens <= 8 && a.hot_frac > 0) {
                const int hot_iters = 200;
                Workload hot = make_workload(a, wi.w.tokens, hot_iters, true, a.hot_frac, 900 + (uint64_t) wi.w.tokens);
                // Warm the row cache with a few passes, then measure.
                for (int wm = 0; wm < 4; ++wm) {
                    std::vector<EngramRowProvider::Ticket> tk2((size_t) a.layers);
                    for (int l = 0; l < a.layers; ++l)
                        tk2[(size_t) l] = p.issue(hot.layer_ids(0, l), hot.n_rows, a.head_dim, out.p[(size_t) l]);
                    for (int l = 0; l < a.layers; ++l) {
                        std::string e2;
                        if (!p.collect(tk2[(size_t) l], e2)) return 1;
                    }
                }
                FetchRow hr = run_fetch(p, a, hot, mname, "hot", out);
                g_fetch.push_back(hr);
            }
            out.free_all();
        }

        // GPU overlap runs.
        if (gpu_ok) {
            for (const WItem& wi : works) {
                const int M = wi.w.tokens;
                const int ov_iters = M <= 1 ? 30 : (M <= 8 ? 20 : 2);
                // Large prefills run as the double-buffered chunked pipeline: a single ring for M=32768 would
                // be 768 MiB and its 104 ms (Ram) / 8.6 s (Direct) fetch would all be exposed.
                if (a.chunk_tokens > 0 && M > a.chunk_tokens && a.proxy_blocks > 0) {
                    OverlapRow rc = run_overlap_chunked(p, a, wi.w, gpu, mname, "chunked", ov_iters,
                                                        a.chunk_tokens);
                    g_overlap.push_back(rc);
                    continue;
                }
                HostBufs out;
                const size_t floats_per_layer = (size_t) wi.w.n_rows * (size_t) a.head_dim;
                if (!out.alloc(a.layers, floats_per_layer, true)) {
                    std::fprintf(stderr, "pinned host buffer allocation failed\n");
                    return 1;
                }
                // Bare GEMM pass (reps = 1).
                OverlapRow r1 = run_overlap(p, a, wi.w, out, gpu, mname, "proxy", 1, ov_iters);
                g_overlap.push_back(r1);
                // Stretched layer-0 budget (e.g. 440 us per decode layer).
                if (a.layer0_us > 0 && M <= 8) {
                    const double one = measure_layer0_ms(gpu, M, 1);
                    int reps = (int) std::llround((a.layer0_us / 1000.0) / std::max(one, 1e-6));
                    if (reps < 1) reps = 1;
                    if (reps > 400) reps = 400;
                    OverlapRow r2 = run_overlap(p, a, wi.w, out, gpu, mname, "budget", reps, ov_iters);
                    g_overlap.push_back(r2);
                }
                out.free_all();
            }
        }
        p.close();
    }

    if (!a.json_path.empty()) {
        write_json(a);
        std::printf("json: %s\n", a.json_path.c_str());
    }
    ::close(fd);
    if (sfd >= 0) ::close(sfd);
    if (gpu_ok) gpu.free_all();
    return 0;
}
