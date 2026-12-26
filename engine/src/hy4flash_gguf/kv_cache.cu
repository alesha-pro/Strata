// src/hy4flash_gguf/kv_cache.cu - latent KV cache with SWA circular ring buffers and tiered paged DSA KV.
#include "strata/hy4flash_gguf/kv_cache.hpp"
#include "strata/kernels/tree_rows.cuh"
#include "strata/hy4flash_gguf/geometry.hpp"
#include "peer_team.hpp"

#include "strata/kernels/pdl.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string>

#if defined(__HIP_PLATFORM_AMD__) || defined(STRATA_USE_HIP)
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#else
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#endif

namespace strata::hy4_flash {

namespace {

int next_pow2(int v) {
    int p = 1;
    while (p < v && p < (1 << 29)) p <<= 1;
    return p;
}

void free_all(KvCache& c) {
    for (void* p : c.kv_cmpr)
        if (p) cudaFree(p);
    for (void* p : c.k_pe)
        if (p) cudaFree(p);
    for (void* p : c.dsa_prefix_cmpr)
        if (p) cudaFree(p);
    for (void* p : c.dsa_prefix_pe)
        if (p) cudaFree(p);
    for (void* p : c.host_kv_cmpr)
        if (p) cudaFreeHost(p);
    for (void* p : c.host_k_pe)
        if (p) cudaFreeHost(p);
    if (c.dsa_gather_cmpr) cudaFree(c.dsa_gather_cmpr);
    if (c.dsa_gather_pe) cudaFree(c.dsa_gather_pe);
    if (c.dsa_gather_sel) cudaFree(c.dsa_gather_sel);
    c.kv_cmpr.clear();
    c.k_pe.clear();
    c.block_cap.clear();
    c.block_kind.clear();
    c.dsa_prefix_cmpr.clear();
    c.dsa_prefix_pe.clear();
    c.host_kv_cmpr.clear();
    c.host_k_pe.clear();
    c.dev_host_kv_cmpr.clear();
    c.dev_host_k_pe.clear();
    c.dsa_gather_cmpr = nullptr;
    c.dsa_gather_pe = nullptr;
    c.dsa_gather_sel = nullptr;
    c.dsa_gather_max_rows = 0;
}

}  // namespace

KvCache::~KvCache() { free_all(*this); }

std::size_t kv_cache_bytes(int n_blocks, int kv_lora, int n_rot, int max_tokens, int format) {
    if (n_blocks <= 0 || max_tokens <= 0) return 0;
    return (std::size_t) n_blocks * (std::size_t) max_tokens *
           (kv_cache_lat_row_bytes(kv_lora, format) + kv_cache_pe_row_bytes(n_rot, format));
}

std::size_t kv_cache_vram_bytes(const KvCache& c) {
    if (c.n_blocks <= 0) return 0;
    const int fmt = kv_format(c);
    const std::size_t row = kv_cache_lat_row_bytes(c.kv_lora, fmt) + kv_cache_pe_row_bytes(c.n_rot, fmt);
    std::size_t total = 0;
    for (int b = 0; b < c.n_blocks; ++b) {
        total += (std::size_t) c.cap_of(b) * row;
        if (c.is_dsa_tiered(b)) total += (std::size_t) c.dsa_prefix_slots * row;
    }
    if (c.dsa_gather_max_rows > 0) {
        total += (std::size_t) c.dsa_gather_max_rows * (row + sizeof(int32_t));
    }
    return total;
}

std::size_t kv_cache_host_bytes(const KvCache& c) {
    if (c.n_blocks <= 0) return 0;
    const int fmt = kv_format(c);
    const std::size_t row = kv_cache_lat_row_bytes(c.kv_lora, fmt) + kv_cache_pe_row_bytes(c.n_rot, fmt);
    std::size_t total = 0;
    for (int b = 0; b < c.n_blocks; ++b) {
        if (c.is_dsa_tiered(b)) total += (std::size_t) c.max_tokens * row;
    }
    return total;
}

/// Select latent storage with STRATA_HY4_FLASH_KV.
int kv_cache_format_default() {
    static const int format = [] {
        if (const char* v = std::getenv("STRATA_HY4_FLASH_KV")) {
            const std::string f(v);
            if (f == "q8_0" || f == "q8" || f == "Q8_0") return (int) kKvQ8;
            if (f == "f16" || f == "fp16" || f == "F16") return (int) kKvF16;
            if (f == "f32" || f == "fp32" || f == "F32") return (int) kKvF32;
            std::fprintf(stderr, "hy4_flash: STRATA_HY4_FLASH_KV=%s is not q8_0, f16 or f32; using f16\n", v);
            return (int) kKvF16;
        }
        const char* v = std::getenv("STRATA_HY4_FLASH_KV_F32");
        if (v != nullptr && std::atoi(v) != 0) return (int) kKvF32;
        return (int) kKvF16;
    }();
    return format;
}

bool kv_cache_swa_ring_default() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_HY4_FLASH_SWA_RING");
        return v == nullptr || std::atoi(v) != 0;
    }();
    return on;
}

bool kv_cache_dsa_tiered_default() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_HY4_FLASH_DSA_TIERED");
        return v != nullptr && std::atoi(v) != 0;
    }();
    return on;
}

int kv_cache_swa_ring_cap(int sliding_window, int prefill_chunk, int max_tokens) {
    if (sliding_window <= 0 || max_tokens <= 0) return max_tokens;
    // Must hold: sliding_window + max single-call prefill chunk + spec verify window + tile pad.
    const int min_need = sliding_window + std::max(prefill_chunk, 2048) + 64;
    const int cap = next_pow2(min_need);
    return cap < max_tokens ? cap : max_tokens;
}

bool kv_cache_init(KvCache& c, int n_blocks, int kv_lora, int n_rot, int max_tokens, std::string& err) {
    return kv_cache_init(c, n_blocks, kv_lora, n_rot, max_tokens, kv_cache_format_default(), err);
}

bool kv_cache_init(KvCache& c, int n_blocks, int kv_lora, int n_rot, int max_tokens, int format,
                   std::string& err) {
    if (n_blocks <= 0 || kv_lora <= 0 || n_rot <= 0 || max_tokens <= 0) {
        err = "kv_cache_init: positive extents";
        return false;
    }
    free_all(c);
    c.n_blocks = n_blocks;
    c.kv_lora = kv_lora;
    c.n_rot = n_rot;
    c.max_tokens = max_tokens;
    c.len = 0;
    c.q8 = format == kKvQ8;
    if (c.q8 && kv_lora % 32 != 0) {
        err = "kv_cache_init: a Q8_0 latent needs kv_lora divisible by 32, not " + std::to_string(kv_lora);
        return false;
    }
    c.fp16 = format != kKvF32;
    c.swa_window = 0;
    c.swa_ring_cap = 0;
    c.dsa_prefix_slots = 0;
    c.dsa_recent_slots = 0;
    c.block_cap.assign((std::size_t) n_blocks, max_tokens);
    c.block_kind.assign((std::size_t) n_blocks, (uint8_t) KvBlockKind::LinearVram);

    const std::size_t lat = kv_cache_lat_row_bytes(kv_lora, format) * (std::size_t) max_tokens;
    const std::size_t pe = kv_cache_pe_row_bytes(n_rot, format) * (std::size_t) max_tokens;
    c.kv_cmpr.assign((std::size_t) n_blocks, nullptr);
    c.k_pe.assign((std::size_t) n_blocks, nullptr);
    for (int b = 0; b < n_blocks; ++b) {
        if (cudaMalloc(&c.kv_cmpr[(std::size_t) b], lat) != cudaSuccess ||
            cudaMalloc(&c.k_pe[(std::size_t) b], pe) != cudaSuccess) {
            err = "kv_cache_init: no room for " +
                  std::to_string(kv_cache_bytes(n_blocks, kv_lora, n_rot, max_tokens, format) >> 20) +
                  " MiB of cache";
            free_all(c);
            return false;
        }
        cudaMemset(c.kv_cmpr[(std::size_t) b], 0, lat);
        cudaMemset(c.k_pe[(std::size_t) b], 0, pe);
    }
    // The launcher looks for this string in the binary to know the build has the Q8_0 cache.
    if (c.q8) std::fprintf(stderr, "HY4_FLASH_KV_Q8 enabled: %d blocks x %d positions\n", n_blocks, max_tokens);
    return true;
}

static bool init_hybrid_layers(KvCache& c, const std::vector<bool>& is_sliding, int sliding_window,
                          int kv_lora, int n_rot, int max_tokens, int prefill_chunk, int format,
                          std::string& err, int force_swa_ring, int force_dsa_tiered,
                          int dsa_vram_pages_override, int resident_dsa) {
    const int n_blocks = (int) is_sliding.size();
    if (n_blocks <= 0 || kv_lora <= 0 || n_rot <= 0 || max_tokens <= 0) {
        err = "kv_cache_init_hybrid: positive extents";
        return false;
    }
    if (format == kKvQ8 && kv_lora % 32 != 0) {
        err = "kv_cache_init_hybrid: Q8_0 latent needs kv_lora divisible by 32";
        return false;
    }

    const bool swa_ring_on = force_swa_ring >= 0 ? (force_swa_ring != 0) : kv_cache_swa_ring_default();
    const bool dsa_tiered_on = force_dsa_tiered >= 0 ? (force_dsa_tiered != 0) : kv_cache_dsa_tiered_default();
    const int ring_cap = (swa_ring_on && sliding_window > 0)
                             ? kv_cache_swa_ring_cap(sliding_window, prefill_chunk, max_tokens)
                             : max_tokens;
    const bool use_swa_ring = swa_ring_on && sliding_window > 0 && ring_cap < max_tokens;

    int dsa_pages = dsa_vram_pages_override > 0 ? dsa_vram_pages_override : 512;
    if (dsa_vram_pages_override <= 0) {
        if (const char* v = std::getenv("STRATA_HY4_FLASH_DSA_VRAM_PAGES")) {
            const int p = std::atoi(v);
            if (p >= 64) dsa_pages = p;
        }
    }
    const int recent_slots = next_pow2(dsa_pages * KvCache::kDsaPageTokens);
    const bool use_dsa_tiered = dsa_tiered_on && recent_slots < max_tokens;
    const int prefix_slots = use_dsa_tiered ? std::min(4096, recent_slots / 4) : 0;

    if (!use_swa_ring && !use_dsa_tiered) {
        return kv_cache_init(c, n_blocks, kv_lora, n_rot, max_tokens, format, err);
    }

    free_all(c);
    c.n_blocks = n_blocks;
    c.kv_lora = kv_lora;
    c.n_rot = n_rot;
    c.max_tokens = max_tokens;
    c.len = 0;
    c.q8 = format == kKvQ8;
    c.fp16 = format != kKvF32;
    c.swa_window = sliding_window;
    c.swa_ring_cap = use_swa_ring ? ring_cap : 0;
    c.dsa_prefix_slots = prefix_slots;
    c.dsa_recent_slots = use_dsa_tiered ? recent_slots : 0;

    c.kv_cmpr.assign((std::size_t) n_blocks, nullptr);
    c.k_pe.assign((std::size_t) n_blocks, nullptr);
    c.block_cap.assign((std::size_t) n_blocks, max_tokens);
    c.block_kind.assign((std::size_t) n_blocks, (uint8_t) KvBlockKind::LinearVram);
    if (use_dsa_tiered) {
        c.dsa_prefix_cmpr.assign((std::size_t) n_blocks, nullptr);
        c.dsa_prefix_pe.assign((std::size_t) n_blocks, nullptr);
        c.host_kv_cmpr.assign((std::size_t) n_blocks, nullptr);
        c.host_k_pe.assign((std::size_t) n_blocks, nullptr);
        c.dev_host_kv_cmpr.assign((std::size_t) n_blocks, nullptr);
        c.dev_host_k_pe.assign((std::size_t) n_blocks, nullptr);
    }

    const std::size_t lat_row = kv_cache_lat_row_bytes(kv_lora, format);
    const std::size_t pe_row = kv_cache_pe_row_bytes(n_rot, format);
    int n_swa_ring = 0, n_dsa_tiered = 0, n_dsa_vram = 0;

    for (int b = 0; b < n_blocks; ++b) {
        if (is_sliding[(std::size_t) b] && use_swa_ring) {
            c.block_kind[(std::size_t) b] = (uint8_t) KvBlockKind::SwaRingVram;
            c.block_cap[(std::size_t) b] = ring_cap;
            const std::size_t lat_b = lat_row * (std::size_t) ring_cap;
            const std::size_t pe_b = pe_row * (std::size_t) ring_cap;
            if (cudaMalloc(&c.kv_cmpr[(std::size_t) b], lat_b) != cudaSuccess ||
                cudaMalloc(&c.k_pe[(std::size_t) b], pe_b) != cudaSuccess) {
                err = "kv_cache_init_hybrid: VRAM alloc failed for SWA ring block " + std::to_string(b);
                free_all(c);
                return false;
            }
            cudaMemset(c.kv_cmpr[(std::size_t) b], 0, lat_b);
            cudaMemset(c.k_pe[(std::size_t) b], 0, pe_b);
            ++n_swa_ring;
        } else if (!is_sliding[(std::size_t) b] && use_dsa_tiered && n_dsa_vram >= resident_dsa) {
            c.block_kind[(std::size_t) b] = (uint8_t) KvBlockKind::DsaTiered;
            c.block_cap[(std::size_t) b] = recent_slots;
            const std::size_t rec_lat = lat_row * (std::size_t) recent_slots;
            const std::size_t rec_pe = pe_row * (std::size_t) recent_slots;
            const std::size_t pre_lat = lat_row * (std::size_t) prefix_slots;
            const std::size_t pre_pe = pe_row * (std::size_t) prefix_slots;
            const std::size_t full_lat = lat_row * (std::size_t) max_tokens;
            const std::size_t full_pe = pe_row * (std::size_t) max_tokens;
            if (cudaMalloc(&c.kv_cmpr[(std::size_t) b], rec_lat) != cudaSuccess ||
                cudaMalloc(&c.k_pe[(std::size_t) b], rec_pe) != cudaSuccess ||
                (prefix_slots > 0 && (cudaMalloc(&c.dsa_prefix_cmpr[(std::size_t) b], pre_lat) != cudaSuccess ||
                                      cudaMalloc(&c.dsa_prefix_pe[(std::size_t) b], pre_pe) != cudaSuccess))) {
                err = "kv_cache_init_hybrid: VRAM alloc failed for tiered DSA block " + std::to_string(b);
                free_all(c);
                return false;
            }
            cudaMemset(c.kv_cmpr[(std::size_t) b], 0, rec_lat);
            cudaMemset(c.k_pe[(std::size_t) b], 0, rec_pe);
            if (prefix_slots > 0) {
                cudaMemset(c.dsa_prefix_cmpr[(std::size_t) b], 0, pre_lat);
                cudaMemset(c.dsa_prefix_pe[(std::size_t) b], 0, pre_pe);
            }
            if (cudaHostAlloc(&c.host_kv_cmpr[(std::size_t) b], full_lat, cudaHostAllocMapped) != cudaSuccess ||
                cudaHostAlloc(&c.host_k_pe[(std::size_t) b], full_pe, cudaHostAllocMapped) != cudaSuccess ||
                cudaHostGetDevicePointer(&c.dev_host_kv_cmpr[(std::size_t) b], c.host_kv_cmpr[(std::size_t) b], 0) !=
                    cudaSuccess ||
                cudaHostGetDevicePointer(&c.dev_host_k_pe[(std::size_t) b], c.host_k_pe[(std::size_t) b], 0) !=
                    cudaSuccess) {
                err = "kv_cache_init_hybrid: pinned host alloc failed for tiered DSA block " + std::to_string(b);
                free_all(c);
                return false;
            }
            ++n_dsa_tiered;
        } else {
            c.block_kind[(std::size_t) b] = (uint8_t) KvBlockKind::LinearVram;
            c.block_cap[(std::size_t) b] = max_tokens;
            const std::size_t lat_b = lat_row * (std::size_t) max_tokens;
            const std::size_t pe_b = pe_row * (std::size_t) max_tokens;
            if (cudaMalloc(&c.kv_cmpr[(std::size_t) b], lat_b) != cudaSuccess ||
                cudaMalloc(&c.k_pe[(std::size_t) b], pe_b) != cudaSuccess) {
                err = "kv_cache_init_hybrid: VRAM alloc failed for linear block " + std::to_string(b);
                free_all(c);
                return false;
            }
            cudaMemset(c.kv_cmpr[(std::size_t) b], 0, lat_b);
            cudaMemset(c.k_pe[(std::size_t) b], 0, pe_b);
            ++n_dsa_vram;
        }
    }

    if (n_dsa_tiered > 0) {
        // Shared staging buffer for up to 16 verify tokens x (2048 + 4) selected rows = 32,832 rows (~21 MiB Q8_0).
        const int gather_rows = 16 * 2052;
        c.dsa_gather_max_rows = gather_rows;
        if (cudaMalloc(&c.dsa_gather_cmpr, (std::size_t) gather_rows * lat_row) != cudaSuccess ||
            cudaMalloc(&c.dsa_gather_pe, (std::size_t) gather_rows * pe_row) != cudaSuccess ||
            cudaMalloc(&c.dsa_gather_sel, (std::size_t) gather_rows * sizeof(int32_t)) != cudaSuccess) {
            err = "kv_cache_init_hybrid: VRAM alloc failed for tiered DSA gather staging";
            free_all(c);
            return false;
        }
    }

    if (c.q8) std::fprintf(stderr, "HY4_FLASH_KV_Q8 enabled: %d blocks x %d positions\n", n_blocks, max_tokens);
    std::fprintf(stderr,
                 "HY4_FLASH_KV_HYBRID: max_ctx=%d swa_ring=%d(cap=%d,W=%d) dsa_vram=%d dsa_tiered=%d"
                 "(recent=%d,prefix=%d) vram=%.1f MiB host=%.1f MiB\n",
                 max_tokens, n_swa_ring, ring_cap, sliding_window, n_dsa_vram, n_dsa_tiered, recent_slots,
                 prefix_slots, (double) kv_cache_vram_bytes(c) / (1024.0 * 1024.0),
                 (double) kv_cache_host_bytes(c) / (1024.0 * 1024.0));
    return true;
}

bool kv_cache_init_hybrid(KvCache& c, const std::vector<bool>& is_sliding, int sliding_window,
                          int kv_lora, int n_rot, int max_tokens, int prefill_chunk, int format,
                          std::string& err, int force_swa_ring, int force_dsa_tiered,
                          int dsa_vram_pages_override) {
    return init_hybrid_layers(c,is_sliding,sliding_window,kv_lora,n_rot,max_tokens,prefill_chunk,
                              format,err,force_swa_ring,force_dsa_tiered,dsa_vram_pages_override,0);
}

bool peer::plan_cache(KvCache& c, size_t workspace, size_t dense, std::string& err) {
    // The primary owns the cache. Peer attention replicas have independent
    // admission and must never force the primary onto mapped host memory.
    const auto* policy = std::getenv("STRATA_HY4_FLASH_DSA_TIERED");
    if (c.len || !c.q8 || !c.swa_ring_cap || c.dsa_recent_slots ||
        (policy && std::string(policy) != "auto")) return true;
    size_t free, total;
    if (cudaMemGetInfo(&free,&total) != cudaSuccess) {
        err = "EP cache budget unavailable";
        return false;
    }
    const size_t allocated = kv_cache_vram_bytes(c);
    const size_t room = free+allocated - std::min(free+allocated,workspace+dense);
    constexpr size_t margin = 384ull<<20;
    std::fprintf(stderr,"HY4_FLASH_EP_KV free=%zu reserved=%zu dense=%zu work=%zu room=%zu\n",
                 free,allocated,dense,workspace,room);
    // Default and explicit 0 retain the original all-VRAM layout. With
    // auto, allow partial staging only on a tight primary. Account for the
    // existing allocation once, never charge a second copy of the KV.
    if (!policy || room >= allocated + margin) return true;
    const int pages = std::max(64, std::min(512,c.max_tokens/(2*KvCache::kDsaPageTokens)));
    const int recent = next_pow2(pages*KvCache::kDsaPageTokens);
    const int prefix = std::min(4096,recent/4);
    if (recent+prefix >= c.max_tokens) return true;
    std::vector<bool> swa(c.n_blocks);
    int count = 0;
    for (int b=0; b<c.n_blocks; ++b) {
        swa[b] = c.is_swa_ring(b);
        if (!swa[b]) ++count;
    }
    const size_t row = kv_cache_lat_row_bytes(c.kv_lora,kKvQ8)+kv_cache_pe_row_bytes(c.n_rot,kKvQ8);
    const size_t saved = (c.max_tokens-recent-prefix)*row;
    const size_t gather = 16ull*2052*(row+sizeof(int32_t));
    // The first tiered layer also needs one full staging image,
    // reused across all sparse layers of an expert-major prompt.
    const size_t stage = size_t(c.max_tokens)*row;
    const size_t need = allocated+margin+gather+stage-room;
    const int host = int(std::min<size_t>(count,(need+saved-1)/saved));
    if (!host) return true;
    // Recreate only an empty, previously linear image. Retain the same
    // power-of-two ring capacity the caller reserved for this geometry.
    const int chunk = c.swa_ring_cap-c.swa_window-64;
    return init_hybrid_layers(c,swa,c.swa_window,c.kv_lora,c.n_rot,c.max_tokens,chunk,
                              kKvQ8,err,1,1,pages,count-host);
}

bool kv_cache_init(KvCache& c, const Geometry& g, int max_tokens, int prefill_chunk, std::string& err) {
    const int n_blocks = (int) g.layers.size() - g.n_mtp_blocks;
    std::vector<bool> is_sliding((std::size_t) n_blocks, false);
    for (int b = 0; b < n_blocks; ++b)
        is_sliding[(std::size_t) b] = (g.layers[(std::size_t) b].attention == Attention::Sliding);
    return kv_cache_init_hybrid(c, is_sliding, g.sliding_window, g.kv_lora_rank, g.rope_dim, max_tokens,
                                prefill_chunk, kv_cache_format_default(), err);
}

namespace {

using strata::kernels::launch_pdl;
using strata::kernels::pdl_trigger;
using strata::kernels::pdl_wait;

/// Read the KV destination offset on device (or host) and support optional power-of-2 ring wrap.
template <class T>
__global__ void append_pair_ring_k(T* d1_, const float* s1_, int w1,
                                   T* d2_, const float* s2_, int w2, int n_tok,
                                   const int32_t* d_at_, int h_at, int ring_mask) {
    T* STRATA_PDL_RESTRICT d1 = d1_;
    const float* STRATA_PDL_RESTRICT s1 = s1_;
    T* STRATA_PDL_RESTRICT d2 = d2_;
    const float* STRATA_PDL_RESTRICT s2 = s2_;
    const int32_t* STRATA_PDL_RESTRICT d_at = d_at_;
    pdl_trigger();
    pdl_wait();
    const long long n1 = (long long) w1 * n_tok, n2 = (long long) w2 * n_tok;
    const long long pos = d_at != nullptr ? (long long) *d_at : (long long) h_at;
    for (long long x = blockIdx.x * (long long) blockDim.x + threadIdx.x; x < n1 + n2;
         x += (long long) gridDim.x * blockDim.x) {
        if (x < n1) {
            const long long t = x / w1, d = x % w1;
            const long long slot = ring_mask > 0 ? ((pos + t) & ring_mask) : (pos + t);
            d1[slot * w1 + d] = (T) s1[x];
        } else {
            const long long y = x - n1;
            const long long t = y / w2, d = y % w2;
            const long long slot = ring_mask > 0 ? ((pos + t) & ring_mask) : (pos + t);
            d2[slot * w2 + d] = (T) s2[y];
        }
    }
}

/// Quantize 32 latent values per warp and store the scale in FP16.
__device__ __forceinline__ void q8_group_vals(const float* src, int grp, int lane, int8_t& q_out, __half& dh_out) {
    const float x = src[grp * 32 + lane];
    float amax = fabsf(x);
#pragma unroll
    for (int m = 16; m; m >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, m, 32));
    const __half dh = __float2half_rn(amax / 127.0f);
    const float d = __half2float(dh);
    const int q = d > 0.f ? max(-127, min(127, __float2int_rn(x / d))) : 0;
    q_out = (int8_t) q;
    dh_out = dh;
}

__device__ __forceinline__ void q8_group(unsigned char* row, const float* src, int kv_lora, int grp,
                                         int lane) {
    int8_t q;
    __half dh;
    q8_group_vals(src, grp, lane, q, dh);
    reinterpret_cast<int8_t*>(row)[grp * 32 + lane] = q;
    if (lane == 0) reinterpret_cast<__half*>(row + kv_lora)[grp] = dh;
}

/// The Q8_0 form with optional power-of-2 ring wrap (`ring_mask > 0`).
__global__ void append_q8_pair_ring_k(unsigned char* d1_, const float* s1_, int kv_lora, __half* d2_,
                                      const float* s2_, int n_rot, int n_tok, const int32_t* d_at_, int h_at,
                                      int ring_mask) {
    unsigned char* STRATA_PDL_RESTRICT d1 = d1_;
    const float* STRATA_PDL_RESTRICT s1 = s1_;
    __half* STRATA_PDL_RESTRICT d2 = d2_;
    const float* STRATA_PDL_RESTRICT s2 = s2_;
    const int32_t* STRATA_PDL_RESTRICT d_at = d_at_;
    pdl_trigger();
    pdl_wait();
    const long long pos = d_at != nullptr ? (long long) *d_at : (long long) h_at;
    const int groups = kv_lora / 32;
    const std::size_t row_bytes = (std::size_t) kv_lora + (std::size_t) kv_lora / 16;
    const long long n_q = (long long) groups * n_tok;
    const long long n_pe = ((long long) n_rot * n_tok + 31) / 32;
    const int lane = (int) (threadIdx.x & 31);
    const long long warps = (long long) gridDim.x * (blockDim.x / 32);
    for (long long w = (long long) blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32; w < n_q + n_pe;
         w += warps) {
        if (w < n_q) {
            const int t = (int) (w / groups), grp = (int) (w % groups);
            const long long slot = ring_mask > 0 ? ((pos + t) & ring_mask) : (pos + t);
            q8_group(d1 + (std::size_t) slot * row_bytes, s1 + (long long) t * kv_lora, kv_lora, grp, lane);
        } else {
            const long long x = (w - n_q) * 32 + lane;
            if (x < (long long) n_rot * n_tok) {
                const long long t = x / n_rot, d = x % n_rot;
                const long long slot = ring_mask > 0 ? ((pos + t) & ring_mask) : (pos + t);
                d2[slot * n_rot + d] = __float2half_rn(s2[x]);
            }
        }
    }
}

/// Tiered DSA append (Q8_0): quantize once, write to VRAM recent ring + optional VRAM prefix + pinned DDR4 host backing.
__global__ void append_q8_tiered_k(unsigned char* vram_rec, __half* vram_rec_pe, int recent_mask,
                                   unsigned char* vram_pre, __half* vram_pre_pe, int prefix_slots,
                                   unsigned char* host_lat, __half* host_pe,
                                   const float* s1, int kv_lora, const float* s2, int n_rot, int n_tok,
                                   const int32_t* d_at, int h_at) {
    const long long pos = d_at != nullptr ? (long long) *d_at : (long long) h_at;
    const int groups = kv_lora / 32;
    const std::size_t row_bytes = (std::size_t) kv_lora + (std::size_t) kv_lora / 16;
    const long long n_q = (long long) groups * n_tok;
    const long long n_pe = ((long long) n_rot * n_tok + 31) / 32;
    const int lane = (int) (threadIdx.x & 31);
    const long long warps = (long long) gridDim.x * (blockDim.x / 32);
    for (long long w = (long long) blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32; w < n_q + n_pe;
         w += warps) {
        if (w < n_q) {
            const int t = (int) (w / groups), grp = (int) (w % groups);
            const long long p = pos + t;
            const long long rslot = p & recent_mask;
            int8_t q;
            __half dh;
            q8_group_vals(s1 + (long long) t * kv_lora, grp, lane, q, dh);
            // 1) VRAM recent ring
            unsigned char* dr = vram_rec + (std::size_t) rslot * row_bytes;
            reinterpret_cast<int8_t*>(dr)[grp * 32 + lane] = q;
            if (lane == 0) reinterpret_cast<__half*>(dr + kv_lora)[grp] = dh;
            // 2) VRAM pinned prefix (system prompt / BOS)
            if (p < prefix_slots && vram_pre != nullptr) {
                unsigned char* dp = vram_pre + (std::size_t) p * row_bytes;
                reinterpret_cast<int8_t*>(dp)[grp * 32 + lane] = q;
                if (lane == 0) reinterpret_cast<__half*>(dp + kv_lora)[grp] = dh;
            }
            // 3) Pinned mapped DDR4 backing store
            unsigned char* dh_dst = host_lat + (std::size_t) p * row_bytes;
            reinterpret_cast<int8_t*>(dh_dst)[grp * 32 + lane] = q;
            if (lane == 0) reinterpret_cast<__half*>(dh_dst + kv_lora)[grp] = dh;
        } else {
            const long long x = (w - n_q) * 32 + lane;
            if (x < (long long) n_rot * n_tok) {
                const long long t = x / n_rot, d = x % n_rot;
                const long long p = pos + t;
                const long long rslot = p & recent_mask;
                const __half h = __float2half_rn(s2[x]);
                vram_rec_pe[rslot * n_rot + d] = h;
                if (p < prefix_slots && vram_pre_pe != nullptr) vram_pre_pe[p * n_rot + d] = h;
                host_pe[p * n_rot + d] = h;
            }
        }
    }
}

/// Tiered DSA append (F16 / F32).
template <class T>
__global__ void append_pair_tiered_k(T* vram_rec, T* vram_rec_pe, int recent_mask,
                                     T* vram_pre, T* vram_pre_pe, int prefix_slots,
                                     T* host_lat, T* host_pe,
                                     const float* s1, int w1, const float* s2, int w2, int n_tok,
                                     const int32_t* d_at, int h_at) {
    const long long pos = d_at != nullptr ? (long long) *d_at : (long long) h_at;
    const long long n1 = (long long) w1 * n_tok, n2 = (long long) w2 * n_tok;
    for (long long x = blockIdx.x * (long long) blockDim.x + threadIdx.x; x < n1 + n2;
         x += (long long) gridDim.x * blockDim.x) {
        if (x < n1) {
            const long long t = x / w1, d = x % w1;
            const long long p = pos + t;
            const T v = (T) s1[x];
            vram_rec[(p & recent_mask) * w1 + d] = v;
            if (p < prefix_slots && vram_pre != nullptr) vram_pre[p * w1 + d] = v;
            host_lat[p * w1 + d] = v;
        } else {
            const long long y = x - n1;
            const long long t = y / w2, d = y % w2;
            const long long p = pos + t;
            const T v = (T) s2[y];
            vram_rec_pe[(p & recent_mask) * w2 + d] = v;
            if (p < prefix_slots && vram_pre_pe != nullptr) vram_pre_pe[p * w2 + d] = v;
            host_pe[p * w2 + d] = v;
        }
    }
}

/// Coalesced warp-per-row zero-copy gather for Tiered DSA KV:
/// Reads each selected token from VRAM prefix (HBM), VRAM recent ring (HBM), or pinned DDR4 (PCIe zero-copy)
/// using 128-bit coalesced warp transactions into contiguous VRAM staging buffers.
__global__ void dsa_gather_selected_k(const unsigned char* __restrict__ vram_rec_lat,
                                      const unsigned char* __restrict__ vram_rec_pe, int recent_slots,
                                      const unsigned char* __restrict__ vram_pre_lat,
                                      const unsigned char* __restrict__ vram_pre_pe, int prefix_slots,
                                      const unsigned char* __restrict__ host_lat,
                                      const unsigned char* __restrict__ host_pe,
                                      std::size_t lat_row_bytes, std::size_t pe_row_bytes,
                                      const int32_t* __restrict__ sel_in, int n_sel, int n_tok,
                                      int h_n_kv, const int32_t* __restrict__ d_n_kv,
                                      unsigned char* __restrict__ dst_lat,
                                      unsigned char* __restrict__ dst_pe,
                                      int32_t* __restrict__ sel_out, const uint8_t* tree_mask, const int32_t* tree_pos) {
    const int n_kv = d_n_kv != nullptr ? *d_n_kv : h_n_kv;
    // Leave a 64-token guard band at the tail of the circular recent ring so speculative
    // verify appends (w <= 16) followed by rollback never expose overwritten ring slots;
    // boundary tokens in [n_kv - recent_slots, n_kv - (recent_slots - 64)) read exact pinned DDR4.
    const int usable_recent = recent_slots > 64 ? (recent_slots - 64) : 0;
    const int recent_lo = n_kv > usable_recent ? (n_kv - usable_recent) : 0;
    const int recent_mask = recent_slots - 1;
    const int total_rows = n_tok * n_sel;
    const int lane = threadIdx.x & 31;
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int num_warps = (gridDim.x * blockDim.x) >> 5;
    const int lat_u4 = (int) (lat_row_bytes >> 4);
    const int pe_u4 = (int) (pe_row_bytes >> 4);

    for (int idx = warp_id; idx < total_rows; idx += num_warps) {
        const int32_t pos = kernels::tree_slot(tree_mask, tree_pos, idx / n_sel, sel_in[idx]);
        if (pos < 0 || pos >= n_kv) {
            if (lane == 0) sel_out[idx] = -1;
            continue;
        }
        if (lane == 0) sel_out[idx] = idx;

        const unsigned char* src_l;
        const unsigned char* src_p;
        if (pos < prefix_slots && vram_pre_lat != nullptr) {
            src_l = vram_pre_lat + (std::size_t) pos * lat_row_bytes;
            src_p = vram_pre_pe + (std::size_t) pos * pe_row_bytes;
        } else if (pos >= recent_lo) {
            const std::size_t rs = (std::size_t) (pos & recent_mask);
            src_l = vram_rec_lat + rs * lat_row_bytes;
            src_p = vram_rec_pe + rs * pe_row_bytes;
        } else {
            src_l = host_lat + (std::size_t) pos * lat_row_bytes;
            src_p = host_pe + (std::size_t) pos * pe_row_bytes;
        }
        uint4* dl = reinterpret_cast<uint4*>(dst_lat + (std::size_t) idx * lat_row_bytes);
        const uint4* sl = reinterpret_cast<const uint4*>(src_l);
        for (int i = lane; i < lat_u4; i += 32) dl[i] = __ldg(sl + i);

        uint4* dp = reinterpret_cast<uint4*>(dst_pe + (std::size_t) idx * pe_row_bytes);
        const uint4* sp = reinterpret_cast<const uint4*>(src_p);
        for (int i = lane; i < pe_u4; i += 32) dp[i] = __ldg(sp + i);
    }
}

bool launch_append(KvCache& c, int block, const int32_t* d_at, int h_at, const float* kv_cmpr,
                   const float* k_pe, int n_tok, std::string& err, void* stream) {
    const int threads = 256;
    const auto blocks = [&](long long n) {
        long long b = (n + threads - 1) / threads;
        return (unsigned) (b < 1 ? 1 : (b > 65535 ? 65535 : b));
    };
    const auto st = static_cast<cudaStream_t>(stream);
    const long long both = (long long) (c.kv_lora + c.n_rot) * n_tok;

    if (c.is_dsa_tiered(block)) {
        const int rmask = c.dsa_recent_slots - 1;
        if (c.q8) {
            const long long warps = (long long) c.kv_lora / 32 * n_tok + ((long long) c.n_rot * n_tok + 31) / 32;
            append_q8_tiered_k<<<blocks(warps * 32), threads, 0, st>>>(
                static_cast<unsigned char*>(c.kv_cmpr[(std::size_t) block]),
                static_cast<__half*>(c.k_pe[(std::size_t) block]), rmask,
                static_cast<unsigned char*>(c.dsa_prefix_cmpr[(std::size_t) block]),
                static_cast<__half*>(c.dsa_prefix_pe[(std::size_t) block]), c.dsa_prefix_slots,
                static_cast<unsigned char*>(c.dev_host_kv_cmpr[(std::size_t) block]),
                static_cast<__half*>(c.dev_host_k_pe[(std::size_t) block]),
                kv_cmpr, c.kv_lora, k_pe, c.n_rot, n_tok, d_at, h_at);
        } else if (c.fp16) {
            append_pair_tiered_k<__half><<<blocks(both), threads, 0, st>>>(
                static_cast<__half*>(c.kv_cmpr[(std::size_t) block]),
                static_cast<__half*>(c.k_pe[(std::size_t) block]), rmask,
                static_cast<__half*>(c.dsa_prefix_cmpr[(std::size_t) block]),
                static_cast<__half*>(c.dsa_prefix_pe[(std::size_t) block]), c.dsa_prefix_slots,
                static_cast<__half*>(c.dev_host_kv_cmpr[(std::size_t) block]),
                static_cast<__half*>(c.dev_host_k_pe[(std::size_t) block]),
                kv_cmpr, c.kv_lora, k_pe, c.n_rot, n_tok, d_at, h_at);
        } else {
            append_pair_tiered_k<float><<<blocks(both), threads, 0, st>>>(
                static_cast<float*>(c.kv_cmpr[(std::size_t) block]),
                static_cast<float*>(c.k_pe[(std::size_t) block]), rmask,
                static_cast<float*>(c.dsa_prefix_cmpr[(std::size_t) block]),
                static_cast<float*>(c.dsa_prefix_pe[(std::size_t) block]), c.dsa_prefix_slots,
                static_cast<float*>(c.dev_host_kv_cmpr[(std::size_t) block]),
                static_cast<float*>(c.dev_host_k_pe[(std::size_t) block]),
                kv_cmpr, c.kv_lora, k_pe, c.n_rot, n_tok, d_at, h_at);
        }
    } else {
        const int ring_mask = c.ring_mask_of(block);
        if (c.q8) {
            const long long warps = (long long) c.kv_lora / 32 * n_tok + ((long long) c.n_rot * n_tok + 31) / 32;
            launch_pdl(append_q8_pair_ring_k, blocks(warps * 32), threads, 0, st,
                       static_cast<unsigned char*>(c.kv_cmpr[(std::size_t) block]), kv_cmpr, c.kv_lora,
                       static_cast<__half*>(c.k_pe[(std::size_t) block]), k_pe, c.n_rot, n_tok, d_at, h_at,
                       ring_mask);
        } else if (c.fp16) {
            launch_pdl(append_pair_ring_k<__half>, blocks(both), threads, 0, st,
                       static_cast<__half*>(c.kv_cmpr[(std::size_t) block]), kv_cmpr, c.kv_lora,
                       static_cast<__half*>(c.k_pe[(std::size_t) block]), k_pe, c.n_rot, n_tok, d_at, h_at,
                       ring_mask);
        } else {
            launch_pdl(append_pair_ring_k<float>, blocks(both), threads, 0, st,
                       static_cast<float*>(c.kv_cmpr[(std::size_t) block]), kv_cmpr, c.kv_lora,
                       static_cast<float*>(c.k_pe[(std::size_t) block]), k_pe, c.n_rot, n_tok, d_at, h_at,
                       ring_mask);
        }
    }
    if (cudaGetLastError() != cudaSuccess) {
        err = "kv_cache_append: kernel launch failed at block " + std::to_string(block);
        return false;
    }
    return true;
}

}  // namespace

bool kv_cache_append_dev(KvCache& c, int block, const int32_t* d_at, const float* kv_cmpr,
                         const float* k_pe, int n_tok, std::string& err, void* stream) {
    if (block < 0 || block >= c.n_blocks) {
        err = "kv_cache_append_dev: block " + std::to_string(block) + " of " + std::to_string(c.n_blocks);
        return false;
    }
    return launch_append(c, block, d_at, 0, kv_cmpr, k_pe, n_tok, err, stream);
}

bool kv_cache_append(KvCache& c, int block, int at, const float* kv_cmpr, const float* k_pe, int n_tok,
                     std::string& err, void* stream) {
    if (block < 0 || block >= c.n_blocks) {
        err = "kv_cache_append: block " + std::to_string(block) + " of " + std::to_string(c.n_blocks);
        return false;
    }
    if (at < 0 || n_tok < 0 || at + n_tok > c.max_tokens) {
        err = "kv_cache_append: " + std::to_string(at) + " + " + std::to_string(n_tok) + " exceeds the " +
              std::to_string(c.max_tokens) + " positions reserved";
        return false;
    }
    return launch_append(c, block, nullptr, at, kv_cmpr, k_pe, n_tok, err, stream);
}

bool kv_cache_prepare_attn(const KvCache& c, int block, int n_tok, int n_kv, const int32_t* d_n_kv,
                           const int32_t* sel, int n_sel, KvAttnView& view, std::string& err, void* stream,
                           const uint8_t* tree_mask, const int32_t* tree_pos) {
    if (block < 0 || block >= c.n_blocks) {
        err = "kv_cache_prepare_attn: block out of range";
        return false;
    }
    view = KvAttnView{};
    if (!c.is_dsa_tiered(block)) {
        view.kv_cmpr = c.kv_cmpr[(std::size_t) block];
        view.k_pe = c.k_pe[(std::size_t) block];
        view.sel = sel;
        view.kv_stride = c.max_tokens;
        view.n_kv = n_kv;
        view.d_n_kv = d_n_kv;
        view.gathered = false;
        view.kv_pos_linear = true;
        view.ring_mask = c.ring_mask_of(block);
        return true;
    }

    // Tiered DSA block:
    // 1) Dense mode (indexer not yet engaged): all tokens <= dsa_recent_slots live directly in VRAM recent ring.
    if (sel == nullptr || n_sel <= 0) {
        if (n_kv <= c.dsa_recent_slots) {
            view.kv_cmpr = c.kv_cmpr[(std::size_t) block];
            view.k_pe = c.k_pe[(std::size_t) block];
            view.sel = nullptr;
            view.kv_stride = c.dsa_recent_slots;
            view.n_kv = n_kv;
            view.d_n_kv = d_n_kv;
            view.gathered = false;
            view.kv_pos_linear = true;
            view.ring_mask = 0;
            return true;
        }
        // Dense past recent_slots (e.g. STRATA_HY4_FLASH_INDEXER=0): read directly from mapped DDR4 backing.
        view.kv_cmpr = c.dev_host_kv_cmpr[(std::size_t) block];
        view.k_pe = c.dev_host_k_pe[(std::size_t) block];
        view.sel = nullptr;
        view.kv_stride = c.max_tokens;
        view.n_kv = n_kv;
        view.d_n_kv = d_n_kv;
        view.gathered = false;
        view.kv_pos_linear = true;
        view.ring_mask = 0;
        return true;
    }

    // 2) Sparse decode / SpecDec verify (n_tok * n_sel fits in shared VRAM gather staging):
    //    Gather selected rows into contiguous VRAM (hitting VRAM prefix/recent at HBM speed, cold via PCIe).
    const long long total_rows = (long long) n_tok * n_sel;
    if (total_rows <= c.dsa_gather_max_rows && c.dsa_gather_cmpr != nullptr) {
        const int fmt = kv_format(c);
        const std::size_t lat_row = kv_cache_lat_row_bytes(c.kv_lora, fmt);
        const std::size_t pe_row = kv_cache_pe_row_bytes(c.n_rot, fmt);
        const int warps_per_block = 8;
        const int blocks = (int) std::min<long long>(256, (total_rows + warps_per_block - 1) / warps_per_block);
        dsa_gather_selected_k<<<blocks > 0 ? blocks : 1, warps_per_block * 32, 0, static_cast<cudaStream_t>(stream)>>>(
            static_cast<const unsigned char*>(c.kv_cmpr[(std::size_t) block]),
            static_cast<const unsigned char*>(c.k_pe[(std::size_t) block]), c.dsa_recent_slots,
            static_cast<const unsigned char*>(c.dsa_prefix_cmpr[(std::size_t) block]),
            static_cast<const unsigned char*>(c.dsa_prefix_pe[(std::size_t) block]), c.dsa_prefix_slots,
            static_cast<const unsigned char*>(c.dev_host_kv_cmpr[(std::size_t) block]),
            static_cast<const unsigned char*>(c.dev_host_k_pe[(std::size_t) block]),
            lat_row, pe_row, sel, n_sel, n_tok, n_kv, d_n_kv,
            static_cast<unsigned char*>(c.dsa_gather_cmpr),
            static_cast<unsigned char*>(c.dsa_gather_pe),
            c.dsa_gather_sel, tree_mask, tree_pos);
        if (cudaGetLastError() != cudaSuccess) {
            err = "kv_cache_prepare_attn: tiered DSA gather failed";
            return false;
        }
        view.kv_cmpr = c.dsa_gather_cmpr;
        view.k_pe = c.dsa_gather_pe;
        view.sel = c.dsa_gather_sel;
        view.kv_stride = c.dsa_gather_max_rows;
        view.n_kv = (int) total_rows;
        view.d_n_kv = nullptr;
        view.gathered = true;
        view.kv_pos_linear = false;
        view.ring_mask = 0;
        return true;
    }

    // 3) Large sparse prefill chunk (T > 16): zero-copy direct read from mapped DDR4 backing.
    view.kv_cmpr = c.dev_host_kv_cmpr[(std::size_t) block];
    view.k_pe = c.dev_host_k_pe[(std::size_t) block];
    view.sel = sel;
    view.kv_stride = c.max_tokens;
    view.n_kv = n_kv;
    view.d_n_kv = d_n_kv;
    view.gathered = false;
    view.kv_pos_linear = true;
    view.ring_mask = 0;
    return true;
}

}  // namespace strata::hy4_flash
