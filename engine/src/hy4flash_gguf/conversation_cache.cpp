#include "peer_prompt.hpp"
#include "strata/hy4flash_gguf/conversation_cache.hpp"
#include "strata/hy4flash_gguf/kv_cache.hpp"
#include "strata/hy4flash_gguf/dfly.hpp"
#include "strata/hy4flash_gguf/indexer.hpp"
#include "own/device.hpp"
#include "strata/core/conversation_memory.hpp"
#include "strata/hy4flash_gguf/mtp.hpp"
#include "strata/hy4flash_gguf/serve.hpp"

#include "strata/hy4flash_gguf/dfly_loop.hpp"
#include <chrono>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace strata::hy4_flash {
namespace {
void checked(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

int shared_prefix(const std::vector<int32_t>& ids, const std::vector<int32_t>& prompt, int limit) {
    const int end = std::min({int(ids.size()), int(prompt.size()), limit});
    if (end && !std::memcmp(ids.data(), prompt.data(), size_t(end) * sizeof(int32_t))) return end;
    return int(std::mismatch(ids.begin(), ids.begin() + end, prompt.begin()).first - ids.begin());
}

struct Region {
    void* ptr = nullptr;
    size_t bytes_per_group = 0;
    bool host_backed = false;     ///< true for DsaTiered host_kv_cmpr / host_k_pe
    int ring_cap_groups = 0;      ///< >0 for SwaRingVram: circular ring of `ring_cap_groups` groups
    int block_id = -1;            ///< block index for DsaTiered VRAM refresh on restore
    bool is_pe = false;           ///< false=latent, true=k_pe
};

void append_regions(std::vector<Region>& out, KvCache& kv, IndexerCache* idx, int group) {
    const int format = kv_format(kv);
    const size_t lat_g = size_t(group) * kv_cache_lat_row_bytes(kv.kv_lora, format);
    const size_t pe_g = size_t(group) * kv_cache_pe_row_bytes(kv.n_rot, format);
    for (int b = 0; b < kv.n_blocks; ++b) {
        if (kv.is_swa_ring(b)) {
            const int rcap = kv.cap_of(b) / group;
            out.push_back({kv.kv_cmpr[(size_t) b], lat_g, false, rcap, b, false});
            out.push_back({kv.k_pe[(size_t) b], pe_g, false, rcap, b, true});
        } else if (kv.is_dsa_tiered(b)) {
            out.push_back({kv.host_kv_cmpr[(size_t) b], lat_g, true, 0, b, false});
            out.push_back({kv.host_k_pe[(size_t) b], pe_g, true, 0, b, true});
        } else {
            out.push_back({kv.kv_cmpr[(size_t) b], lat_g, false, 0, b, false});
            out.push_back({kv.k_pe[(size_t) b], pe_g, false, 0, b, true});
        }
    }
    if (idx) {
        if (group != idx->kpool) throw std::logic_error("incompatible hy4-flash indexer pool size");
        const size_t pool_bytes = indexer_pool_row_bytes(idx->key_dim, idx->format);
        for (void* p : idx->pooled) out.push_back({p, pool_bytes, false, 0, -1, false});
    }
}

size_t region_park_bytes(const Region& r, size_t groups) {
    if (r.ring_cap_groups > 0) {
        const size_t keep = std::min(groups, (size_t) r.ring_cap_groups);
        return keep * r.bytes_per_group;
    }
    return groups * r.bytes_per_group;
}

void refresh_tiered_vram(KvCache& kv, int b, int restored_tokens, cudaStream_t stream = nullptr) {
    if (!kv.is_dsa_tiered(b) || restored_tokens <= 0) return;
    auto copy = [stream](void* dst, const void* src, size_t bytes) {
        if (stream) checked(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, stream));
        else checked(cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice));
    };
    const int format = kv_format(kv);
    const size_t lat_row = kv_cache_lat_row_bytes(kv.kv_lora, format);
    const size_t pe_row = kv_cache_pe_row_bytes(kv.n_rot, format);
    // Refresh pinned prefix [0, min(restored_tokens, dsa_prefix_slots)).
    const int pref = std::min(restored_tokens, kv.dsa_prefix_slots);
    if (pref > 0) {
        copy(kv.dsa_prefix_cmpr[(size_t) b], kv.host_kv_cmpr[(size_t) b],
                           (size_t) pref * lat_row);
        copy(kv.dsa_prefix_pe[(size_t) b], kv.host_k_pe[(size_t) b],
                           (size_t) pref * pe_row);
    }
    // Refresh recent circular ring in VRAM with the tail [start, restored_tokens).
    const int rcap = kv.dsa_recent_slots;
    if (rcap > 0) {
        const int start = std::max(0, restored_tokens - rcap);
        const int mask = rcap - 1;
        for (int p = start; p < restored_tokens; ) {
            const int slot = p & mask;
            const int run = std::min(restored_tokens - p, rcap - slot);
            copy(static_cast<unsigned char*>(kv.kv_cmpr[(size_t) b]) + (size_t) slot * lat_row,
                               static_cast<const unsigned char*>(kv.host_kv_cmpr[(size_t) b]) + (size_t) p * lat_row,
                               (size_t) run * lat_row);
            copy(static_cast<unsigned char*>(kv.k_pe[(size_t) b]) + (size_t) slot * pe_row,
                               static_cast<const unsigned char*>(kv.host_k_pe[(size_t) b]) + (size_t) p * pe_row,
                               (size_t) run * pe_row);
            p += run;
        }
    }
}

void set_position(KvCache& kv, IndexerCache* idx, int position) {
    kv.len = position;
    if (!idx) return;
    idx->valid_pos = position;
    idx->n_pool = position / idx->kpool;
    idx->carry = 0;
    idx->verify_base = -1;
    idx->verify_tokens = 0;
    const int counters[] = {0, idx->n_pool};
    checked(cudaMemcpy(idx->counters, counters, sizeof counters, cudaMemcpyHostToDevice));
}
} // namespace

// Each parked slot owns its mapped DSA backing. A single spare pinned device
// image lets an incoming slot and the live session trade places without eviction.
struct ConversationCache::Pinned {
    struct Free {
        bool device;
        explicit Free(bool on_device) : device(on_device) {}
        void operator()(unsigned char* ptr) const {
            if (device) cudaFree(ptr);
            else cudaFreeHost(ptr);
        }
    };
    using Buffer = std::unique_ptr<unsigned char, Free>;
    struct Map { Buffer host{nullptr, Free{false}}; void* alias = nullptr; };
    struct Slot {
        std::vector<int32_t> ids;
        int first = 0;
        uint64_t age = 0, hash = 0, rng = 0;
        bool rng_complete = false;
        Buffer image{nullptr, Free{false}};
        std::vector<Map> backing;
    };
    std::vector<Slot> slots;
    Buffer spare{nullptr, Free{false}};
    cudaStream_t stream = nullptr, save = nullptr;
    cudaEvent_t saved = nullptr, begin_restore = nullptr, end_restore = nullptr;
    uint64_t age = 0;
    size_t capacity = 0, scratch = 0;
    bool resident = false;
    ~Pinned() {
        if (save) {
            cudaStreamSynchronize(save);
            cudaStreamDestroy(save);
        }
        if (stream) {
            cudaStreamSynchronize(stream);
            cudaStreamDestroy(stream);
        }
        if (saved) cudaEventDestroy(saved);
        if (begin_restore) cudaEventDestroy(begin_restore);
        if (end_restore) cudaEventDestroy(end_restore);
    }

    static Buffer allocate(size_t bytes, unsigned flags = cudaHostAllocDefault) {
        void* p = nullptr;
        checked(cudaHostAlloc(&p, bytes, flags));
        return Buffer(static_cast<unsigned char*>(p), Free{false});
    }

    static Buffer allocate_device(size_t bytes) {
        void* p = nullptr;
        checked(cudaMalloc(&p, bytes));
        return Buffer(static_cast<unsigned char*>(p), Free{true});
    }

    // Filter obvious misses only. A hit always needs an exact ID comparison.
    static uint64_t key(const std::vector<int32_t>& ids) {
        uint64_t h = 14695981039346656037ULL;
        for (size_t i = 0; i < std::min<size_t>(64, ids.size()); ++i)
            h = (h ^ uint32_t(ids[i])) * 1099511628211ULL;
        return h;
    }
};

ConversationCache::~ConversationCache() = default;

void ConversationCache::reserve(const ServeState& s, int slots) {
    if (s.mtp || slots < 2 || slots > 4)
        throw std::invalid_argument("pinned cache supports 2..4 target or DFly sessions");
    const int group = std::max(1, s.g->idx_key_dim > 0 ? s.g->idx_kpool : 1);
    auto& kv = *s.cache;
    std::vector<Region> regions;
    append_regions(regions, kv, nullptr, group);
    const size_t groups = kv.max_tokens / group;
    const char* mode = std::getenv("STRATA_HY41_SESSION_DEVICE");
    const bool resident = mode && std::atoi(mode);
    size_t mapped = 0, device = 0, scratch = 0;
    for (const auto& r : regions) {
        if (r.host_backed) mapped += r.bytes_per_group / group * kv.max_tokens;
        else device += region_park_bytes(r, groups);
        scratch = std::max(scratch, region_park_bytes(r, groups));
    }
    if (s.g->idx_key_dim > 0)
        for (const auto& l : s.g->layers)
            if (l.attention != Attention::Sliding)
                device += groups * indexer_pool_row_bytes(s.g->idx_key_dim, indexer_format_default());
    if (resident && mapped)
        throw std::invalid_argument("SESSION_DEVICE requires DSA_TIERED=0");
    if (s.g->idx_key_dim > 0)
        scratch = std::max(scratch, groups * indexer_pool_row_bytes(s.g->idx_key_dim, indexer_format_default()));
    const size_t total = (resident ? 0 : device * slots) +
                         (slots - 1) * (mapped + sizeof(int32_t) * kv.max_tokens);
    if (!device || !strata::core::conversation_memory_admit(strata::core::available_host_bytes(), total, 0))
        throw std::runtime_error("insufficient host RAM for pinned session pool");
    auto pool = std::make_unique<Pinned>();
    pool->capacity = device;
    pool->scratch = scratch;
    pool->resident = resident;
    checked(cudaStreamCreateWithFlags(&pool->stream, cudaStreamNonBlocking));
    checked(cudaStreamCreateWithFlags(&pool->save, cudaStreamNonBlocking));
    checked(cudaEventCreateWithFlags(&pool->saved, cudaEventDisableTiming));
    const char* trace = std::getenv("STRATA_HY41_TTFT");
    if (trace && std::atoi(trace)) {
        checked(cudaEventCreate(&pool->begin_restore));
        checked(cudaEventCreate(&pool->end_restore));
    }
    pool->spare = resident ? Pinned::allocate_device(scratch) : Pinned::allocate(device);
    pool->slots.resize(slots - 1);
    for (auto& slot : pool->slots) {
        slot.image = resident ? Pinned::allocate_device(device) : Pinned::allocate(device);
        slot.ids.reserve(kv.max_tokens);
        for (const auto& r : regions) if (r.host_backed) {
            slot.backing.emplace_back();
            auto& m = slot.backing.back();
            m.host = Pinned::allocate(r.bytes_per_group / group * kv.max_tokens, cudaHostAllocMapped);
            checked(cudaHostGetDevicePointer(&m.alias, m.host.get(), 0));
        }
    }
    std::fprintf(stderr, "HY41_SESSIONS slots=%d device_image=%zu mapped_per_slot=%zu host_budget=%zu\n",
                 slots, device, mapped, total);
    if (resident) std::fprintf(stderr, "HY41_SESSIONS extra_vram=%zu\n", device * (slots-1) + scratch);
    pinned_ = std::move(pool);
}

ConversationCache::ConversationCache(int mib, int slots)
    : budget_(size_t(mib) << 20), slots_(slots) {}

void ConversationCache::event(const char* name, int tokens) const {
    std::fprintf(stderr, "strata serve: conversation cache: %s %d tokens; parked=%zu bytes=%zu evictions=%zu\n",
                 name, tokens, entries_.size(), used_, evictions_);
}

void ConversationCache::clear() {
    if (pinned_) for (auto& slot : pinned_->slots) slot.ids.clear();
    rng_valid_ = false;
    rng_complete_ = false;
    entries_.clear();
    first_reusable_ = 0;
    used_ = 0;
}

int ConversationCache::resume(const ServeState& s, float* hidden, const std::vector<int32_t>& live,
                              const std::vector<int32_t>& prompt, bool keep_turn) {
    const int group = std::max(1, s.g->idx_key_dim > 0 ? s.g->idx_kpool : 1);
    const int tile = peer::canonical_prompt() ? prefill_chunk_max() : group;
    const int available = std::min(int(live.size()), s.cache->len);
    auto aligned = [&](int n) {
        if (peer::canonical_prompt() == 3)
            return peer::reusable_rows(n,available,available,group,tile);
        return peer::prompt_boundary(n, group, tile);
    };
    auto compatible = [&](int shared, int source) {
        if (peer::canonical_prompt() == 3)
            return peer::reusable_rows(shared,source,int(prompt.size()),group,tile);
        return aligned(shared);
    };
    const auto lookup = std::chrono::steady_clock::now();
    const int common = shared_prefix(live, prompt, available);
    const int last = int(prompt.size()) - 1; // replay last prompt token for logits
    // The verifier may have written rejected rows past the committed end.
    // Keep the high-water mark across aligned snapshots and repeated rewinds.
    const int written = std::min(s.cache->max_tokens, s.cache->len + DflyDrafter::kMaxK);
    if (!available) first_reusable_ = 0;
    else if (s.cache->swa_ring_cap)
        first_reusable_ = std::max(first_reusable_, written - s.cache->swa_ring_cap + s.cache->swa_window);
    int best = compatible(std::min(common, last),available);
    if (best < first_reusable_) best = 0;
    auto resume_live = [&] {
        if (!best) first_reusable_ = 0;
        // After a deep rewind the oldest recent slots can refer to later
        // absolute positions. The pinned backing still has the committed rows.
        if (best > 0 && best < s.cache->len && s.cache->dsa_recent_slots &&
            written > s.cache->dsa_recent_slots) {
            checked(strata::hy4_flash::own::device_sync());
            for (int b = 0; b < s.cache->n_blocks; ++b)
                if (s.cache->is_dsa_tiered(b)) refresh_tiered_vram(*s.cache, b, best);
        }
        return best;
    };
    rng_valid_ = false;
    if (pinned_) {
        auto& pool = *pinned_;
        const uint64_t hash = Pinned::key(prompt);
        Pinned::Slot *donor = nullptr, *lru = nullptr;
        for (auto& slot : pool.slots) {
            if (!lru || slot.ids.empty() || (!lru->ids.empty() && slot.age < lru->age)) lru = &slot;
            if (slot.ids.empty() || (best >= 64 && hash != slot.hash)) continue;
            const int n = compatible(shared_prefix(slot.ids, prompt, last), int(slot.ids.size()));
            if (n > best && n >= slot.first) {
                best = n;
                donor = &slot;
            }
        }
        const auto start = std::chrono::steady_clock::now();
        auto* idx = forward_indexer(*s.fo->dense);
        const int valid = idx ? std::min(available, idx->valid_pos) : available;
        int capture = aligned(valid);
        if (capture < first_reusable_) capture = 0;
        if (!donor && (!capture || (keep_turn && common >= capture))) {
            rng_valid_ = rng_complete_ && best && common == int(live.size());
            return resume_live();
        }

        auto& slot = donor ? *donor : *lru;
        const auto incoming_first = donor ? slot.first : 0;
        const auto incoming_rng = donor ? slot.rng : 0;
        const bool full_match = donor && slot.rng_complete &&
            shared_prefix(slot.ids, prompt, int(prompt.size())) == int(slot.ids.size());
        const size_t stored = donor ? slot.ids.size() / group : 0;
        std::vector<Region> regions;
        auto& kv = *s.cache;
        append_regions(regions, kv, idx, group);
        checked(own::device_sync());
        if (!slot.backing.empty()) {
            forward_session_changed(*s.fo->dense);
            if (s.dfly) s.dfly->drafter.invalidate_graphs();
        }
        // This stream interval includes waits for overlapping saves and
        // hot-row refresh. It is nested in swap_ms, not additive.
        if (pool.begin_restore) checked(cudaEventRecord(pool.begin_restore, pool.stream));
        size_t wr = 0, rd = 0, h2d = 0, mapped = 0, d2d = 0;
        for (const auto& r : regions) {
            const int b = r.block_id;
            if (r.host_backed) {
                auto& m = slot.backing.at(mapped++);
                auto& host = r.is_pe ? kv.host_k_pe[b] : kv.host_kv_cmpr[b];
                auto& alias = r.is_pe ? kv.dev_host_k_pe[b] : kv.dev_host_kv_cmpr[b];
                // A new branch may still share a nonempty prefix with the live session.
                if (!donor && best) std::memcpy(m.host.get(), host, best / group * r.bytes_per_group);
                void* incoming = m.host.release();
                m.host.reset(static_cast<unsigned char*>(host));
                host = incoming;
                std::swap(alias, m.alias);
                // The two mapped planes are adjacent in append_regions.
                // Hot rows only depend on their new backing, so refresh them
                // as soon as both pointers are installed.
                if (r.is_pe) refresh_tiered_vram(kv, b, best, pool.stream);
                continue;
            }
            const size_t out = region_park_bytes(r, capture / group);
            const size_t in = region_park_bytes(r, stored);
            if (pool.resident) {
                // Fixed offsets allow different lengths to trade places with
                // just one plane of temporary space. Keep every live pointer
                // stable across the exchange, including graph-bound buffers.
                const size_t cap = region_park_bytes(r, kv.max_tokens / group);
                if (cap > pool.scratch || wr + cap > pool.capacity || in > cap || out > cap)
                    throw std::logic_error("device session region exceeds reservation");
                auto copy = [&](void* dst, const void* src, size_t bytes) {
                    if (bytes) checked(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, pool.stream));
                    d2d += bytes;
                };
                auto* image = slot.image.get() + wr;
                if (donor) {
                    const size_t n = r.ring_cap_groups ? in : best / group * r.bytes_per_group;
                    if (out) copy(pool.spare.get(), image, n);
                    copy(image, r.ptr, out);
                    copy(r.ptr, out ? pool.spare.get() : image, n);
                } else copy(image, r.ptr, out);
                wr += cap;
                continue;
            }
            if (wr + out > pool.capacity || rd + in > pool.capacity)
                throw std::logic_error("session region layout exceeds reserved image");
            if (out) {
                checked(cudaMemcpyAsync(pool.spare.get() + wr, r.ptr, out, cudaMemcpyDeviceToHost, pool.save));
                if (donor) {
                    // Only this region must finish saving before it is
                    // overwritten. Later D2H reads can overlap the restore.
                    checked(cudaEventRecord(pool.saved, pool.save));
                    checked(cudaStreamWaitEvent(pool.stream, pool.saved, 0));
                }
            }
            if (donor) {
                const size_t bytes = r.ring_cap_groups ? in : best / group * r.bytes_per_group;
                checked(cudaMemcpyAsync(r.ptr, slot.image.get() + rd, bytes,
                                        cudaMemcpyHostToDevice, pool.stream));
                h2d += bytes;
            }
            wr += out;
            rd += in;
        }
        if (pool.end_restore) checked(cudaEventRecord(pool.end_restore, pool.stream));
        checked(cudaStreamSynchronize(pool.save));
        checked(cudaStreamSynchronize(pool.stream));
        if (!donor && !slot.ids.empty()) ++evictions_;
        // A hybrid tail is reusable only through its last complete group.
        const int saved = peer::canonical_prompt() == 3 ? capture : (capture ? valid : 0);
        slot.ids.assign(live.begin(), live.begin() + saved);
        slot.hash = Pinned::key(slot.ids);
        slot.first = first_reusable_;
        slot.age = ++pool.age;
        slot.rng = rng_;
        // A cropped KV image must not restore a sampler from a later token.
        slot.rng_complete = rng_complete_ && saved == int(live.size());
        if (!pool.resident) slot.image.swap(pool.spare);
        rng_ = incoming_rng;
        rng_complete_ = full_match;
        rng_valid_ = full_match;
        first_reusable_ = incoming_first;
        set_position(kv, idx, best);
        const double ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - start).count();
        if (pool.begin_restore) {
            float h2d_ms = 0;
            checked(cudaEventElapsedTime(&h2d_ms, pool.begin_restore, pool.end_restore));
            std::fprintf(stderr, "HY41_LOOKUP prefix_match_ms=%.3f swap_h2d_ms=%.3f swap_d2d_ms=%.3f\n",
                         std::chrono::duration<double, std::milli>(start-lookup).count(),
                         pool.resident ? 0.0 : h2d_ms, pool.resident ? h2d_ms : 0.0);
        }
        std::fprintf(stderr, "HY41_SESSION hit=%d saved=%d reuse=%d d2h=%zu image_h2d=%zu "
                             "mapped_regions=%zu evictions=%zu swap_ms=%.3f d2d=%zu\n",
                     donor != nullptr, capture, best, pool.resident ? 0 : wr, h2d, mapped, evictions_, ms, d2d);
        return best;
    }
    if (!slots_ || !budget_) return resume_live();

    auto donor = entries_.end();
    for (auto it = entries_.begin(); it != entries_.end(); ++it) {
        const int n = compatible(shared_prefix(it->ids, prompt, last),int(it->ids.size()));
        if (n < it->first_reusable) continue;
        if (n > best) {
            best = n;
            donor = it;
        }
    }
    int capture = aligned(available);
    if (keep_turn && donor == entries_.end() && common >= capture) capture = 0;
    if (!capture && donor == entries_.end()) return resume_live();

    IndexerCache* target_idx = forward_indexer(*s.fo->dense);
    if (target_idx) capture = std::min(capture, aligned(target_idx->valid_pos));
    std::vector<Region> regions;
    append_regions(regions, *s.cache, target_idx, group);
    if (s.mtp) {
        capture = std::min(capture, aligned(s.mtp->position()));
        append_regions(regions, s.mtp->kv_cache(), &s.mtp->indexer_cache(), group);
        // Row zero is always zero. Hidden row n conditions the draft at n.
        regions.push_back({hidden + s.g->hidden_dim, size_t(group) * s.g->hidden_dim * sizeof(float),
                           false, 0, -1, false});
    }
    const size_t groups = (size_t) (capture / group);
    size_t payload_bytes = 0;
    for (const auto& region : regions) payload_bytes += region_park_bytes(region, groups);
    const size_t need = payload_bytes + size_t(capture) * sizeof(int32_t);
    // Detach the incoming image so eviction cannot invalidate it. Charge its
    // bytes until the transfer finishes, including when there is only one slot.
    std::list<Image> incoming;
    size_t held = 0;
    if (donor != entries_.end()) {
        held = donor->bytes;
        used_ -= held;
        incoming.splice(incoming.end(), entries_, donor);
    }
    bool park = capture && need <= budget_ - held;
    if (park || !incoming.empty()) checked(strata::hy4_flash::own::device_sync());
    if (park) {
        while (entries_.size() >= slots_ || used_ > budget_ - held - need) {
            used_ -= entries_.front().bytes;
            entries_.pop_front();
            ++evictions_;
        }
        park = strata::core::conversation_memory_admit(strata::core::available_host_bytes(), need, 0);
    }
    if (park) {
        try {
            Image image;
            image.bytes = need;
            image.first_reusable = first_reusable_;
            image.ids.assign(live.begin(), live.begin() + capture);
            image.rows.reset(new unsigned char[payload_bytes]);
            auto* dst = image.rows.get();
            for (const auto& region : regions) {
                const size_t n = region_park_bytes(region, groups);
                if (region.host_backed) std::memcpy(dst, region.ptr, n);
                else checked(cudaMemcpy(dst, region.ptr, n, cudaMemcpyDeviceToHost));
                dst += n;
            }
            entries_.push_back(std::move(image));
            used_ += need;
            event("parked", capture);
        } catch (const std::bad_alloc&) {
            event("skipped", capture);
        }
    } else if (capture) {
        event("skipped", capture);
    }

    if (incoming.empty()) return resume_live();
    {
        const Image& image = incoming.front();
        first_reusable_ = image.first_reusable;
        const size_t stored_groups = image.ids.size() / group;
        const size_t restore_groups = (size_t) (best / group);
        const auto* src = image.rows.get();
        for (const auto& region : regions) {
            const size_t stored_n = region_park_bytes(region, stored_groups);
            const size_t restore_n =
                region.ring_cap_groups > 0
                    ? stored_n
                    : restore_groups * region.bytes_per_group;
            if (region.host_backed) std::memcpy(region.ptr, src, restore_n);
            else checked(cudaMemcpy(region.ptr, src, restore_n, cudaMemcpyHostToDevice));
            src += stored_n;
        }
        for (int b = 0; b < s.cache->n_blocks; ++b)
            if (s.cache->is_dsa_tiered(b)) refresh_tiered_vram(*s.cache, b, best);
        set_position(*s.cache, target_idx, best);
        if (s.mtp) {
            set_position(s.mtp->kv_cache(), &s.mtp->indexer_cache(), best);
            s.mtp->forget_speculation();
        }
        event("restored", best);
    }
    return best;
}
} // namespace strata::hy4_flash
