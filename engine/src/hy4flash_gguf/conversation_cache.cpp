#include "peer_prompt.hpp"
#include "strata/hy4flash_gguf/conversation_cache.hpp"
#include "strata/hy4flash_gguf/kv_cache.hpp"
#include "strata/hy4flash_gguf/dfly.hpp"
#include "strata/hy4flash_gguf/indexer.hpp"
#include "own/device.hpp"
#include "strata/core/conversation_memory.hpp"
#include "strata/hy4flash_gguf/mtp.hpp"
#include "strata/hy4flash_gguf/serve.hpp"

#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <stdexcept>

namespace strata::hy4_flash {
namespace {
void checked(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

int shared_prefix(const std::vector<int32_t>& ids, const std::vector<int32_t>& prompt, int limit) {
    const int end = std::min({int(ids.size()), int(prompt.size()), limit});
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

void refresh_tiered_vram(KvCache& kv, int b, int restored_tokens) {
    if (!kv.is_dsa_tiered(b) || restored_tokens <= 0) return;
    const int format = kv_format(kv);
    const size_t lat_row = kv_cache_lat_row_bytes(kv.kv_lora, format);
    const size_t pe_row = kv_cache_pe_row_bytes(kv.n_rot, format);
    // Refresh pinned prefix [0, min(restored_tokens, dsa_prefix_slots)).
    const int pref = std::min(restored_tokens, kv.dsa_prefix_slots);
    if (pref > 0) {
        checked(cudaMemcpy(kv.dsa_prefix_cmpr[(size_t) b], kv.host_kv_cmpr[(size_t) b],
                           (size_t) pref * lat_row, cudaMemcpyHostToDevice));
        checked(cudaMemcpy(kv.dsa_prefix_pe[(size_t) b], kv.host_k_pe[(size_t) b],
                           (size_t) pref * pe_row, cudaMemcpyHostToDevice));
    }
    // Refresh recent circular ring in VRAM with the tail [start, restored_tokens).
    const int rcap = kv.dsa_recent_slots;
    if (rcap > 0) {
        const int start = std::max(0, restored_tokens - rcap);
        const int mask = rcap - 1;
        for (int p = start; p < restored_tokens; ) {
            const int slot = p & mask;
            const int run = std::min(restored_tokens - p, rcap - slot);
            checked(cudaMemcpy(static_cast<unsigned char*>(kv.kv_cmpr[(size_t) b]) + (size_t) slot * lat_row,
                               static_cast<const unsigned char*>(kv.host_kv_cmpr[(size_t) b]) + (size_t) p * lat_row,
                               (size_t) run * lat_row, cudaMemcpyHostToDevice));
            checked(cudaMemcpy(static_cast<unsigned char*>(kv.k_pe[(size_t) b]) + (size_t) slot * pe_row,
                               static_cast<const unsigned char*>(kv.host_k_pe[(size_t) b]) + (size_t) p * pe_row,
                               (size_t) run * pe_row, cudaMemcpyHostToDevice));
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

ConversationCache::ConversationCache(int mib, int slots)
    : budget_(size_t(mib) << 20), slots_(slots) {}

void ConversationCache::event(const char* name, int tokens) const {
    std::fprintf(stderr, "strata serve: conversation cache: %s %d tokens; parked=%zu bytes=%zu evictions=%zu\n",
                 name, tokens, entries_.size(), used_, evictions_);
}

void ConversationCache::clear() {
    entries_.clear();
    first_reusable_ = 0;
    used_ = 0;
}

int ConversationCache::resume(const ServeState& s, float* hidden, const std::vector<int32_t>& live,
                              const std::vector<int32_t>& prompt, bool keep_turn) {
    const int group = std::max(1, s.g->idx_key_dim > 0 ? s.g->idx_kpool : 1);
    const int tile = peer::canonical_prompt() ? prefill_chunk_max() : group;
    auto aligned = [group, tile](int n) { return peer::prompt_boundary(n, group, tile); };
    const int available = std::min(int(live.size()), s.cache->len);
    const int common = shared_prefix(live, prompt, available);
    const int last = int(prompt.size()) - 1; // replay last prompt token for logits
    // The verifier may have written rejected rows past the committed end.
    // Keep the high-water mark across aligned snapshots and repeated rewinds.
    const int written = std::min(s.cache->max_tokens, s.cache->len + DflyDrafter::kMaxK);
    if (!available) first_reusable_ = 0;
    else if (s.cache->swa_ring_cap)
        first_reusable_ = std::max(first_reusable_, written - s.cache->swa_ring_cap + s.cache->swa_window);
    int best = aligned(std::min(common, last));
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
    if (!slots_ || !budget_) return resume_live();

    auto donor = entries_.end();
    for (auto it = entries_.begin(); it != entries_.end(); ++it) {
        const int n = aligned(shared_prefix(it->ids, prompt, last));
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
