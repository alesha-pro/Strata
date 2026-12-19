#pragma once

#include <cuda_runtime_api.h>
#include <algorithm>
#include <array>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace strata::nemochonk::live {

inline void check(cudaError_t rc) {
    if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}

// One host dispatch thread owns both maps. In split-fast the router D2H
// barrier retires all earlier reads before an old slot can become scratch.
struct Policy {
    std::array<unsigned,512> prompt{}, heat{};
    std::array<uint64_t,512> last{};
    uint64_t rows = 0;
    int spare = -1, pending = -1;

    void observe(const int* ids, int n, int tokens, bool prefill) {
        if (prefill) {
            for (int i=0; i<n; ++i) ++prompt[ids[i]];
            return;
        }
        if (rows/128 != (rows+tokens)/128)
            for (auto& h : heat) h >>= 1;
        rows += tokens;
        for (int i=0; i<n; ++i) {
            ++heat[ids[i]];
            last[ids[i]] = rows;
        }
    }

    // Retain some decode history when a new, possibly repetitive prompt
    // arrives. Ties preserve the calibrated order (evict the tail first).
    unsigned warm_score(int e) const { return prompt[e] + 2*heat[e]; }
    void rank(std::vector<int>& cold, std::vector<int>& victims) const {
        victims.erase(std::remove(victims.begin(),victims.end(),-1),victims.end());
        std::reverse(victims.begin(),victims.end());
        std::stable_sort(cold.begin(),cold.end(),[&](int a,int b){return warm_score(a)>warm_score(b);});
        std::stable_sort(victims.begin(),victims.end(),[&](int a,int b){return warm_score(a)<warm_score(b);});
    }

    int choose(const int* misses, int count) const {
        if (!count || pending>=0) return -1;
        int best = misses[0];
        for (int i=1;i<count;i++) if (heat[misses[i]]>heat[best]) best=misses[i];
        return heat[best]>=2 ? best : -1;
    }

    int victim(const std::vector<int>& slots, int cand) const {
        int old=-1;
        for (auto it=slots.rbegin();it!=slots.rend();++it) {
            int e=*it;
            if (e<0 || last[e]==rows) continue;
            if (old<0 || heat[e]<heat[old] || (heat[e]==heat[old] && last[e]<last[old]))
                old=e;
        }
        return old>=0 && heat[cand]>heat[old] ? old : -1;
    }

    void submit(int e, void* dst, const void* src, size_t bytes, cudaStream_t copy, cudaEvent_t ready) {
        check(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, copy));
        check(cudaEventRecord(ready,copy));
        pending=e;
    }

    // Not ready means keep using the previous mapping, including CPU misses.
    // A staged prefill can have admitted the candidate in the meantime.
    bool poll(cudaEvent_t ready, std::vector<int>& map, std::vector<int>& slots) {
        if (pending<0) return false;
        auto status=cudaEventQuery(ready);
        if (status==cudaErrorNotReady) return false;
        check(status);
        int e=pending;
        pending=-1;
        if (map[e]>=0) return false;
        int old=victim(slots,e);
        if (old<0) return false;
        int next=map[old];
        slots[next]=-1;
        map[old]=-1;
        slots[spare]=e;
        map[e]=spare;
        spare=next;
        return true;
    }

    // ---- Specter Residency Manager & Lookahead Prefetch Policy (opt-in --specter) ----
    std::array<uint32_t, 512> sp_score{};
    std::array<uint64_t, 512> elb_epoch{};
    uint64_t sp_epoch = 0;
    uint32_t recent_hits = 0, recent_total = 0;
    bool pending_prefetch = false;
    int last_committed_pf = -1;

    double sp_hit_rate() const {
        return recent_total >= 40 ? double(recent_hits) / double(recent_total) : 0.0;
    }

    bool sp_is_cold_regime() const {
        return rows < 96 || sp_hit_rate() < 0.88;
    }

    // Per-layer adaptive pipeline threshold: use Mode 2 (zero GPU bubble) once hit rate >= 84%
    bool sp_is_gpu_bound() const {
        return recent_total >= 40 && sp_hit_rate() >= 0.84;
    }

    // Non-destructive cold-start prefill preload: ONLY on fresh cold cache (rows == 0),
    // pick the single hottest cold expert from prefill to preload while prefill compute runs.
    int sp_observe_prefill(const int* ids, int n, const std::vector<int>& map, const std::vector<int>& slots) {
        uint16_t pcnt[512] = {};
        int best_cold = -1;
        uint16_t best_c = 0;
        for (int i = 0; i < n; ++i) {
            int e = ids[i];
            if (e < 0 || e >= 512) continue;
            ++prompt[e];
            ++pcnt[e];
            if (map[e] < 0 && pcnt[e] > best_c) {
                best_c = pcnt[e];
                best_cold = e;
            }
        }
        if (rows == 0) {
            for (int e = 0; e < 512; ++e) {
                if (pcnt[e] >= 2) {
                    uint32_t add = std::min<uint32_t>(uint32_t(pcnt[e]), 6u);
                    sp_score[e] = std::min<uint32_t>(4096u, sp_score[e] + add);
                    heat[e] = std::max<unsigned>(heat[e], std::min<unsigned>(pcnt[e], 4u));
                }
            }
            if (best_cold >= 0 && best_c >= 2 && pending < 0) {
                if (sp_victim(slots, sp_score[best_cold], 1u) >= 0) return best_cold;
            }
        }
        return -1;
    }

    void sp_observe(const int* ids, int n, int tokens, const std::vector<int>& map) {
        if (rows / 256 != (rows + tokens) / 256) {
            for (auto& sc : sp_score) sc = (sc * 3u) >> 2;
            for (auto& h : heat) h >>= 1;
            recent_hits >>= 1;
            recent_total >>= 1;
        }
        rows += tokens;
        ++sp_epoch;
        for (int i = 0; i < n; ++i) {
            int e = ids[i];
            sp_score[e] = std::min<uint32_t>(4096u, sp_score[e] + 2u);
            ++heat[e];
            last[e] = rows;
            ++recent_total;
            if (map[e] >= 0) ++recent_hits;
        }
    }

    void sp_mark_elb(const int* pred_ids, int n) {
        uint64_t stamp = sp_epoch + 1;
        for (int i = 0; i < n; ++i) {
            int e = pred_ids[i];
            if (e >= 0 && e < 512) elb_epoch[e] = stamp;
        }
    }

    int sp_victim(const std::vector<int>& slots, uint32_t cand_score, uint32_t min_margin) const {
        int old = -1;
        for (auto it = slots.rbegin(); it != slots.rend(); ++it) {
            int e = *it;
            if (e < 0 || last[e] == rows || elb_epoch[e] > sp_epoch) continue;
            if (old < 0 || sp_score[e] < sp_score[old] ||
                (sp_score[e] == sp_score[old] && last[e] < last[old]))
                old = e;
        }
        if (old < 0) return -1;
        return cand_score >= sp_score[old] + min_margin ? old : -1;
    }

    // Exact V1 high-hit-rate Specter lookahead prefetch selector
    int sp_choose_prefetch(const int* pred_ids, const float* pred_scores, int n_pred,
                           const std::vector<int>& map, const std::vector<int>& slots,
                           int& out_victim) const {
        out_victim = -1;
        if (pending >= 0 || n_pred <= 0) return -1;
        uint8_t cnt[512] = {};
        float conf[512] = {};
        int cands[512], nc = 0;
        for (int i = 0; i < n_pred; ++i) {
            int e = pred_ids[i];
            if (e < 0 || e >= 512 || map[e] >= 0) continue;
            if (cnt[e] == 0) cands[nc++] = e;
            if (cnt[e] < 255) cnt[e]++;
            if (pred_scores[i] > conf[e]) conf[e] = pred_scores[i];
        }
        if (!nc) return -1;
        const bool cold_regime = sp_is_cold_regime();
        int best = -1;
        double best_pri = -1.0;
        uint32_t best_eff = 0;
        for (int i = 0; i < nc; ++i) {
            int e = cands[i];
            uint32_t eff = sp_score[e] + 2u * uint32_t(cnt[e]);
            if (!cold_regime && cnt[e] < 2 && sp_score[e] < 2u) continue;
            double pri = double(cnt[e]) * 100.0 + double(eff) * 2.0 + double(conf[e]) * 10.0;
            if (pri > best_pri) {
                best_pri = pri;
                best = e;
                best_eff = eff;
            }
        }
        if (best < 0) return -1;
        uint32_t margin = cold_regime ? 1u : (cnt[best] >= 2 ? 2u : 4u);
        int vic = sp_victim(slots, best_eff, margin);
        if (vic < 0) return -1;
        out_victim = vic;
        return best;
    }

    // Exact V1 high-hit-rate reactive selector (fast warmup when cold, low churn when warm)
    int sp_choose_reactive(const int* misses, const int* miss_rc, int count,
                           const std::vector<int>& slots) const {
        if (!count || pending >= 0) return -1;
        const bool cold_regime = sp_is_cold_regime();
        int best = -1;
        uint32_t best_key = 0;
        for (int i = 0; i < count; ++i) {
            int e = misses[i];
            int rc = miss_rc[i];
            if (!cold_regime && rc < 2 && sp_score[e] < 4u) continue;
            uint32_t key = uint32_t(rc) * 16u + sp_score[e];
            if (best < 0 || key > best_key) {
                best = e;
                best_key = key;
            }
        }
        if (best < 0) return -1;
        uint32_t margin = cold_regime ? 1u : 4u;
        return sp_victim(slots, sp_score[best], margin) >= 0 ? best : -1;
    }

    bool sp_poll(cudaEvent_t ready, std::vector<int>& map, std::vector<int>& slots, int& committed_pf_expert) {
        committed_pf_expert = -1;
        if (pending < 0) return false;
        auto status = cudaEventQuery(ready);
        if (status == cudaErrorNotReady) return false;
        check(status);
        int e = pending;
        bool is_pf = pending_prefetch;
        pending = -1;
        pending_prefetch = false;
        if (map[e] >= 0) return false;
        uint32_t eff = is_pf ? (sp_score[e] + 2u) : sp_score[e];
        uint32_t margin = is_pf ? 0u : (sp_is_cold_regime() ? 1u : 2u);
        int old = sp_victim(slots, eff, margin);
        if (old < 0) return false;
        int next = map[old];
        slots[next] = -1;
        map[old] = -1;
        slots[spare] = e;
        map[e] = spare;
        spare = next;
        if (is_pf) committed_pf_expert = e;
        return true;
    }
};

// Called on the compute stream after resident and slab reads and before
// recording slab reuse. No transfer from the host or post-PP warm pass.
inline void warm(void* dst, const void* src, size_t bytes, cudaStream_t compute,
                 int old, int e, std::vector<int>& map, std::vector<int>& slots) {
    check(cudaMemcpyAsync(dst,src,bytes,cudaMemcpyDeviceToDevice,compute));
    slots[map[old]]=e;
    map[e]=map[old];
    map[old]=-1;
}

// Spread copy opportunities over the entire model instead of always filling
// the budget with early layers. Empty opportunities carry forward this step.
struct Round {
    int limit=0, left=0, visit=0, offset=0;
    void begin(int budget) {
        limit=left=budget;
        visit=0;
        offset=(offset+1)%28;
    }
    bool eligible() {
        int i=visit++;
        return left>0 && i*limit + offset >= (limit-left+1)*28 - limit;
    }
};

} // namespace strata::nemochonk::live
