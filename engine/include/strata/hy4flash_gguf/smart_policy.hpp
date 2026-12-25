// Host side of the decode cache. Each layer has its own row of 512
// int16 slots and its own replacement ring. No prefill traffic here.
#pragma once
#include "strata/hy4flash_gguf/expert_heat.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <istream>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>

namespace strata::hy4_flash::smart {

constexpr int experts = 512;
using Counts = std::array<uint64_t, experts>;
using Slots = std::array<int16_t, experts>;

// One atomic word per layer. Pack up to six IDs (+1, so zero is empty).
// Late hints may affect the next tie. They never touch the live slot map.
struct Hints {
    std::atomic<uint64_t> word{0};
    void publish(const int32_t* ids, const float* probs, int n, int limit, float threshold) {
        uint64_t value=0;
        for (int i=0, used=0; i<n && used<std::min(limit,6); ++i) {
            if (ids[i]>=0 && ids[i]<experts && probs[i]>=threshold)
                value |= uint64_t(ids[i]+1) << (10*used++);
        }
        word.store(value,std::memory_order_relaxed);
    }
    uint64_t take() { return word.exchange(0,std::memory_order_relaxed); }
    static bool contains(uint64_t value,int id) {
        for (;value;value>>=10) if (int(value&1023)==id+1) return true;
        return false;
    }
};

// W05: GGUF block number, expert ID, number of answer picks. Allow
// concatenating profiles from different workloads. Reject bad/truncated rows.
inline std::vector<Counts> read_profile(std::istream& in, int blocks) {
    std::vector<Counts> result(blocks);
    std::string line;
    while (std::getline(in,line)) {
        std::istringstream row(line);
        row >> std::ws;
        if (row.eof() || row.peek()=='#') continue;
        int b, id;
        int64_t n;
        if (!(row>>b>>id>>n) || b<0 || b>=blocks || id<0 || id>=experts || n<0 ||
            !(row>>std::ws).eof() || result[b][id]>UINT64_MAX-uint64_t(n))
            throw std::runtime_error("invalid smart expert profile row");
        result[b][id]+=uint64_t(n);
    }
    if (in.bad()) throw std::runtime_error("smart expert profile read error");
    return result;
}

// One aligned 32-bit write publishes the entire patch. Zero means no
// completed DMA. Only the graph applies patches, before looking up any ID.
struct Patch {
    int incoming=-1, victim=-1, slot=-1;
    uint32_t encode() const {
        return incoming<0 ? 0 : 0x80000000u | uint32_t(incoming) |
               (uint32_t(victim+1)<<9) | (uint32_t(slot)<<19);
    }
};

class Policy {
    Slots slot_{}, active_{};
    ExpertHeat heat_;
    int capacity_=0, pinned_=0, size_=0, cursor_=0, spare_=-1;
    int pending_index_=-1;
    Patch pending_;
public:
    Policy(int physical, int pin_pct, const Counts& answers) {
        if (physical<0 || physical>experts || pin_pct<0 || pin_pct>100)
            throw std::invalid_argument("invalid smart cache capacity");
        const bool full = physical == experts;
        capacity_=full ? experts : std::max(0,physical-1);
        slot_.fill(-1);
        std::iota(active_.begin(),active_.end(),int16_t(0));
        std::stable_sort(active_.begin(),active_.end(),[&](int a,int b){return answers[a]>answers[b];});
        heat_.reset(experts);
        while (size_<capacity_ && (full || answers[active_[size_]])) {
            slot_[active_[size_]]=int16_t(size_);
            ++size_;
        }
        pinned_=full ? size_ : std::min(size_,capacity_*pin_pct/100);
        spare_=full ? -1 : size_;
    }
    const Slots& slots() const { return slot_; }
    int pinned() const { return pinned_; }
    int size() const { return size_; }
    int capacity() const { return capacity_; }
    bool busy() const { return pending_index_>=0; }

    // Each token contributes at most one observation per expert. Current
    // misses ALWAYS run on CPU. Spend a copy only on likely future reuse.
    Patch observe(const int32_t* ids, int n, bool admit, int min_picks, uint64_t hints=0) {
        if (n<=0 || n%16 || n>128) throw std::invalid_argument("invalid smart window");
        heat_.advance_tokens(n/16);
        int best=-1;
        uint16_t most=0;
        for (int i=0; i<n; ++i) {
            const int e=ids[i];
            if (e<0 || e>=experts) throw std::runtime_error("bad smart route");
            heat_.observe(e);
            if (slot_[e]>=0) continue;
            const auto score=heat_.score(e);
            if (score>most || (hints && score==most && Hints::contains(hints,e) && !Hints::contains(hints,best))) {
                most=score;
                best=e;
            }
        }
        if (!admit || busy() || best<0 || most<min_picks || pinned_==capacity_) return {};
        int pos=size_, victim=-1;
        if (size_==capacity_) {
            // Bounded LFU sample, ring cursor, half-life 100 decode rows.
            uint16_t least=UINT16_MAX;
            const int live=size_-pinned_;
            for (int i=0; i<std::min(live,ExpertHeat::sample_slots); ++i) {
                const int p=pinned_+cursor_;
                cursor_=(cursor_+1)%live;
                const int id=active_[p];
                if (heat_.score(id)<least) { pos=p; least=heat_.score(id); victim=id; }
            }
            if (victim<0 || 4*int(most)<=5*int(least)+4) return {};
        }
        pending_index_=pos;
        pending_={best,victim,spare_};
        return pending_;
    }
    // The CPU mirror follows the GPU's acknowledgement, not copy submission.
    // The old slot cannot be recycled before the graph stops referencing it.
    void acknowledge(uint32_t applied) {
        if (!applied) return;
        if (!busy() || applied!=pending_.encode()) throw std::runtime_error("bad smart slot acknowledgement");
        if (pending_.victim>=0) {
            spare_=slot_[pending_.victim];
            slot_[pending_.victim]=-1;
        } else spare_=++size_;
        active_[pending_index_]=int16_t(pending_.incoming);
        slot_[pending_.incoming]=int16_t(pending_.slot);
        pending_index_=-1;
        pending_={};
    }
};

} // namespace strata::hy4_flash::smart
