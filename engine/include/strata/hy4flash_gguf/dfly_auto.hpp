#pragma once

#include "strata/hy4flash_gguf/dfly_tree.hpp"

namespace strata::hy4_flash {

// Timings belong to the live model placement. Acceptance and backoff belong
// to one request, so a hard passage cannot disable the next user's draft.
struct DflyTreeCosts {
    struct Bucket {
        double ms = 0;
        int n = 0;
        void add(double x) {
            if (!(x > 0) || !std::isfinite(x)) return;
            if (!n) ms = x;
            else ms += (std::clamp(x, ms * .5, ms * 2) - ms) / std::min(n + 1, 8);
            ++n;
        }
    };
    Bucket verify[9], propose[9];

    static double prior(int width, double hits) {
        // Between a bandwidth-limited resident pass and independent cold reads.
        const double hot = width == 8 ? 2.4 : width == 4 ? 1.55 : width == 2 ? 1.18 : 1.;
        return hot * hits + width * (1 - hits);
    }

    double cost(int w, double hit_rate) const {
        double scale = 0, weight = 0;
        for (int i : {1, 2, 4, 8}) {
            const double n = std::min(8, verify[i].n);
            scale += n * verify[i].ms / prior(i, hit_rate);
            weight += n;
        }
        const double base = weight ? scale / weight : 1.;
        const auto& sample = verify[w];
        const double n = std::min(sample.n, 12);
        const double target = (base * prior(w, hit_rate) + n * sample.ms) / (n + 1);
        const double draft = w == 1 ? 0 : propose[w].n ? propose[w].ms : base * .15;
        return target + draft;
    }
};

class DflyAuto {
    DflyTreeCosts& costs_;
    double hits_;
    bool wide_;
    int skip_ = 0;
    double correction_ = 1.;

public:
    explicit DflyAuto(DflyTreeCosts& costs, double resident)
        : costs_(costs), hits_(std::clamp(resident, 0., 1.)), wide_(hits_ >= .82) {}

    void routing(double hits, double misses) {
        if (hits < 0 || misses < 0 || hits + misses <= 0) return;
        hits_ += .4 * (hits / (hits + misses) - hits_);
        if (hits_ < .82) wide_ = false;
        if (hits_ > .88) wide_ = true;
    }
    int budget(int k, bool suffix) {
        if (skip_ && !suffix) { --skip_; return 0; }
        if (k >= 7 && (wide_ || suffix)) return 7;
        return k >= 3 ? 3 : k >= 1 ? 1 : 0;
    }

    // E[tau] = 1 + sum P(reach node). The two children of a fork
    // are mutually exclusive. Slot confidence estimates the probability
    // that the target picks the main token, not the temperature of a sample.
    double expectation(const DflyTree& t, const int32_t* top, const DflyAlternative* alt,
                       const float* confidence) const {
        double reach[8] = {1.};
        double tau = 1.;
        for (int i = 1; i < t.size; ++i) {
            const int d = t.depth(i) - 1;
            const double p = std::isfinite(confidence[d]) ? std::clamp(double(confidence[d]), .01, .999) : 0.;
            const auto& a = alt[d];
            const bool main = t.token[i] == top[d];
            const double other = t.token[i] == a.second ? a.p2 : .15;
            const double prob = main ? p : std::min(1. - p, other);
            reach[i] = reach[t.parent[i]] * prob;
            tau += reach[i];
        }
        return tau;
    }

    int choose(int k, const int32_t* top, const DflyAlternative* alt, const float* conf,
               const int32_t* copy, int copied, double& prediction) const {
        int best = 0;
        prediction = 1.;
        double rate = 1. / costs_.cost(1, hits_);
        for (int w : {2, 4, 8}) {
            if (w > k + 1) break;
            const auto t = make_dfly_tree(0, 0, w - 1, top, alt, copy, copied);
            bool prune = false;
            for (int i = 1; i < t.size; ++i) {
                const int d = t.depth(i) - 1;
                if (d >= copied && (!std::isfinite(conf[d]) ||
                    (alt[d].p1 < .18f && alt[d].p1 + alt[d].p2 < .3f))) prune = true;
            }
            if (prune) continue;
            const double tau = expectation(t, top, alt, conf);
            const double candidate = (1. + correction_ * (tau - 1.)) / costs_.cost(w, hits_);
            if (candidate > rate) {
                best = w - 1;
                prediction = tau;
                rate = candidate;
            }
        }
        return best;
    }

    void observe(int k, int w, double prediction, int outputs, double proposal_ms, double target_ms,
                 bool startup) {
        if (!startup) {
            costs_.verify[w].add(target_ms);
            if (k) costs_.propose[k + 1].add(proposal_ms);
        }
        if (!k) return;
        if (w == 1) { skip_ = 3; return; }
        correction_ = std::clamp(correction_ + .25 * ((outputs - 1.) -
                                    correction_ * (prediction - 1.)) / prediction, .35, 1.15);
    }
};

}  // namespace strata::hy4_flash
