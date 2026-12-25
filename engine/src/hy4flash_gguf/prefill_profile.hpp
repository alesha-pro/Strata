// Device intervals are collected after a block, never at each launch.
#pragma once

#include <cuda_runtime.h>
#include <stdexcept>
#include <vector>

namespace strata::hy4_flash {

struct PrefillProfile {
    // One writer per series: the DMA issuer, or the forwarding thread.
    struct Series {
        std::vector<cudaEvent_t> marks;
        Series() = default;
        Series(const Series&) = delete;
        ~Series() { for (auto e : marks) if (e) cudaEventDestroy(e); }
        void mark(cudaStream_t s) {
            marks.emplace_back(nullptr);
            if (cudaEventCreate(&marks.back()) != cudaSuccess ||
                cudaEventRecord(marks.back(), s) != cudaSuccess)
                throw std::runtime_error("prefill profile: cannot record event");
        }
        double ms() const {
            if (marks.empty()) return 0;
            if (marks.size() % 2 || cudaEventSynchronize(marks.back()) != cudaSuccess)
                throw std::runtime_error("prefill profile: incomplete interval");
            double total = 0;
            for (std::size_t i = 0; i < marks.size(); i += 2) {
                float time = 0;
                if (cudaEventElapsedTime(&time, marks[i], marks[i+1]) != cudaSuccess)
                    throw std::runtime_error("prefill profile: cannot read event");
                total += time;
            }
            return total;
        }
    };
    Series h2d, experts, attention, project, index, core, out;
    double gather_ms = 0, refill_ms = 0;
};

} // namespace strata::hy4_flash
