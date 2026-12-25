#pragma once
#include <cuda_runtime.h>
#include <cstdint>

namespace strata::hy4_flash::profile {
// Only the submitting thread owns CUDA events. Host workers report their own
// elapsed time, never enqueue CUDA work from a graph callback.
struct Recorder;
extern thread_local Recorder* active;
struct Session {
    explicit Session(const char* path);
    ~Session();
    Session(const Session&) = delete;
};
void flush();
void host_compute(uint64_t ns, int rows);
void add(const char* stage, int rows, double us, uint64_t bytes, double flops, size_t calls);
void start(const char* stage, void* stream, double flops = 0, uint64_t bytes = 0);
void stop(void* stream, const char* mode = "eager");
void begin(int rows);
void finish();
void recording();
void launch(cudaGraphExec_t graph, bool captured);
struct Pass {
    explicit Pass(int rows) { if (active) begin(rows); }
    ~Pass() { if (active) finish(); }
};
} // namespace strata::hy4_flash::profile
