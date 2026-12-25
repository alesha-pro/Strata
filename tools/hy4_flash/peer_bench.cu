// SPDX-License-Identifier: MIT
// Link the actual Strata Split CUDA kernels (FNX_KPART=0) for the control.
// Nothing in this program loads a model or estimates tokens per second.
#include "peer_reduce.cuh"
#include "pf_common.cuh"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <vector>

namespace p = strata::hy4_flash::peer;
using p::check;
constexpr int R = fnx::NCARD;
constexpr int cap = 3072 * 2048;
using Clock = std::chrono::steady_clock;

template<class T> T* alloc(size_t n, bool host = false) {
    T* ptr;
    if (host) {
        check(cudaHostAlloc(&ptr, n * sizeof(T), cudaHostAllocPortable | cudaHostAllocMapped), "host alloc");
        std::memset(ptr, 0, n * sizeof(T));
    } else {
        check(cudaMalloc(&ptr, n * sizeof(T)), "device alloc");
        check(cudaMemset(ptr, 0, n * sizeof(T)), "device zero");
    }
    return ptr;
}

// Storage contract of fnx::pf_ring_run, using the CUDA default host ring with
// DMA on both input and gather. No reimplementation of the measured kernels.
struct Ring {
    __half *send, *in[R-1][2], *ag[2], *din[R-1][2], *dag[2], *nin[R-1][2], *nag[2], *pag[R][2];
    unsigned *flags, *nflags, *pflags[R];
    cudaEvent_t fence_ev = nullptr;
    bool send_kernel = false, dma_check = false, dma = true;
    std::vector<fnx::PfRingOp> plan;
};

struct Rank {
    fnx::Ring small{};
    Ring big{};
    p::Mailbox<R> box{};
    cudaGraphExec_t exec{};
    unsigned* tag;
};

Rank a[R];
p::Dma d[R];
unsigned seq;

void device(int g) { check(cudaSetDevice(g), "rank"); }
void sync() {
    for (int g = 0; g < R; ++g) {
        device(g);
        check(cudaStreamSynchronize(d[g].stream), "join");
    }
}

void setup() {
    int n;
    check(cudaGetDeviceCount(&n), "devices");
    if (n != R) throw std::runtime_error("CUDA_VISIBLE_DEVICES count differs from FNX_NCARD");
    unsigned* scratch[R];
    for (int g = 0; g < R; ++g) {
        device(g);
        scratch[g] = alloc<unsigned>(1);
        char bus[32];
        check(cudaDeviceGetPCIBusId(bus, sizeof(bus), g), "PCI address");
        printf("rank=%d pci=%s\n", g, bus);
    }
    if (!p::connect(R, scratch)) throw std::runtime_error("incomplete P2P mesh");
    for (int g = 0; g < R; ++g) {
        device(g);
        auto& t = d[g];
        check(cudaStreamCreateWithFlags(&t.stream, cudaStreamNonBlocking), "stream");
        check(cudaEventCreateWithFlags(&t.sent, cudaEventDisableTiming), "sent event");
        check(cudaEventCreateWithFlags(&t.gathered, cudaEventDisableTiming), "gather event");
        t.x = alloc<float>(cap);
        t.error = alloc<unsigned>(1);
        t.send = alloc<__half2>(cap/2);
        t.recv = alloc<__half2>(cap/2);
        t.out = alloc<__half2>(cap/2);
        auto& v = a[g];
        v.tag = alloc<unsigned>(1);
        v.box.epoch = alloc<unsigned>(p::max_blocks);
        v.box.error = t.error;
        v.box.inbox[g] = alloc<p::Word>(2 * R * p::max_pairs);
        auto& m = v.small;
        m.card = g;
        m.err = t.error;
        m.in = alloc<p::Word>(fnx::ring_in_words(fnx::MAXT), true);
        m.ag = alloc<p::Word>(fnx::ring_ag_words(fnx::MAXT), true);
        m.onehop = R > 2;
        auto& b = v.big;
        b.send = alloc<__half>(cap / R);
        b.flags = alloc<unsigned>(2*fnx::PF_RING_STEPS, true);
        b.plan = fnx::pf_ring_plan(R, g);
        for (int k = 0; k < 2; ++k) {
            b.ag[k] = alloc<__half>(cap, true);
            b.dag[k] = alloc<__half>(cap);
            for (int h = 0; h < R-1; ++h) {
                b.in[h][k] = alloc<__half>(cap/R, true);
                b.din[h][k] = alloc<__half>(cap/R);
            }
        }
        check(cudaDeviceSynchronize(), "allocations");
    }
    for (int g = 0; g < R; ++g) {
        auto& v = a[g];
        auto& next = a[(g+1)%R];
        v.small.next_in = next.small.in;
        v.small.next_ag = next.small.ag;
        v.big.nflags = next.big.flags;
        for (int k = 0; k < 2; ++k) {
            v.big.nag[k] = next.big.ag[k];
            for (int h = 0; h < R-1; ++h) v.big.nin[h][k] = next.big.in[h][k];
        }
        for (int j = 0; j < R; ++j) {
            v.small.peer_in[j] = a[j].small.in;
            v.box.inbox[j] = a[j].box.inbox[j];
        }
    }
}

// A dependent read/write chain measures a real round trip. Timing starts on
// the sender, after the responder is enqueued. No host loop between packets.
__global__ void ping(volatile p::Word* local, volatile p::Word* remote,
                     unsigned* error, bool first, int count) {
    const auto start = clock64();
    for (int i = 1; i <= count; ++i) {
        const auto packet = (p::Word(i) << 32) | unsigned(~i);
        if (first) *remote = packet;
        while (*local != packet) {
            if (clock64() - start > 1000000000ULL) { atomicOr(error, 8u); return; }
        }
        if (!first) *remote = packet;
    }
}

// The queued one-way interval and the serial, dependent RTT answer different questions.
void links() {
    constexpr size_t bytes = 16 << 20;
    for (int g = 0; g < R; ++g) {
        device(g);
        auto s = d[g].stream;
        cudaEvent_t start, end;
        check(cudaEventCreate(&start), "start");
        check(cudaEventCreate(&end), "end");
        for (int j = 0; j < R; ++j) if (g != j) {
            auto us = [&](size_t n, int it) {
                auto copy = [&] { check(cudaMemcpyPeerAsync(d[j].x, j, d[g].x, g, n, s), "link"); };
                copy();
                check(cudaEventRecord(start, s), "record start");
                for (int i = 0; i < it; ++i) copy();
                check(cudaEventRecord(end, s), "record end");
                check(cudaEventSynchronize(end), "finish");
                float ms;
                check(cudaEventElapsedTime(&ms, start, end), "interval");
                return 1000.0 * ms / it;
            };
            double latency = us(8, 512), bandwidth = bytes / us(bytes, 12) / 1000.;
            auto* l = reinterpret_cast<p::Word*>(d[g].x);
            auto* r = reinterpret_cast<p::Word*>(d[j].x);
            constexpr int rounds = 4096;
            device(j);
            check(cudaMemsetAsync(r, 0, 8, d[j].stream), "clear response");
            check(cudaEventRecord(d[j].sent,d[j].stream), "responder ready");
            ping<<<1,1,0,d[j].stream>>>(r, l, d[j].error, false, rounds);
            device(g);
            check(cudaMemsetAsync(l, 0, 8, s), "clear request");
            check(cudaStreamWaitEvent(s,d[j].sent,0), "wait for responder");
            check(cudaEventRecord(start, s), "ping start");
            ping<<<1,1,0,s>>>(l, r, d[g].error, true, rounds);
            check(cudaEventRecord(end, s), "ping end");
            sync();
            device(g);
            float elapsed;
            check(cudaEventElapsedTime(&elapsed,start,end), "ping interval");
            unsigned error;
            check(cudaMemcpy(&error,d[g].error,4,cudaMemcpyDeviceToHost), "ping result");
            if (error) throw std::runtime_error("posted ping timeout");
            printf("link=%d>%d copy8_us=%.3f copy16MiB_GBs=%.3f posted8_RTT_us=%.3f\n",
                   g, j, latency, bandwidth, 1000.*elapsed/rounds);
        }
        check(cudaEventDestroy(start), "start destroy");
        check(cudaEventDestroy(end), "end destroy");
    }
    float* src[R];
    for (int g = 0; g < R; ++g) src[g] = alloc<float>(bytes/4, true);
    const auto t0 = Clock::now();
    for (int i = 0; i < 64; ++i) for (int g = 0; g < R; ++g) {
        device(g);
        check(cudaMemcpyAsync(d[g].x, src[g], bytes, cudaMemcpyHostToDevice, d[g].stream), "H2D");
    }
    sync();
    const auto sec = std::chrono::duration<double>(Clock::now()-t0).count();
    printf("ranks=%d pinned_H2D_GBs=%.3f\n", R, R*64.*bytes/sec/1.e9);
    for (auto x : src) check(cudaFreeHost(x), "host free");
}

// Small dyadic addends sum exactly in every order. Vary by element, rank and
// iteration so an old mailbox value is not normally a valid result.
__host__ __device__ float value(int i, int rank, unsigned turn) {
    return (int((i * 37u + rank * 11u + turn * (rank + 7u)) % 211u) - 105) / 128.f;
}
__global__ void seed(float* x, int n, int g, unsigned turn) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = value(i, g, turn);
}
__global__ void advance(unsigned* tag) { ++*tag; }

void bench(bool stock, int width, int rows) {
    int n = width * rows;
    bool small = rows <= 9;
    int batch = small ? 64 : 1;
    if (small) for (int g = 0; g < R; ++g) {
        device(g);
        auto s = d[g].stream;
        check(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal), "begin graph");
        advance<<<1, 1, 0, s>>>(a[g].tag);
        for (int i = 0; i < batch; ++i) {
            seed<<<(n+255)/256,256,0,s>>>(d[g].x, n, g, i);
            if (stock) fnx::ring_sum(a[g].small, d[g].x, rows, a[g].tag, i, s);
            else p::decode(a[g].box, g, d[g].x, n, s);
        }
        cudaGraph_t graph;
        check(cudaStreamEndCapture(s, &graph), "end graph");
        check(cudaGraphInstantiate(&a[g].exec, graph, 0), "graph instantiate");
        check(cudaGraphDestroy(graph), "graph destroy");
        check(cudaGraphUpload(a[g].exec, s), "graph upload");
    }
    sync();
    auto run = [&] {
        ++seq;
        for (int g = 0; g < R; ++g) {
            device(g);
            auto s = d[g].stream;
            if (small) check(cudaGraphLaunch(a[g].exec, s), "replay");
            else {
                seed<<<(n+255)/256,256,0,s>>>(d[g].x, n, g, seq);
                if (stock) fnx::pf_ring_run(a[g].big, g, g, d[g].x, rows, seq, d[g].error, s);
            }
        }
        if (!small && !stock) p::prefill<R>(d, n);
    };
    auto verify = [&] {
        std::vector<float> h(n);
        for (int g = 0; g < R; ++g) {
            device(g);
            unsigned error;
            check(cudaMemcpy(&error, d[g].error, 4, cudaMemcpyDeviceToHost), "error");
            if (error) throw std::runtime_error("collective error bits: " + std::to_string(error));
            check(cudaMemcpy(h.data(), d[g].x, n*sizeof(float), cudaMemcpyDeviceToHost), "result");
            for (int i = 0; i < n; ++i) {
                float ref = 0;
                for (int j = 0; j < R; ++j) ref += value(i, j, small ? batch-1 : seq);
                if (ref != h[i]) throw std::runtime_error("wrong sum rank=" + std::to_string(g) +
                    " at " + std::to_string(i) + " got " + std::to_string(h[i]) + " expected " + std::to_string(ref));
            }
        }
    };
    run();
    sync();
    verify();
    std::vector<double> samples;
    for (int trial = 0; trial < 11; ++trial) {
        auto t = Clock::now();
        int reps = small ? 4 : 2;
        for (int i = 0; i < reps; ++i) run();
        sync();
        samples.push_back(std::chrono::duration<double, std::micro>(Clock::now()-t).count() / (reps * batch));
    }
    verify();
    std::sort(samples.begin(), samples.end());
    printf("ranks=%d path=%s width=%d M=%d median_us=%.3f p90_us=%.3f verified=yes\n",
           R, stock ? "strata-split" : (small ? "peer8" : "peer-dma"), width, rows, samples[5], samples[9]);
    if (small) for (int g = 0; g < R; ++g) {
        device(g);
        check(cudaGraphExecDestroy(a[g].exec), "exec destroy");
    }
}

int main() try {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    setup();
    links();
    for (int m : {1, 8, 2048}) {
        bench(true, fnx::N, m);
        for (int width : {fnx::N, 3072, 1536}) bench(false, width, m);
    }
    for (int m : {2, 3, 4, 5, 6, 7, 9}) bench(false, 3072, m);
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "peer_bench: %s\n", e.what());
    return 1;
}
