// SPDX-License-Identifier: MIT
// CUDA only. Rank IDs are CUDA-visible ordinals. All ranks enqueue the same
// sequence on dedicated streams. Scratch is owned by the caller, not the graph.
#pragma once

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace strata::hy4_flash::peer {

inline void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

struct Restore {
    int device;
    Restore() { check(cudaGetDevice(&device), "current device"); }
    ~Restore() { cudaSetDevice(device); }
};

using Word = unsigned long long;

static __global__ void posted_probe(Word* remote, Word value) {
    *reinterpret_cast<volatile Word*>(remote) = value;
    __threadfence_system();
}

// Do not issue a collective on a partial mesh. A false result means use the
// existing single-device path. CUDA runtime faults propagate instead of retrying
// in a potentially poisoned context. Probe storage: one device word per rank.
inline bool connect(int ranks, Word* const* scratch) {
    Restore restore;
    if (ranks != 2 && ranks != 4) return false;
    for (int a = 0; a < ranks; ++a) for (int b = 0; b < ranks; ++b) if (a != b) {
        int can = 0;
        check(cudaDeviceCanAccessPeer(&can, a, b), "peer capability");
        if (!can) return false;
        check(cudaSetDevice(a), "probe source");
        auto status = cudaDeviceEnablePeerAccess(b, 0);
        if (status == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
        else check(status, "peer enable");
        const Word magic = 0xa7150123fedc0000ULL | (a << 8) | b;
        Word got = 0;
        check(cudaMemcpy(scratch[a], &magic, sizeof(Word), cudaMemcpyHostToDevice), "probe seed");
        check(cudaMemcpyPeer(scratch[b], b, scratch[a], a, sizeof(Word)), "probe DMA");
        check(cudaSetDevice(b), "probe destination");
        check(cudaMemcpy(&got, scratch[b], sizeof(Word), cudaMemcpyDeviceToHost), "probe DMA result");
        if (got != magic) return false;
        check(cudaSetDevice(a), "probe source");
        posted_probe<<<1, 1>>>(scratch[b], ~magic);
        check(cudaDeviceSynchronize(), "posted write");
        check(cudaSetDevice(b), "probe destination");
        check(cudaMemcpy(&got, scratch[b], sizeof(Word), cudaMemcpyDeviceToHost), "posted result");
        if (got != ~magic) return false;
    }
    return true;
}

// Optional stream handshakes inside one resident verifier graph. Only
// CUDA events at the entrance and exit cross devices. Each participant
// polls its own memory and stores a single aligned word on its peer.
// There is one outstanding step. No peer can publish the next result
// until the primary has consumed the current one and released its input.
struct alignas(128) StepWord { Word value; };
template<int R> struct Steps {
    StepWord* local[R];  // [0] sequence, [1..R-1] ready or complete
};

static __device__ __forceinline__ void wait_step(StepWord* local, Word step, unsigned* error) {
    if (*reinterpret_cast<volatile unsigned*>(error)) return;
    const auto start = clock64();
    while (*reinterpret_cast<volatile Word*>(&local->value) != step) {
        if (clock64()-start > 500000000ULL) { atomicOr(error,8u); return; }
    }
    __threadfence_system();
}

template<int R, bool Start>
static __global__ void step_primary(Steps<R> steps, unsigned* error) {
    __shared__ Word tag;
    if (!threadIdx.x) {
        if constexpr (Start) ++steps.local[0][0].value;
        tag = steps.local[0][0].value;
    }
    __syncthreads();
    const int g = threadIdx.x+1;
    if (g >= R) return;
    if constexpr (Start) {
        __threadfence_system();
        *reinterpret_cast<volatile Word*>(&steps.local[g][1].value) = tag;
    } else wait_step(&steps.local[0][g],tag,error);
}

template<int R, bool Start>
static __global__ void step_peer(Steps<R> steps, int g, unsigned* error) {
    if (threadIdx.x) return;
    auto& tag = steps.local[g][0].value;
    if constexpr (Start) {
        ++tag;
        wait_step(&steps.local[g][1],tag,error);
    } else {
        __threadfence_system();
        *reinterpret_cast<volatile Word*>(&steps.local[0][g].value) = tag;
    }
}

constexpr int threads = 256;
constexpr int max_pairs = 9 * 3072 / 2;
constexpr int max_blocks = (max_pairs + threads - 1) / threads;

template<int R> struct Mailbox {
    static_assert(R == 2 || R == 4);
    Word* inbox[R];                 // each: 2 * R * max_pairs words, zeroed
    unsigned* epoch;                // local: max_blocks counters, zeroed
    unsigned* error;                // sticky: 1 timeout, 2 nonfinite or overflow
};

// The trunk consumes only rank zero's latent. Send one exact float plus a
// replay epoch per store. Each sender advances on the same stream as its
// previous publication. The next input is published after rank zero reads
// the entire result, including in a captured, variable-width verification.
template<int R>
static __global__ void posted_root(Mailbox<R> box, int rank, float* x) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    __shared__ unsigned tag;
    if (!threadIdx.x) tag = ++box.epoch[blockIdx.x];
    __syncthreads();
    const int offset = (tag & 1u) * R * max_pairs + i;
    auto* inbox = reinterpret_cast<volatile Word*>(box.inbox[0]) + offset;
    float sum = x[i];
    if (rank) {
        inbox[rank * max_pairs] = (Word(tag) << 32) | __float_as_uint(sum);
        __threadfence_system();
        return;
    }
    #pragma unroll
    for (int src = 1; src < R; ++src) {
        const auto start = clock64();
        Word p;
        while (unsigned((p = inbox[src * max_pairs]) >> 32) != tag) {
            if (clock64() - start > 1000000000ULL) { atomicOr(box.error, 1u); return; }
        }
        sum += __uint_as_float(unsigned(p));
    }
    if (!isfinite(sum)) atomicOr(box.error, 2u);
    x[i] = sum;
}

template<int R>
static __global__ void gathered_root(const float* x, const float* peers, float* dst,
                                     int stride, int n, unsigned* error) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float sum = x[i];
    #pragma unroll
    for (int src = 1; src < R; ++src) sum += peers[(src - 1) * stride + i];
    if (!isfinite(sum)) atomicOr(error, 2u);
    dst[i] = sum;
}

// One 8-byte PCIe write carries its own readiness tag. No remote polling.
// Per-block counters advance on replay, including variable-size windows. A
// sender cannot reuse a bank until that receiver has published the next bank.
// For sm86 the largest window is 54 CTAs, less than one CTA per SM on a 3090.
template<int R>
static __global__ void exchange(Mailbox<R> box, int rank, float2* x, int pairs) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    __shared__ unsigned tag;
    if (!threadIdx.x) tag = ++box.epoch[blockIdx.x];
    __syncthreads();
    if (i >= pairs || *reinterpret_cast<volatile unsigned*>(box.error)) return;
    const auto v = x[i];
    if (!(fabsf(v.x) <= 65504.f && fabsf(v.y) <= 65504.f)) atomicOr(box.error, 2u);
    const auto h = __floats2half2_rn(v.x, v.y);
    const Word packet = (Word(tag) << 32) | __half_as_ushort(h.x) | (Word(__half_as_ushort(h.y)) << 16);
    const int base = (tag & 1u) * R * max_pairs + i;
    #pragma unroll
    for (int dst = 0; dst < R; ++dst) if (dst != rank)
        reinterpret_cast<volatile Word*>(box.inbox[dst])[base + rank * max_pairs] = packet;
    float2 sum = {};
    #pragma unroll
    for (int src = 0; src < R; ++src) {
        Word p = packet;
        if (src != rank) {
            auto addr = reinterpret_cast<volatile Word*>(box.inbox[rank]) + base + src * max_pairs;
            const auto t = clock64();
            while (unsigned((p = *addr) >> 32) != tag) {
                if (clock64() - t > 1000000000ULL) { atomicOr(box.error, 1u); return; }
            }
        }
        sum.x += __half2float(__ushort_as_half(static_cast<unsigned short>(p)));
        sum.y += __half2float(__ushort_as_half(static_cast<unsigned short>(p >> 16)));
    }
    x[i] = sum;
}

static __device__ __forceinline__ Word tagged(unsigned tag, float2 v, unsigned* error) {
    if (!(fabsf(v.x) <= 65504.f && fabsf(v.y) <= 65504.f)) atomicOr(error, 2u);
    const auto h = __floats2half2_rn(v.x, v.y);
    return (Word(tag) << 32) | __half_as_ushort(h.x) | (Word(__half_as_ushort(h.y)) << 16);
}

static __device__ __forceinline__ float2 receive(volatile Word* addr, unsigned tag, unsigned* error) {
    const auto start = clock64();
    Word p;
    while (unsigned((p = *addr) >> 32) != tag) {
        if (clock64() - start > 1000000000ULL) { atomicOr(error, 1u); return {}; }
    }
    return {__half2float(__ushort_as_half(static_cast<unsigned short>(p))),
            __half2float(__ushort_as_half(static_cast<unsigned short>(p >> 16)))};
}

// All-to-all writes congest a four-card PCIe root. Each lane instead
// reduces one quarter and returns its sum. Like the DMA path both sends
// round to FP16. The two halves of each source mailbox are independent.
static __global__ void split_four(Mailbox<4> box, int rank, float2* x, int shard) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    __shared__ unsigned tag;
    if (!threadIdx.x) tag = ++box.epoch[blockIdx.x];
    __syncthreads();
    if (i >= shard || *reinterpret_cast<volatile unsigned*>(box.error)) return;
    const int base = (tag & 1u) * 4 * max_pairs + i;
    volatile Word* local = box.inbox[rank] + base;
    constexpr int result = max_pairs / 2;
    #pragma unroll
    for (int k = 1; k < 4; ++k) {
        const int dst = (rank + k) & 3;
        reinterpret_cast<volatile Word*>(box.inbox[dst])[base + rank*max_pairs] =
            tagged(tag, x[dst*shard+i], box.error);
    }
    float2 sum{};
    const float2 self = x[rank*shard+i];
    #pragma unroll
    for (int src = 0; src < 4; ++src) {
        const auto v = src == rank ? __half22float2(__floats2half2_rn(self.x,self.y)) :
            receive(local + src*max_pairs, tag, box.error);
        sum.x += v.x;
        sum.y += v.y;
    }
    const Word packet = tagged(tag, sum, box.error);
    #pragma unroll
    for (int k = 1; k < 4; ++k) {
        const int dst = (rank + k) & 3;
        reinterpret_cast<volatile Word*>(box.inbox[dst])[base + rank*max_pairs + result] = packet;
    }
    #pragma unroll
    for (int src = 0; src < 4; ++src)
        x[src*shard+i] = src == rank ? __half22float2(__floats2half2_rn(sum.x,sum.y)) :
            receive(local + src*max_pairs + result, tag, box.error);
}

template<int R>
inline void decode(Mailbox<R> box, int rank, float* x, int count, cudaStream_t stream, bool split = true) {
    if (rank < 0 || rank >= R || count <= 0 || count % 2 || count > 2 * max_pairs)
        throw std::invalid_argument("invalid peer decode extent");
    if constexpr (R == 4) {
        if (!split) {
            exchange<R><<<(count / 2 + threads - 1) / threads, threads, 0, stream>>>(
                box, rank, reinterpret_cast<float2*>(x), count / 2);
            check(cudaPeekAtLastError(), "peer exchange");
            return;
        }
        if (count % 8) throw std::invalid_argument("invalid 4-rank shard");
        split_four<<<(count / 8 + threads - 1) / threads, threads, 0, stream>>>(
            box, rank, reinterpret_cast<float2*>(x), count / 8);
    } else {
        exchange<R><<<(count / 2 + threads - 1) / threads, threads, 0, stream>>>(
            box, rank, reinterpret_cast<float2*>(x), count / 2);
    }
    check(cudaPeekAtLastError(), "peer decode");
}

// Large chunks: local pack, reduce-scatter by copy engine, local FP32 sum in
// rank order, all-gather the rounded result. Only one shard per peer per hop.
struct Dma {
    __half2 *send, *recv, *out;     // count/2 pairs each
    cudaEvent_t sent, gathered;     // disable timing
    cudaStream_t stream;
    float* x;
    unsigned* error;
};

// The trunk owns one copy of the prompt. Split its packet between the
// remote ranks, then let each fan out its own stripe on the peer mesh.
// Disjoint writes need only the ready events before expert computation.
template<int R> struct Stripes {
    uint4* packet[R];
    void* partial[R];
};

template<int R>
static __global__ void fanout_stripe(Stripes<R> dst, int rank, int first, int end) {
    const int i = first + blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= end) return;
    const auto v = dst.packet[rank][i];
    #pragma unroll
    for (int g=1; g<R; ++g) if (g != rank) dst.packet[g][i] = v;
}

// Each source posts one contiguous shard to every destination's private
// inbox. No producer writes over another rank's input or expert scratch.
template<int R, bool Half>
static __global__ void scatter_parts(Stripes<R> dst, int rank, const float2* x, int shard, unsigned* error) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= R*shard) return;
    const auto v = x[i];
    const int to = i/shard, at = rank*shard + i%shard;
    if constexpr (Half) {
        if (!(fabsf(v.x) <= 65504.f && fabsf(v.y) <= 65504.f)) atomicOr(error,2u);
        static_cast<__half2*>(dst.partial[to])[at] = __floats2half2_rn(v.x,v.y);
    } else {
        static_cast<float2*>(dst.partial[to])[at] = v;
    }
}

template<int R, bool Half>
static __global__ void sum_shard(const void* parts, float2* dst, int shard, unsigned* error) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= shard) return;
    float2 sum{};
    #pragma unroll
    for (int g=0; g<R; ++g) {
        float2 v;
        if constexpr (Half) v = __half22float2(static_cast<const __half2*>(parts)[g*shard+i]);
        else v = static_cast<const float2*>(parts)[g*shard+i];
        if (g == 0) sum = v;
        else { sum.x += v.x; sum.y += v.y; }
    }
    if (!(isfinite(sum.x) && isfinite(sum.y))) atomicOr(error,2u);
    dst[i] = sum;
}

static __global__ void pack(Dma d, int pairs) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= pairs) return;
    auto v = reinterpret_cast<float2*>(d.x)[i];
    if (!(fabsf(v.x) <= 65504.f && fabsf(v.y) <= 65504.f)) atomicOr(d.error, 2u);
    d.send[i] = __floats2half2_rn(v.x, v.y);
}

template<int R>
static __global__ void reduce(Dma d, int rank, int shard) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= shard) return;
    float2 s = {};
    #pragma unroll
    for (int j = 0; j < R; ++j) {
        const auto h = (j == rank ? d.send : d.recv)[j * shard + i];
        const auto v = __half22float2(h);
        s.x += v.x;
        s.y += v.y;
    }
    if (!(fabsf(s.x) <= 65504.f && fabsf(s.y) <= 65504.f)) atomicOr(d.error, 2u);
    d.out[rank * shard + i] = __floats2half2_rn(s.x, s.y);
}

static __global__ void unpack(Dma d, int pairs) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < pairs) reinterpret_cast<float2*>(d.x)[i] = __half22float2(d.out[i]);
}

template<int R>
inline void prefill(Dma* p, int count) {
    static_assert(R == 2 || R == 4);
    if (count <= 0 || count % (2 * R)) throw std::invalid_argument("invalid peer DMA extent");
    Restore restore;
    const int pairs = count / 2, shard = pairs / R, grid = (pairs + threads - 1) / threads;
    const size_t bytes = shard * sizeof(__half2);
    for (int g = 0; g < R; ++g) {
        check(cudaSetDevice(g), "pack rank");
        pack<<<grid, threads, 0, p[g].stream>>>(p[g], pairs);
        for (int k = 1; k < R; ++k) {
            int dst = (g + k) % R;
            check(cudaMemcpyPeerAsync(p[dst].recv + g * shard, dst, p[g].send + dst * shard,
                                      g, bytes, p[g].stream), "scatter");
        }
        check(cudaEventRecord(p[g].sent, p[g].stream), "sent");
    }
    for (int g = 0; g < R; ++g) {
        check(cudaSetDevice(g), "reduce rank");
        for (int j = 0; j < R; ++j) if (j != g)
            check(cudaStreamWaitEvent(p[g].stream, p[j].sent, 0), "wait scatter");
        reduce<R><<<(shard + threads - 1) / threads, threads, 0, p[g].stream>>>(p[g], g, shard);
        for (int k = 1; k < R; ++k) {
            int dst = (g + k) % R;
            check(cudaMemcpyPeerAsync(p[dst].out + g * shard, dst, p[g].out + g * shard,
                                      g, bytes, p[g].stream), "gather");
        }
        check(cudaEventRecord(p[g].gathered, p[g].stream), "gathered");
    }
    for (int g = 0; g < R; ++g) {
        check(cudaSetDevice(g), "unpack rank");
        for (int j = 0; j < R; ++j) if (j != g)
            check(cudaStreamWaitEvent(p[g].stream, p[j].gathered, 0), "wait gather");
        unpack<<<grid, threads, 0, p[g].stream>>>(p[g], pairs);
        check(cudaPeekAtLastError(), "unpack");
    }
}

}  // namespace strata::hy4_flash::peer
