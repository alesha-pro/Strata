#include "profile.hpp"
// SPDX-License-Identifier: MIT
// Single host scheduler, one compute stream per CUDA rank. The trunk remains
// on visible device 0. Only projections and routed experts leave that device.
#include "peer_team.hpp"
#include "peer_attention.cuh"
#include "prefill_profile.hpp"
#include "peer_plan.hpp"
#include "peer_reduce.cuh"
#include "pgemm/dense_gemm.hpp"
#include "../moe/expert_predictor.h"
#include "strata/hy4flash_gguf/attention.hpp"
#include "strata/hy4flash_gguf/indexer.hpp"
#include "strata/hy4flash_gguf/cpu_experts.hpp"
#include "strata/hy4flash_gguf/own_decode.hpp"
#include "strata/hy4flash_gguf/own.hpp"
#ifdef STRATA_HY41_SM86_MOE
#include "own/hy41_moe.hpp"
#endif
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <future>
#include <sstream>

namespace strata::hy4_flash::peer {
namespace {
constexpr int max_tile = 8192, fallback_tile = 256, window = 9;

bool use_sm86(const Layer& l) {
#ifdef STRATA_HY41_SM86_MOE
    return sm86::bytes(l.type[0]) && sm86::bytes(l.type[2]);
#else
    (void) l;
    return false;
#endif
}

void select(int g) { check(cudaSetDevice(g), "select EP rank"); }

struct Arena {
    int rank = -1;
    cudaStream_t stream{};
    cudaEvent_t ready{}, done{};
    std::vector<void*> device, host;
    std::vector<cudaGraphExec_t> graphs;
    std::vector<cudaEvent_t> events;
    template<class T> T* alloc(size_t n, bool pinned = false, bool mapped = false) {
        T* ptr = nullptr;
        if (n == 0) return nullptr;
        if (pinned) check(cudaHostAlloc(&ptr, n * sizeof(T), cudaHostAllocPortable |
                                        (mapped ? cudaHostAllocMapped : 0)), "EP pinned memory");
        else {
            const auto status = cudaMalloc(&ptr, n * sizeof(T));
            if (status != cudaSuccess) {
                size_t free = 0, total = 0;
                cudaMemGetInfo(&free,&total);
                std::fprintf(stderr,"HY4_FLASH_EP_ALLOC rank=%d requested=%zu free=%zu total=%zu\n",
                             rank,n*sizeof(T),free,total);
                check(status, "EP VRAM");
            }
        }
        (pinned ? host : device).push_back(ptr);
        return ptr;
    }
    void open(int g) {
        select(rank = g);
        check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "EP stream");
        check(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming), "EP ready");
        check(cudaEventCreateWithFlags(&done, cudaEventDisableTiming), "EP done");
    }
    ~Arena() {
        if (rank < 0) return;
        int prev = 0;
        cudaGetDevice(&prev);
        cudaSetDevice(rank);
        if (stream) cudaStreamSynchronize(stream);
        for (auto graph : graphs) cudaGraphExecDestroy(graph);
        for (auto event : events) cudaEventDestroy(event);
        if (ready) cudaEventDestroy(ready);
        if (done) cudaEventDestroy(done);
        if (stream) cudaStreamDestroy(stream);
        for (auto p : device) cudaFree(p);
        for (auto p : host) cudaFreeHost(p);
        cudaSetDevice(prev);
    }
};

struct Local {
    ExpertGroup hot{};
    int32_t *slots{}, *cold_slots{};
    uint8_t *cold{}, *planes{}, *mapped{};
    int32_t *live{}, *host{}, *selected{};
    int extra = 0;
    size_t cold_bytes{};
    cudaGraphExec_t graph[window+1]{};
};

struct Block {
    Layer layer{};
    Placement plan;
    int* placement = nullptr;
    std::array<float, experts> heat{};
    cpu::NativeFmt fmt{};
    Local local[4];
    bool partial{};
    bool live_pending{};
    struct Forecast {
        int32_t *host{}, *device{};
        uint8_t* planes{};
        cudaEvent_t ready{};
        uint32_t epoch{};
    } forecast;
};

struct Rank : Arena {
    struct Replica {
        char* weights{};
        char* cache{};
        size_t capacity{};
        uint64_t epoch{};
        int end{};
        bool loaded{}, latent_loaded{}, linear{};
    };
    std::map<int,Replica> replica;
    struct IndexPool {
        char* rows{};
        const void* source{};
        size_t capacity{};
        uint64_t epoch{};
        int end{}, live{}, format{};
    };
    std::map<int,IndexPool> pools;
    int32_t *ids{}, *index{};
    float *input{}, *weights{}, *parts{}, *gate{}, *up{}, *projection{};
    uint8_t *q{}, *hidden{}, *staging{};
    std::map<std::pair<int,bool>, void*> projections;
    std::unique_ptr<pgemm::DenseGemm> wo;
    std::map<int, uint8_t*> wo_weights;
    std::map<int, uint8_t*> qb_weights;
    std::map<int, char*> head_weights;
    std::pair<char*, size_t> head_work{}, head_kv{};
    cudaEvent_t sent{}, gathered{};
    cudaStream_t copy{}, peer_copy{};
    cudaEvent_t staged{}, consumed{};
    int pending = -1;
#ifdef STRATA_HY41_SM86_MOE
    void* sm_scratch{};
#endif
    ~Rank() {
        int prev = 0;
        if (rank < 0) return;
        cudaGetDevice(&prev);
        cudaSetDevice(rank);
        if (wo) {
            cudaStreamSynchronize(stream);
            wo.reset();
        }
        if (copy) {
            cudaStreamSynchronize(copy);
            cudaStreamDestroy(copy);
        }
        if (peer_copy) {
            cudaStreamSynchronize(peer_copy);
            cudaStreamDestroy(peer_copy);
        }
        if (staged) cudaEventDestroy(staged);
        if (consumed) cudaEventDestroy(consumed);
        if (sent) cudaEventDestroy(sent);
        if (gathered) cudaEventDestroy(gathered);
        cudaSetDevice(prev);
    }
};

ExpertGroup group(const Layer& l, const uint8_t* p, int count) {
    return {p, l.stride[0], p + count*l.stride[0], l.stride[1],
            p + count*(l.stride[0]+l.stride[1]), l.stride[2], nullptr};
}

__global__ void route(const int32_t* ids, const int32_t* slots, int32_t* out, int entries,
                      unsigned* error) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= entries) return;
    int id = ids[i];
    if (unsigned(id) >= experts) { atomicOr(error, 4u); out[i] = -1; }
    else out[i] = slots[id];
}

__global__ void replicate(const float* x, float* y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = x[(i / (dim*picks))*dim + i % dim];
}

__global__ void add_cpu(float* sum, const uint16_t* cpu, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) sum[i] += __half2float(__ushort_as_half(cpu[i]));
}

__global__ void add_forecast(float* sum, const float* extra, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) sum[i] += extra[i];
}

__global__ void put_rows(float* dst, const float* src, int offset, int cols, int width, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[(i / width)*cols + offset + i % width] = src[i];
}

// Publish one packed Q8 image. Rank zero reads its original image. The
// existing graph fork after this launch orders the remote MMVQ readers,
// including the first replay after a prompt of a different width.
template<int R> struct ProjectionInputs { uint4* remote[R-1]; };
template<int R> struct RankErrors { const unsigned* words[R]; };
template<int R>
__global__ void collect_status(RankErrors<R> ranks, unsigned* host) {
    const unsigned i = threadIdx.x;
    if (i < R) host[i] = *ranks.words[i];
}
// A query broadcast has room for its per-row and per-head metadata
// behind the latent. Keep these small, heavily reread arrays local to
// each shard, including when a captured verifier changes position.
struct QueryMeta {
    const int32_t *positions, *lengths, *groups;
    const float* sinks;
    int rows, heads;
};
template<int R, bool query = false>
__global__ void publish_projection(ProjectionInputs<R> dst, const uint4* src, int vectors,
                                   QueryMeta meta) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= vectors) return;
    const uint4 v = src[i];
    #pragma unroll
    for (int g = 0; g < R-1; ++g) {
        dst.remote[g][i] = v;
        if constexpr (query) {
            const int m = meta.rows, h = meta.heads;
            int32_t* p = reinterpret_cast<int32_t*>(dst.remote[g] + vectors);
            if (i < m) p[i] = meta.positions[i];
            if (meta.lengths && i < (meta.groups ? m : 1)) p[m+i] = meta.lengths[i];
            if (meta.groups && i < h*m) p[2*m+i] = meta.groups[i];
            if (meta.sinks && i < h) p[2*m+h*m+i] = __float_as_int(meta.sinks[(g+1)*h+i]);
        }
    }
    __threadfence_system();
}

template<int R> struct Inputs {
    float* x[R];
    int32_t* ids[R];
    float* weights[R];
};

__global__ void publish_routes(int4* dst, float4* values, const int4* ids, const float4* weights, int vectors) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < vectors) {
        dst[i] = ids[i];
        values[i] = weights[i];
    }
}

// Publish all three small inputs in one launch on the producer. The following
// event is the acquire boundary on peer streams. The model's scratch buffers
// are 16-byte aligned and both 1536 and top-16 divide into complete words.
template<int R>
__global__ void publish(Inputs<R> dst, const float* x, const int32_t* ids, const float* weights, int m) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= m*dim/4) return;
    float4 v = reinterpret_cast<const float4*>(x)[i];
    #pragma unroll
    for (int g = 0; g < R; ++g) {
        reinterpret_cast<float4*>(dst.x[g])[i] = v;
        if (i < m*picks/4) {
            reinterpret_cast<int4*>(dst.ids[g])[i] = reinterpret_cast<const int4*>(ids)[i];
            reinterpret_cast<float4*>(dst.weights[g])[i] = reinterpret_cast<const float4*>(weights)[i];
        }
    }
}

// The prompt already has the cold planes in VRAM. Seed decode slots
// from the tail without a synchronous visit to the host router.
__global__ void warm_slots(const int* ids, int n, const int* hot, const int* cold,
                           int* live, int* selected, int first, int capacity) {
    const int e = threadIdx.x;
    live[e] = hot[e];
    if (e < capacity) selected[e] = -1;
    __syncthreads();
    if (e) return;
    int used = 0;
    for (int i = n - 1; i >= 0 && i >= n - 512 && used < capacity; --i) {
        const int id = ids[i];
        if (cold[id] < 0 || live[id] >= 0) continue;
        live[id] = first + used;
        selected[used++] = cold[id];
    }
}

__global__ void warm_copy(const int* selected, const uint4* cold, uint4* slots, int count) {
    const int src = selected[blockIdx.y];
    if (src < 0) return;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += blockDim.x * gridDim.x)
        slots[blockIdx.y * count + i] = cold[src * count + i];
}

template<int R> class Group final : public Team {
    Rank a[R];
    Inputs<R> inputs{};
    // A smaller exchange may start while the previous split is retiring.
    // Keep packet banks and replay epochs independent across the layouts.
    Mailbox<R> box[R]{}, small_box[R]{};
    unsigned *status_host{}, *status_dev{};
    int reported_heads = 0;
    static constexpr int mirror_layers = 128;
    int* mirror_cursors = nullptr;
    int previous_base = -1;
    bool mirror_active = false;
    std::map<int,bool> mirror_plan;
    std::pair<unsigned*, size_t> visible_slots{};
    bool reported_wo = false;
    struct SequenceLayout {
        size_t bytes[9]{}, matrix{}, capacity{};
        int rows{};
        bool ready{};
    };
    std::map<int,SequenceLayout> sequences;
    size_t sequence_reserve[R]{};
    bool ordered = false;
    bool mapped_checks = false;
    bool root = false;
    float* gathered = nullptr;
    size_t grouped_rows = 0, live_hits = 0;
    int live_slots = 0;
    Dma dma[R]{};
    std::map<int, Block> blocks;
    std::unique_ptr<CpuExperts> pool;
    std::unique_ptr<strata::moe::ExpertPredictor> predictor;
    int look_slots = 0;
    int32_t* ids_host{};
    float *input_host{}, *weights_host{};
    uint16_t *sums_host{}, *cpu_dev{};
    Stats stats;
    bool timing = false;
    std::unique_ptr<PrefillProfile::Series> routed;
    bool tp = true;
    bool direct_tp = false;
    bool packed_dma = false;
    int striped_dma = 0;
    Stripes<R> stripes{};
    Steps<R> steps{};
    bool stepping = false;
    bool ordered_window = false;
    bool graph_return = false;
    bool compact_fold = false;
#ifdef STRATA_HY41_SM86_MOE
    sm86::PeerTargets targets{};
#endif
    bool prefetch = false;
    int tile = max_tile;

    void init_rank(int g, size_t stage, bool fallback) {
        Rank& r = a[g];
        select(g);
        // A single aligned DMA packet for prefill, with a variable-length
        // activation tail. Stable addresses are also used by decode graphs.
        auto* packet = r.alloc<float>(tile*(dim + 2*picks));
        r.ids = reinterpret_cast<int32_t*>(packet);
        r.weights = packet + tile*picks;
        r.input = packet + tile*2*picks;
        if (root && !g) {
            check(cudaMemset(packet, 0, tile*2*picks*sizeof(float)), "EP packet padding");
            gathered = r.alloc<float>((R-1)*tile*dim);
        }
        inputs.x[g] = r.input;
        inputs.weights[g] = r.weights;
        inputs.ids[g] = r.ids;
        r.parts = r.alloc<float>(tile*dim*picks);
        if (fallback) {
            r.index = r.alloc<int32_t>(tile*picks);
            r.gate = r.alloc<float>(fallback_tile*dim*picks);
            r.up = r.alloc<float>(fallback_tile*dim*picks);
            r.q = r.alloc<uint8_t>(own::act_size(dim,fallback_tile*picks));
            r.hidden = r.alloc<uint8_t>(own::act_size(dim,fallback_tile*picks));
        } else {
            // Only the window's output projection uses the Q8 input buffer.
            r.q = r.alloc<uint8_t>(own::act_size(16384,window));
        }
        r.staging = r.alloc<uint8_t>(stage);
        if ((prefetch || live_slots || (!g && predictor)) && stage) {
            check(cudaStreamCreateWithFlags(&r.copy, cudaStreamNonBlocking), "EP cold DMA");
            check(cudaEventCreateWithFlags(&r.staged, cudaEventDisableTiming), "EP cold ready");
            check(cudaEventCreateWithFlags(&r.consumed, cudaEventDisableTiming), "EP cold consumed");
        }
        r.projection = r.alloc<float>(window*3072/R);
#ifdef STRATA_HY41_SM86_MOE
        r.sm_scratch = r.alloc<uint8_t>(sm86::scratch(tile));
        targets.rank[g] = {r.input,r.ids,r.weights};
#endif
        auto& b = box[g];
        b.epoch = r.alloc<unsigned>(max_blocks);
        b.error = r.alloc<unsigned>(1);
        check(cudaMemset(b.epoch, 0, max_blocks*sizeof(unsigned)), "EP epochs");
        check(cudaMemset(b.error, 0, sizeof(unsigned)), "EP error");
        auto* inbox = r.alloc<Word>(2*R*max_pairs);
        check(cudaMemset(inbox, 0, 2*R*max_pairs*sizeof(Word)), "EP mailbox");
        for (auto& other : box) other.inbox[g] = inbox;
        if constexpr (R == 4) {
            auto& small = small_box[g];
            small.epoch = r.alloc<unsigned>(max_blocks);
            small.error = b.error;
            check(cudaMemset(small.epoch, 0, max_blocks*sizeof(unsigned)), "peer epochs");
            auto* packets = r.alloc<Word>(2*R*max_pairs);
            check(cudaMemset(packets, 0, 2*R*max_pairs*sizeof(Word)), "peer mailbox");
            for (auto& other : small_box) other.inbox[g] = packets;
        }
        check(cudaEventCreateWithFlags(&r.sent, cudaEventDisableTiming), "scatter event");
        check(cudaEventCreateWithFlags(&r.gathered, cudaEventDisableTiming), "gather event");
        if (g && root) {
            const char* v = std::getenv("STRATA_HY4_FLASH_EP_DMA");
            if (v && std::atoi(v))
                check(cudaStreamCreateWithFlags(&r.peer_copy, cudaStreamNonBlocking), "EP peer DMA stream");
        }
        if (striped_dma) {
            stripes.packet[g] = reinterpret_cast<uint4*>(r.ids);
            stripes.partial[g] = r.alloc<char>(size_t(tile)*dim*(striped_dma == 3 ? 2 : 4));
        }
        // Root and ordered reductions never pack the legacy FP16 ring.
        const bool ring = !root && !ordered;
        dma[g] = {ring ? r.alloc<__half2>(tile*dim/2) : nullptr,
                  ring ? r.alloc<__half2>(tile*dim/2) : nullptr,
                  ring ? r.alloc<__half2>(tile*dim/2) : nullptr, r.sent, r.gathered, r.stream,
                  r.alloc<float>(tile*dim), b.error};
        check(cudaDeviceSynchronize(), "EP setup");
    }

    // Register one read-only GGUF plane at a time. Submit the expert copies
    // directly to their final slots while the other ranks' DMA engines run.
    // No additional in-RAM copy of the expert tensors is needed.
    void upload_direct() {
        bool pin = true;
        size_t pinned = 0;
        uint8_t* dst[R]{};
        uint8_t* cold[R]{};
        for (auto& it : blocks) {
            auto& b = it.second;
            const auto& l = b.layer;
            for (int g = 0; g < R; ++g) {
                select(g);
                auto& local = b.local[g];
                const int hot = b.plan.resident[g];
                const size_t bytes = hot*(l.stride[0]+l.stride[1]+l.stride[2]);
                dst[g] = local.planes = a[g].template alloc<uint8_t>(bytes);
                local.hot = group(l, dst[g], hot);
                local.slots = a[g].template alloc<int32_t>(experts);
                Map slots;
                for (int e = 0; e < experts; ++e)
                    slots[e] = b.plan.owner[e] == g ? b.plan.slot[e] : -1;
                check(cudaMemcpy(local.slots, slots.data(), sizeof(slots), cudaMemcpyHostToDevice),
                      "EP direct map");
                if (b.plan.staged[g]) {
                    local.cold_bytes = size_t(b.plan.staged[g])*(l.stride[0]+l.stride[1]+l.stride[2]);
                    cold[g] = local.cold = a[g].template alloc<uint8_t>(local.cold_bytes, true, mapped_checks);
                    local.cold_slots = a[g].template alloc<int32_t>(experts);
                    for (int e = 0; e < experts; ++e)
                        slots[e] = b.plan.owner[e] == g && b.plan.slot[e] < 0 ? -1-b.plan.slot[e] : -1;
                    check(cudaMemcpy(local.cold_slots, slots.data(), sizeof(slots), cudaMemcpyHostToDevice),
                          "EP direct cold map");
                }
                stats.slots += hot;
                stats.bytes += bytes;
            }
            for (int k = 0; k < 3; ++k) {
                select(0);
                const size_t bytes = l.stride[k];
                auto* base = const_cast<uint8_t*>(l.data[k]);
                if (pin) {
                    const auto rc = cudaHostRegister(base, bytes*experts,
                                                     cudaHostRegisterPortable | cudaHostRegisterReadOnly);
                    if (rc == cudaErrorMemoryAllocation || rc == cudaErrorNotSupported ||
                        rc == cudaErrorInvalidValue || rc == cudaErrorHostMemoryAlreadyRegistered) {
                        std::fprintf(stderr, "HY4_FLASH_EP_UPLOAD pageable=1 reason=%s\n", cudaGetErrorString(rc));
                        (void)cudaGetLastError();
                        pin = false;
                    } else {
                        check(rc, "EP direct register");
                        pinned += bytes*experts;
                    }
                }
                try {
                    for (int g = 0; g < R; ++g) {
                        select(g);
                        for (int e = 0; e < experts; ++e) if (b.plan.owner[e] == g) {
                            const int id = b.plan.slot[e];
                            if (id >= 0)
                                check(cudaMemcpyAsync(dst[g]+bytes*id, base+bytes*e, bytes,
                                                      cudaMemcpyHostToDevice, a[g].stream), "EP direct expert");
                            else
                                std::memcpy(cold[g] + bytes*(-1-id), base+bytes*e, bytes);
                        }
                        dst[g] += bytes*b.plan.resident[g];
                        if (b.plan.staged[g]) cold[g] += bytes*b.plan.staged[g];
                    }
                    for (int g = R-1; g >= 0; --g) {
                        select(g);
                        check(cudaStreamSynchronize(a[g].stream), "EP direct wait");
                    }
                } catch (...) {
                    for (int g = R-1; g >= 0; --g) {
                        cudaSetDevice(g);
                        cudaStreamSynchronize(a[g].stream);
                    }
                    if (pin) cudaHostUnregister(base);
                    throw;
                }
                if (pin) check(cudaHostUnregister(base), "EP direct unregister");
            }
        }
        std::fprintf(stderr, "HY4_FLASH_EP_UPLOAD direct=1 registered_bytes=%zu\n", pinned);
    }

    // One worker per device for fully resident models. Keep both the GGUF
    // mapping and the rank's staging area alive until the last DMA drains.
    void upload_resident(int g, size_t total) {
        select(g);
        Rank& r = a[g];
        auto* next = r.alloc<uint8_t>(total);
        auto* maps = r.alloc<int32_t>(blocks.size()*experts);
        size_t largest = 0;
        for (const auto& it : blocks)
            for (size_t n : it.second.layer.stride)
                largest = std::max(largest, n*it.second.plan.resident[g]);
        struct Plane {
            uint8_t* ptr = nullptr;
            ~Plane() { if (ptr) cudaFreeHost(ptr); }
        } plane;
        check(cudaHostAlloc(&plane.ptr, largest, cudaHostAllocDefault), "EP upload staging");
        for (auto& it : blocks) {
            auto& b = it.second;
            auto& local = b.local[g];
            const int hot = b.plan.resident[g];
            local.planes = next;
            local.hot = group(b.layer, next, hot);
            local.slots = maps;
            Map slots;
            slots.fill(-1);
            for (int k = 0; k < 3; ++k) {
                const size_t n = b.layer.stride[k];
                for (int e = 0; e < experts; ++e) if (b.plan.owner[e] == g) {
                    slots[e] = b.plan.slot[e];
                    std::memcpy(plane.ptr + n*slots[e], b.layer.data[k] + n*e, n);
                }
                check(cudaMemcpyAsync(next, plane.ptr, n*hot, cudaMemcpyHostToDevice,
                                      r.stream), "EP resident weights");
                check(cudaStreamSynchronize(r.stream), "EP upload completion");
                next += n*hot;
            }
            check(cudaMemcpy(maps, slots.data(), sizeof(slots), cudaMemcpyHostToDevice), "EP resident map");
            maps += experts;
        }
    }

    void upload(Block& b, int g, uint8_t* packed, int workers) {
        Rank& r = a[g];
        auto& local = b.local[g];
        const auto& l = b.layer;
        const auto& plan = b.plan;
        const int hot = plan.resident[g], cold = plan.staged[g];
        const size_t bytes = l.stride[0] + l.stride[1] + l.stride[2];
        select(g);
        local.extra = std::min(cold, live_slots);
        const int capacity = hot + local.extra;
        auto* dev = local.planes = r.alloc<uint8_t>(capacity * bytes);
        local.hot = group(l, dev, capacity);
        local.cold_bytes = cold * bytes;
        local.cold = r.alloc<uint8_t>(local.cold_bytes, true, mapped_checks);
        Map hs, cs;
        hs.fill(-1); cs.fill(-1);
        if (packed) {
            // The plan assigns disjoint, dense slots within each rank. Pack all
            // three planes in the same byte layout as the serial upload below.
            auto fill = [&](int lane) {
                for (int e = lane; e < experts; e += workers) if (plan.owner[e] == g) {
                    const int s = plan.slot[e];
                    const int pos = s >= 0 ? s : -1-s;
                    (s >= 0 ? hs : cs)[e] = pos;
                    auto* dst = s >= 0 ? packed : local.cold;
                    const auto size = s >= 0 ? hot : cold;
                    for (int k = 0; k < 3; ++k) {
                        const size_t n = l.stride[k];
                        std::memcpy(dst + n*pos, l.data[k] + n*e, n);
                        dst += n*size;
                    }
                }
            };
            std::vector<std::future<void>> jobs;
            for (int t = 1; t < workers; ++t) jobs.push_back(std::async(std::launch::async, fill, t));
            fill(0);
            for (auto& job : jobs) job.get();
            if (hot && capacity == hot) {
                check(cudaMemcpy(dev, packed, hot*bytes, cudaMemcpyHostToDevice), "EP packed weights");
            } else if (hot) {
                // Reserve the extra live slots at the end of each device plane.
                size_t off = 0;
                for (int k = 0; k < 3; ++k) {
                    const size_t n = l.stride[k];
                    check(cudaMemcpy(dev + capacity*off, packed + hot*off, hot*n,
                                     cudaMemcpyHostToDevice), "EP packed plane");
                    off += n;
                }
            }
        } else {
            std::vector<uint8_t> plane;
            size_t off = 0;
            for (int k = 0; k < 3; ++k) {
                const size_t n = l.stride[k];
                plane.resize(hot * n);
                for (int e = 0; e < experts; ++e) if (plan.owner[e] == g) {
                    int s = plan.slot[e];
                    if (s >= 0) {
                        hs[e] = s;
                        std::memcpy(plane.data() + n*s, l.data[k] + n*e, n);
                    } else {
                        cs[e] = -1-s;
                        std::memcpy(local.cold + cold*off + n*cs[e], l.data[k] + n*e, n);
                    }
                }
                check(cudaMemcpy(dev + capacity*off, plane.data(), hot*n, cudaMemcpyHostToDevice), "EP weights");
                off += n;
            }
        }
        local.slots = r.alloc<int32_t>(experts);
        check(cudaMemcpy(local.slots, hs.data(), sizeof(hs), cudaMemcpyHostToDevice), "hot map");
        if (local.extra) {
            local.host = r.alloc<int32_t>(experts, true);
            local.live = r.alloc<int32_t>(experts);
            local.selected = r.alloc<int32_t>(local.extra);
            std::copy(hs.begin(), hs.end(), local.host);
            check(cudaMemcpy(local.live, local.host, sizeof(hs), cudaMemcpyHostToDevice), "EP live map");
        }
        if (cold) {
            local.cold_slots = r.alloc<int32_t>(experts);
            check(cudaMemcpy(local.cold_slots, cs.data(), sizeof(cs), cudaMemcpyHostToDevice), "cold map");
        }
        stats.slots += hot;
        stats.bytes += capacity * bytes;
    }

    void warm(Block& b, int g, int count) {
        auto& v = b.local[g];
        auto& r = a[g];
        const int hot = b.plan.resident[g], cold = b.plan.staged[g];
        warm_slots<<<1,experts,0,r.stream>>>(r.ids, count, v.slots, v.cold_slots,
                                            v.live, v.selected, hot, v.extra);
        size_t off = 0;
        for (size_t n : b.layer.stride) {
            auto* dst = v.planes + off*(hot+v.extra) + hot*n;
            warm_copy<<<dim3(128,v.extra),256,0,r.stream>>>(v.selected,
                reinterpret_cast<const uint4*>(r.staging + off*cold),
                reinterpret_cast<uint4*>(dst), int(n/16));
            off += n;
        }
        check(cudaMemcpyAsync(v.host, v.live, sizeof(Map), cudaMemcpyDeviceToHost, r.stream), "EP warm map");
    }

    // The CPU mask for this step has already consumed the previous map.
    // Fence each rank's graph before replacing a slot. finish() drains the
    // copy streams before the next step reads either map.
    void promote(Block& b, int count, cudaStream_t main) {
        for (auto& h : b.heat) h *= 0.94f;
        for (int i = 0; i < count; ++i) b.heat[ids_host[i]] += 1.f;
        for (int g = 0; g < R; ++g) {
            auto& v = b.local[g];
            if (!v.extra) continue;
            const int hot = b.plan.resident[g], cold = b.plan.staged[g];
            int best = -1, victim = -1, used = 0;
            for (int e = 0; e < experts; ++e) {
                if (b.plan.owner[e] != g || b.plan.slot[e] >= 0) continue;
                if (v.host[e] >= 0) {
                    ++used;
                    if (victim < 0 || b.heat[e] < b.heat[victim]) victim = e;
                } else if (best < 0 || b.heat[e] > b.heat[best]) best = e;
            }
            if (best < 0 || b.heat[best] < 1.f) continue;
            int slot = hot + used;
            if (used == v.extra) {
                if (b.heat[best] <= b.heat[victim] + 0.5f) continue;
                slot = v.host[victim];
                v.host[victim] = -1;
            }
            auto& r = a[g];
            select(g);
            check(cudaEventRecord(r.consumed, g ? r.stream : main), "EP live consumer");
            check(cudaStreamWaitEvent(r.copy, r.consumed, 0), "EP live reuse");
            size_t off = 0;
            for (size_t n : b.layer.stride) {
                const auto* src = v.cold + off*cold + (-1-b.plan.slot[best])*n;
                auto* dst = v.planes + off*(hot+v.extra) + slot*n;
                check(cudaMemcpyAsync(dst, src, n, cudaMemcpyHostToDevice, r.copy), "EP promotion");
                off += n;
            }
            v.host[best] = slot;
            check(cudaMemcpyAsync(v.live, v.host, sizeof(Map), cudaMemcpyHostToDevice, r.copy), "EP live table");
            ++stats.promotions;
            stats.live_bytes += off;
        }
        select(0);
    }

    void compute(int g, const Layer& l, const ExpertGroup& w, const int32_t* map, int rows, bool packed) {
        auto& r = a[g];
        auto s = r.stream;
        int count = picks*rows, n = dim*count;
#ifdef STRATA_HY41_SM86_MOE
        if (use_sm86(l)) {
            if (packed) {
                sm86::run_packed(w, l.type[0], l.type[2], r.input, r.ids, map, r.parts, rows,
                                 l.clamp, r.sm_scratch, s);
                return;
            }
            sm86::run(w, l.type[0], l.type[2], r.input, r.ids, map, ordered ? a[0].parts : r.parts, rows,
                      l.clamp, r.sm_scratch, s);
            return;
        }
#endif
        route<<<(count+255)/256,256,0,s>>>(r.ids, map, r.index, count, box[g].error);
        // Skip negative slots in all three matvecs. No rank reads a fraction
        // of another rank's expert or issues its dot products.
        const size_t stride = own::act_size(dim, 1);
        if (rows == 1) own::quantize_act(r.input, r.q, dim, 1, s);
        else {
            replicate<<<(n+255)/256,256,0,s>>>(r.input, r.gate, n);
            own::quantize_act(r.gate, r.q, dim, count, s);
        }
        if (!own::mmvq_grouped_pair(l.type[0], w.gate, w.gate_stride, w.up, w.up_stride,
                                     r.q, rows == 1 ? 0 : stride, r.gate, r.up, dim, dim, count, s, r.index, rows))
            throw std::runtime_error("EP: unsupported gate/up");
        own::swiglu_clamp_quantize_act_masked(r.gate, r.up, r.hidden, dim, count, l.clamp, r.index, s);
        own::mmvq_grouped(l.type[2], w.down, w.down_stride, r.hidden, stride, r.parts,
                          dim, dim, count, s, r.index);
    }

    void init_forecasts() {
        strata::moe::PredictorConfig cfg;
        if (!strata::moe::ExpertPredictor::config_from_env(cfg) || !cfg.enable_prefetch ||
            !cfg.max_prefetch_per_layer) return;
        select(0);
        std::string error;
        predictor = std::make_unique<strata::moe::ExpertPredictor>();
        if (!predictor->load(cfg.weights_path, cfg, error)) throw std::runtime_error(error);
        const auto& h = predictor->header();
        if (h.hidden_dim != 3072 || h.n_experts != experts ||
            h.variant != uint32_t(strata::moe::PredictorVariant::CrossLayerMLP))
            throw std::invalid_argument("EP requires a 3072x512 ExpertNet cross-layer model");
        // Keep prediction storage separate from both the immutable rank
        // weights and the prompt staging area. Cap the additional VRAM.
        look_slots = std::min(2, cfg.max_prefetch_per_layer);
        for (auto& entry : blocks) {
            auto& b = entry.second;
            if (!use_sm86(b.layer)) throw std::invalid_argument("EP ExpertNet needs SM86 MoE planes");
            auto& f = b.forecast;
            const auto* n = b.layer.stride;
            f.planes = a[0].template alloc<uint8_t>(look_slots * (n[0]+n[1]+n[2]));
            f.host = a[0].template alloc<int32_t>(experts, true);
            f.device = a[0].template alloc<int32_t>(experts);
            check(cudaEventCreateWithFlags(&f.ready, cudaEventDisableTiming), "EP prediction event");
            a[0].events.push_back(f.ready);
        }
        std::fprintf(stderr, "HY4_FLASH_EP_EXPERTNET slots_per_layer=%d\n", look_slots);
    }

    // Called after the source layer's CPU-input fence. It also fences all
    // earlier consumers of a destination from the preceding forward pass.
    void queue_forecast(int dst) {
        auto it = blocks.find(dst);
        if (it == blocks.end()) return;
        auto& b = it->second;
        auto& f = b.forecast;
        if (f.epoch) {
            const auto state = cudaEventQuery(f.ready);
            if (state == cudaErrorNotReady) return;
            check(state, "EP prediction reuse");
        }
        int count = 0, ids[strata::moe::kExpertNetMaxTopK];
        float prob[strata::moe::kExpertNetMaxTopK];
        uint32_t epoch = 0;
        if (!predictor->poll_prediction(dst, f.epoch, epoch, count, ids, prob)) return;
        int loaded = 0;
        std::fill_n(f.host, experts, -1);
        for (int i = 0; i < count && loaded < look_slots; ++i) {
            const int e = ids[i];
            if (unsigned(e) >= experts || b.plan.slot[e] >= 0 || f.host[e] >= 0 ||
                !(prob[i] >= predictor->config().prob_threshold)) continue;
            const int g = b.plan.owner[e], slot = -1 - b.plan.slot[e];
            if (b.local[g].host && b.local[g].host[e] >= 0) continue;
            size_t offset = 0;
            for (size_t n : b.layer.stride) {
                const auto* from = b.local[g].cold + b.plan.staged[g]*offset + slot*n;
                auto* to = f.planes + look_slots*offset + loaded*n;
                check(cudaMemcpyAsync(to, from, n, cudaMemcpyHostToDevice, a[0].copy), "EP forecast");
                stats.forecast_bytes += n;
                offset += n;
            }
            f.host[e] = loaded++;
            ++stats.forecast_uploads;
        }
        check(cudaMemcpyAsync(f.device, f.host, experts*sizeof(int32_t), cudaMemcpyHostToDevice,
                              a[0].copy), "EP forecast map");
        check(cudaEventRecord(f.ready, a[0].copy), "EP prediction ready");
        f.epoch = epoch;
    }

    bool cpu_misses(const Block& b, int rows, bool& extra, cudaStream_t main) {
        std::string err;
        uint32_t masks[window]{};
        int misses = 0;
        const auto& f = b.forecast;
        const auto state = f.epoch ? cudaEventQuery(f.ready) : cudaErrorNotReady;
        if (state != cudaErrorNotReady) check(state, "EP forecast readiness");
        for (int t = 0; t < rows; ++t) {
            for (int j = 0; j < picks; ++j) {
                const int e = ids_host[t*picks+j];
                if (unsigned(e) >= experts) throw std::runtime_error("EP: router id out of range");
                if (b.plan.slot[e] >= 0) continue;
                const auto& owner = b.local[b.plan.owner[e]];
                if (owner.host && owner.host[e] >= 0) {
                    ++live_hits;
                    // A forecast may survive a promotion. Exclude duplicate
                    // owners before executing any other forecast from this map.
                    if (state == cudaSuccess) f.host[e] = -1;
                    continue;
                }
                if (state == cudaSuccess && f.host[e] >= 0) {
                    extra = true;
                    ++stats.forecast_picks;
                    continue;
                }
                masks[t] |= 1u << j;
                ++misses;
            }
        }
        if (extra && live_slots)
            check(cudaMemcpyAsync(f.device, f.host, sizeof(Map), cudaMemcpyHostToDevice, main),
                  "EP mask promoted forecasts");
        stats.cpu_picks += misses;
        stats.gpu_picks += rows*picks-misses;
        if (!misses) return false;
        using Clock = std::chrono::steady_clock;
        const auto start = profile::active ? Clock::now() : Clock::time_point{};
        // CPU window groups equal expert IDs. A ninth verify row is a second
        // batch; the CPU row pool has capacity for eight distinct positions.
        for (int t = 0; t < rows; t += kWindowTokens) {
            if (!pool->compute_masked(b.fmt, b.layer.data, ids_host + t*picks, weights_host + t*picks,
                                      masks+t, std::min(rows-t,kWindowTokens), input_host + t*dim,
                                      sums_host + t*dim, err))
                throw std::runtime_error("EP CPU lane: " + err);
        }
        if (profile::active)
            profile::host_compute(std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-start).count(), rows);
        return true;
    }

    void fork(cudaStream_t main, bool packet = false) {
        if (stepping) {
            if (packet) throw std::logic_error("EP prompt in verifier capture");
            step_primary<R,true><<<1,32,0,main>>>(steps,box[0].error);
            check(cudaEventRecord(a[0].ready, main),"EP trunk ready");
            check(cudaStreamWaitEvent(a[0].stream,a[0].ready,0),"EP local wait");
            for (int g=1; g<R; ++g) {
                select(g);
                step_peer<R,true><<<1,1,0,a[g].stream>>>(steps,g,box[g].error);
                check(cudaPeekAtLastError(),"EP peer wait");
            }
            select(0);
            return;
        }
        check(cudaEventRecord(a[0].ready, main), "publish inputs");
        for (int g = 0; g < R; ++g) {
            select(g);
            auto s = packet && a[g].peer_copy ? a[g].peer_copy : a[g].stream;
            check(cudaStreamWaitEvent(s, a[0].ready, 0), "wait inputs");
        }
    }
    void join(cudaStream_t main, bool packet = false) {
        if (stepping) {
            for (int g=R-1; g>0; --g) {
                select(g);
                step_peer<R,false><<<1,1,0,a[g].stream>>>(steps,g,box[g].error);
                check(cudaPeekAtLastError(),"EP peer signal");
            }
            select(0);
            check(cudaEventRecord(a[0].done,a[0].stream),"EP local done");
            check(cudaStreamWaitEvent(main,a[0].done,0),"EP trunk wait");
            step_primary<R,false><<<1,32,0,main>>>(steps,box[0].error);
            check(cudaPeekAtLastError(),"EP step complete");
            return;
        }
        for (int g = 0; g < R; ++g) {
            select(g);
            auto s = packet && a[g].peer_copy ? a[g].peer_copy : a[g].stream;
            check(cudaEventRecord(a[g].done, s), "rank done");
        }
        select(0);
        for (auto& r : a) check(cudaStreamWaitEvent(main, r.done, 0), "rank join");
    }

    // One staging buffer per rank. Mark its last read before overwriting
    // it, even on a nonsequential call or a restart at the first layer.
    void stage(Block& b, int g) {
        auto& r = a[g];
        const auto& v = b.local[g];
        if (!v.cold_bytes || r.pending == b.layer.block) return;
        if (r.copy) {
            check(cudaEventRecord(r.consumed, r.stream), "EP last cold use");
            check(cudaStreamWaitEvent(r.copy, r.consumed, 0), "EP staging reuse");
        }
        check(cudaMemcpyAsync(r.staging, v.cold, v.cold_bytes, cudaMemcpyHostToDevice,
                              r.copy ? r.copy : r.stream), "EP cold stage");
        if (r.copy) {
            check(cudaEventRecord(r.staged, r.copy), "EP stage ready");
        }
        // Reuse the same pinned complement across consecutive attention tiles.
        // A different layer fences the previous read before replacing it.
        r.pending = b.layer.block;
        stats.staged_bytes += v.cold_bytes;
        stats.staged_experts += b.plan.staged[g];
    }

    void distribute(size_t bytes) {
        const int vectors = int(bytes/sizeof(uint4));
        for (int g=1; g<R; ++g) {
            select(g);
            const int first = vectors*(g-1)/(R-1), end = vectors*g/(R-1);
            auto copy = a[g].peer_copy;
            check(cudaMemcpyPeerAsync(stripes.packet[g]+first,g,stripes.packet[0]+first,0,
                                      size_t(end-first)*sizeof(uint4),copy),"EP packet stripe");
            if constexpr (R > 2)
                fanout_stripe<<<(end-first+255)/256,256,0,copy>>>(stripes,g,first,end);
            check(cudaEventRecord(a[g].sent,copy),"EP stripe ready");
        }
        select(0);
    }

    template<bool Half> void collect_shards(float* latent, int count) {
        const int shard = count/(2*R);
        for (int g=R-1; g>=0; --g) {
            select(g);
            auto s = a[g].stream;
            for (int j=0; j<R; ++j) if (j != g)
                check(cudaStreamWaitEvent(s,a[j].gathered,0),"EP wait for shard");
            sum_shard<R,Half><<<(shard+255)/256,256,0,s>>>(stripes.partial[g],
                reinterpret_cast<float2*>(latent)+g*shard,shard,box[g].error);
            check(cudaPeekAtLastError(),"EP shard sum");
        }
    }

    void run(Block& b, int m, int base, const float* x, const int32_t* ids, const float* weights,
             float* latent, cudaStream_t main, bool prompt, Block* next, int predicted) {
        const bool cpu = b.partial && !prompt;
#ifdef STRATA_HY41_SM86_MOE
        const bool packed = prompt && packed_dma && use_sm86(b.layer) && m >= sm86::mma_min_tokens();
        const bool post = !prompt && b.placement && m <= 8 && sm86::fused_window();
        const bool by_pick = ordered_window && !prompt && !cpu && m <= 8 && use_sm86(b.layer);
#else
        const bool packed = false;
#endif
        const int count = picks*m, n = count*dim;
        const bool striped = prompt && striped_dma && m >= 128;
        select(0);
        cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
        if (!prompt && !cpu) check(cudaStreamIsCapturing(main, &capture), "EP capture status");
        // Graph warm-up and uncommon verifier widths must not instantiate
        // a second executable per width, layer and rank. A resident team
        // can use the same direct exchange before and during capture.
        const bool coordinated = capture == cudaStreamCaptureStatusActive ||
            (graph_return && !prompt && !cpu);
        if (profile::active && !cpu)
            profile::start(R == 2 ? "moe_ep2" : "moe_ep4", main, 6. * dim * dim * picks * m);
        if (prompt) {
            if (root) {
#ifdef STRATA_HY41_SM86_MOE
                if (packed) {
                    // All owners consume the same packed activation image.
                    sm86::pack_prompt(x, a[0].input, m, main);
                    publish_routes<<<(count/4+255)/256,256,0,main>>>(reinterpret_cast<int4*>(a[0].ids),
                        reinterpret_cast<float4*>(a[0].weights), reinterpret_cast<const int4*>(ids),
                        reinterpret_cast<const float4*>(weights), count/4);
                    check(cudaPeekAtLastError(), "EP packed routes");
                } else
#endif
                {
                    Inputs<1> first{{a[0].input}, {a[0].ids}, {a[0].weights}};
                    publish<1><<<(m*dim/4+255)/256,256,0,main>>>(first,x,ids,weights,m);
                    check(cudaPeekAtLastError(), "EP prompt packet");
                }
            }
            fork(main, root);
            if (striped) distribute(2ull*tile*picks*sizeof(float) + m*dim*(packed ? 2 : 4));
        }
        else {
            if (profile::active) {
                // Per peer, count input, slots, weights and the FP32 return.
                // A posted Q8 window adds one active-pick mask per token.
                size_t row_bytes = 4ull * (dim * 2 + picks * 2);
#ifdef STRATA_HY41_SM86_MOE
                if (post) row_bytes = 36ull * (dim / 32) + 4ull * (dim + picks * 2 + 1);
                if (by_pick) row_bytes = 4ull * (dim + picks*2 + dim*picks/R);
#endif
                profile::start("p2p_exchange", main, 0, row_bytes * m * (R-1));
            }
#ifdef STRATA_HY41_SM86_MOE
            if (post)
                sm86::publish_window(targets,R,b.placement,x,ids,weights,m,main);
            else
#endif
                publish<R><<<(m*dim/4+255)/256,256,0,main>>>(inputs,x,ids,weights,m);
            // All ranks must participate in the same DAG. Capturing local
            // graph launches would leave other devices outside the replay.
            if (coordinated) fork(main);
            else check(cudaEventRecord(a[0].ready,main), "EP packed inputs");
        }
        if (cpu) {
            check(cudaMemcpyAsync(ids_host, ids, count*4, cudaMemcpyDeviceToHost, main), "CPU ids");
            check(cudaMemcpyAsync(weights_host, weights, count*4, cudaMemcpyDeviceToHost, main), "CPU weights");
            check(cudaMemcpyAsync(input_host, x, m*dim*4, cudaMemcpyDeviceToHost, main), "CPU input");
            check(cudaEventRecord(a[0].sent,main), "CPU input event");
        }
        for (int g = 0; g < R; ++g) {
            select(g);
            auto& r = a[g];
            auto& v = b.local[g];
            auto s = r.stream;
            const bool mapped = v.mapped && m <= window;
            if (prompt && !base && !mapped) stage(b, g);
            if (striped) {
                if (g) for (int j=1; j<R; ++j)
                    check(cudaStreamWaitEvent(s,a[j].sent,0),"EP stripe join");
            } else if (prompt && root) {
                if (g) check(cudaMemcpyPeerAsync(r.ids, g, a[0].ids, 0,
                    2*tile*picks*sizeof(float) + m*dim*(packed ? 2 : 4),
                    r.peer_copy ? r.peer_copy : s), "EP prompt DMA");
                if (r.peer_copy) {
                    check(cudaEventRecord(r.sent, r.peer_copy), "EP prompt DMA complete");
                    check(cudaStreamWaitEvent(s, r.sent, 0), "EP local rows ready");
                }
            } else if (prompt) {
                check(cudaMemcpyAsync(r.ids, ids, count*4, cudaMemcpyDefault, s), "EP ids");
                check(cudaMemcpyAsync(r.weights, weights, count*4, cudaMemcpyDefault, s), "EP weights");
                check(cudaMemcpyAsync(r.input, x, m*dim*4, cudaMemcpyDefault, s), "EP input");
            }
            const bool small = R == 4 && m < 4;
            // The coordinated path contains the cross-device join.
            // Its producers may write straight into stable primary storage.
            // Independent rank graphs keep the replay-tagged mailbox.
            const bool direct = graph_return && coordinated;
            float* sum = direct && g ? gathered + (g-1)*tile*dim : dma[g].x;
            auto reduce = [&] {
                if (direct) return;
                if (root) {
                    static_assert(dim % threads == 0 && window * dim <= max_pairs);
                    posted_root<R><<<m*dim/threads,threads,0,s>>>(box[g], g, dma[g].x);
                    check(cudaPeekAtLastError(), "EP posted FP32 reduction");
                    return;
                }
                decode(small ? small_box[g] : box[g], g, dma[g].x, m*dim, s, !small);
            };
            auto product = [&] {
#ifdef STRATA_HY41_SM86_MOE
                if (by_pick) {
                    // Every selected expert owns a distinct row on the
                    // primary. Its map masks every other rank. The single
                    // final combine follows router order at both widths.
                    sm86::run(v.hot,b.layer.type[0],b.layer.type[2],r.input,r.ids,v.slots,
                              a[0].parts,m,b.layer.clamp,r.sm_scratch,s);
                    return;
                }
                if (post) {
                    sm86::peer_window(v.hot,b.layer.type[0],b.layer.type[2],targets.rank[g],
                                      sum,m,b.layer.clamp,r.sm_scratch,s,R);
                    reduce();
                    return;
                }
                // Replay reads the current live map. Prompts and ordered
                // checks still require separate per-pick outputs.
                if (!prompt && m <= 8 && use_sm86(b.layer) && sm86::fused_window()) {
                    sm86::weighted(v.hot, b.layer.type[0], b.layer.type[2], r.input, r.ids,
                                   v.live ? v.live : v.slots, r.weights, sum, m,
                                   b.layer.clamp, r.sm_scratch, s, compact_fold ? R : 1);
                    reduce();
                    return;
                }
#endif
                if (!ordered) check(cudaMemsetAsync(r.parts, 0, n*4, s), "EP parts");
                compute(g, b.layer, v.hot, !prompt && v.live ? v.live : v.slots, m, packed);
                if (prompt && v.cold_bytes) {
                    if (!mapped && r.copy && !base) {
                        check(cudaStreamWaitEvent(s, r.staged, 0), "EP wait for cold weights");
                    }
                    compute(g, b.layer, group(b.layer, mapped ? v.mapped : r.staging, b.plan.staged[g]),
                            v.cold_slots, m, packed);
                    if (v.extra) warm(b, g, count);
                    if (next && !mapped) stage(*next, g);
                }
                if (ordered) return;
                own::moe_combine_multi(r.parts, r.weights, nullptr, sum, dim, picks, m, s);
                if (!prompt) reduce();
            };
            if (profile::active && !g && (prompt || coordinated))
                profile::start("moe_gemm_gpu", s);
            if (prompt || coordinated) {
                product();
                if (striped) {
                    const int pairs = m*dim/2;
                    auto* values = reinterpret_cast<const float2*>(dma[g].x);
                    if (striped_dma == 3)
                        scatter_parts<R,true><<<(pairs+255)/256,256,0,s>>>(stripes,g,values,pairs/R,box[g].error);
                    else
                        scatter_parts<R,false><<<(pairs+255)/256,256,0,s>>>(stripes,g,values,pairs/R,box[g].error);
                    check(cudaEventRecord(r.gathered,s),"EP parts ready");
                } else if (prompt && root && g) {
                    if (r.peer_copy) {
                        check(cudaEventRecord(r.gathered, s), "EP local product complete");
                        check(cudaStreamWaitEvent(r.peer_copy, r.gathered, 0), "EP return ready");
                    }
                    check(cudaMemcpyPeerAsync(gathered+(g-1)*tile*dim, 0, dma[g].x, g,
                                              m*dim*sizeof(float), r.peer_copy ? r.peer_copy : s), "EP return DMA");
                }
            }
            else {
                // Only stable per-rank inputs, slots and workspaces are captured.
                // Instantiate all ranks before any replay can wait on its peers.
                auto& exec = v.graph[m];
                if (!exec) {
                    check(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal), "EP capture");
                    cudaGraph_t graph = nullptr;
                    try { product(); }
                    catch (...) {
                        cudaStreamEndCapture(s, &graph);
                        if (graph) cudaGraphDestroy(graph);
                        throw;
                    }
                    check(cudaStreamEndCapture(s, &graph), "EP graph");
                    auto status = cudaGraphInstantiate(&exec, graph, 0);
                    cudaGraphDestroy(graph);
                    check(status, "EP instantiate");
                    r.graphs.push_back(exec);
                    ++stats.rank_graphs;
                }
            }
            if (profile::active && !g && (prompt || coordinated))
                profile::stop(s);
        }
        if (profile::active && prompt) {
            select(0);
            profile::start("p2p_exchange", a[0].stream, 0, 4ull * m * dim * (R-1));
        }
        // End on the joined stream. Rank zero can finish its own work
        // while the final peer is still writing its return packet.
        auto finish_exchange = [&] {
            if (!profile::active) return;
            profile::stop(main);
            if (!cpu) profile::stop(main);
        };
#ifdef STRATA_HY41_SM86_MOE
        if (prompt && use_sm86(b.layer) && m >= sm86::mma_min_tokens()) grouped_rows += m;
        if (ordered || by_pick) {
            // Each hot/cold map owns disjoint (token, pick) rows, all written
            // directly into rank zero. Reduce in router order, once, in FP32.
            join(main);
            finish_exchange();
            sm86::combine(a[0].parts, weights, latent, m, main);
            if (m <= window) stats.gpu_picks += count;
            return;
        }
#endif
        if (prompt && root) {
            if (striped) {
                if (striped_dma == 3) collect_shards<true>(latent,m*dim);
                else collect_shards<false>(latent,m*dim);
                join(main);
                finish_exchange();
                if (!b.partial) stats.gpu_picks += count;
                return;
            }
            join(main, true);
            finish_exchange();
            gathered_root<R><<<m*dim/threads,threads,0,main>>>(dma[0].x, gathered, latent,
                                                               tile*dim, m*dim, box[0].error);
            check(cudaPeekAtLastError(), "EP prompt FP32 reduction");
            if (!b.partial) stats.gpu_picks += count;
            return;
        }
        if (prompt) prefill<R>(dma, m*dim);
        else if (!coordinated) for (int g = R-1; g >= 0; --g) {
            select(g);
            if (g) check(cudaStreamWaitEvent(a[g].stream, a[0].ready, 0), "EP packed wait");
            if (profile::active && !g) profile::start("moe_gemm_gpu", main);
            check(cudaGraphLaunch(b.local[g].graph[m], g ? a[g].stream : main), "EP replay");
            if (profile::active && !g) profile::stop(main, "rank0_graph");
        }
        bool add = false, extra = false;
        if (cpu) {
            select(0);
            check(cudaEventSynchronize(a[0].sent), "CPU wait");
            if (predicted > b.layer.block) queue_forecast(predicted);
            add = cpu_misses(b, m, extra, main);
            if (live_slots) promote(b, count, main);
            if (add) {
                const size_t size = m*dim*sizeof(uint16_t);
                check(cudaMemcpyAsync(cpu_dev, sums_host, size, cudaMemcpyHostToDevice, main), "CPU sum");
                stats.cpu_result_bytes += size;
            }
        } else if (!prompt || !b.partial) stats.gpu_picks += count;
        // In decode the primary's sum already consumes every peer's packet,
        // so all input reads have completed. Other ranks finish on their own
        // streams before reusing scratch. DMA prefill needs the explicit join.
        if (prompt || coordinated) join(main);
        finish_exchange();
        if (coordinated && graph_return) {
            gathered_root<R><<<m*dim/threads,threads,0,main>>>(dma[0].x, gathered, latent,
                                                               tile*dim, m*dim, box[0].error);
            check(cudaPeekAtLastError(), "EP graph FP32 reduction");
        } else {
            check(cudaMemcpyAsync(latent, dma[0].x, m*dim*4, cudaMemcpyDeviceToDevice, main), "EP result");
        }
        if (add) add_cpu<<<(m*dim+255)/256,256,0,main>>>(latent, cpu_dev, m*dim);
#ifdef STRATA_HY41_SM86_MOE
        if (extra) {
            const auto& f = b.forecast;
            auto& r = a[0];
            // Run only predicted AND actually selected cold experts. The
            // immutable hot maps exclude them, as does the CPU mask above.
            check(cudaStreamWaitEvent(main, f.ready, 0), "EP prediction dependency");
            check(cudaMemsetAsync(r.parts, 0, n*4, main), "EP prediction parts");
            sm86::run(group(b.layer, f.planes, look_slots), b.layer.type[0], b.layer.type[2],
                      r.input, r.ids, f.device, r.parts, m, b.layer.clamp, r.sm_scratch, main);
            sm86::combine(r.parts, r.weights, dma[0].x, m, main);
            add_forecast<<<(m*dim+255)/256,256,0,main>>>(latent, dma[0].x, m*dim);
        }
#endif
    }

public:
    ~Group() override {
        const auto* report = std::getenv("STRATA_HY4_FLASH_OFFLOAD_STATS");
        if (report && std::atoi(report))
            std::fprintf(stderr,
                "HY4_FLASH_EP_TOTAL ranks=%d gpu_picks=%ld cpu_picks=%ld cpu_result_bytes=%zu "
                "prompt_uploads=%zu prompt_bytes=%zu forecast_uploads=%zu forecast_bytes=%zu forecast_picks=%zu grouped_layer_rows=%zu promotions=%zu promotion_bytes=%zu live_hits=%zu\n",
                R, stats.gpu_picks, stats.cpu_picks, stats.cpu_result_bytes, stats.staged_experts,
                stats.staged_bytes, stats.forecast_uploads, stats.forecast_bytes, stats.forecast_picks, grouped_rows,
                stats.promotions, stats.live_bytes, live_hits);
    }

    void init(const std::vector<Layer>& layers, size_t budget, std::array<size_t,4> dense,
              int chunk, size_t primary_workspace) {
        Restore restore;
        tile = std::clamp(chunk, window, max_tile);
        if (const auto* v = std::getenv("STRATA_HY4_FLASH_PREFILL_PROFILE")) timing = std::atoi(v) != 0;
        const char* order = std::getenv("STRATA_HY4_FLASH_EP_ORDERED");
        ordered = order && std::atoi(order) != 0;
        mapped_checks = order && std::atoi(order) == 2;
        const auto* gather = std::getenv("STRATA_HY4_FLASH_EP_ROOT");
        root = !ordered && gather && std::atoi(gather);
        const bool post = root && std::atoi(gather) == 4;
        compact_fold = post || (root && std::atoi(gather) == 3);
        ordered_window = root && std::atoi(gather) == 5;
        graph_return = ordered_window || compact_fold || (root && std::atoi(gather) == 2);
        if (ordered_window) std::fprintf(stderr,"HY4_FLASH_EP_ROOT ordered_windows=1\n");
        if (compact_fold) std::fprintf(stderr, "HY4_FLASH_EP_ROOT fold_warps=%d\n", picks/R);
        if (graph_return) std::fprintf(stderr, "HY4_FLASH_EP_ROOT graph_direct=1\n");
        const auto* transport = std::getenv("STRATA_HY4_FLASH_EP_DMA");
        const int mode = transport ? std::atoi(transport) : 0;
        striped_dma = root && (mode == 3 || mode == 4) ? mode : 0;
        packed_dma = root && (mode == 2 || striped_dma);
        if (striped_dma) std::fprintf(stderr,"HY4_FLASH_EP_DMA stripes=%d partial_bits=%d\n",
                                      R-1,striped_dma == 3 ? 16 : 32);
        if (packed_dma) std::fprintf(stderr, "HY4_FLASH_EP_DMA packed_row_bytes=%d\n", 2*dim);
        if (root) std::fprintf(stderr, "HY4_FLASH_EP_ROOT fp32=1 packet_bytes=8 ranks=%d\n", R);
        if (ordered && !std::all_of(layers.begin(), layers.end(), use_sm86))
            throw std::invalid_argument("EP ordered reduction needs SM86 MoE on every layer");
        if (const auto* live = std::getenv("STRATA_HY4_FLASH_EP_LIVE_SLOTS")) {
            live_slots = ordered ? 0 : std::atoi(live);
            if (live_slots < 0 || live_slots > 64) throw std::invalid_argument("EP_LIVE_SLOTS must be 0..64");
        }
        int devices;
        check(cudaGetDeviceCount(&devices), "EP devices");
        if (devices != R || restore.device != 0 || layers.empty())
            throw std::invalid_argument("EP needs exactly 2 or 4 visible devices and primary device 0");
        Word* scratch[R];
        for (int g = 0; g < R; ++g) {
            a[g].open(g);
            scratch[g] = a[g].template alloc<Word>(1);
        }
        if (!connect(R, scratch)) throw MeshUnavailable();
        if (graph_return && (attention_mode() & 32)) {
            for (int g=0; g<R; ++g) {
                select(g);
                steps.local[g] = a[g].template alloc<StepWord>(R);
                check(cudaMemset(steps.local[g],0,R*sizeof(StepWord)),"EP clear steps");
            }
        }
        std::fprintf(stderr, "HY4_FLASH_EP_PROBE pairs=%d dma=8 posted=8 passed\n", R*(R-1));
        const char* flag = std::getenv("STRATA_HY4_FLASH_TP");
        tp = !flag || std::string(flag) != "0";
        direct_tp = flag && std::string(flag) == "2";
        if (direct_tp) std::fprintf(stderr, "HY4_FLASH_EP_TP ranks=%d posted=1 strided=1\n", R);
        const char* ahead = std::getenv("STRATA_HY4_FLASH_EP_PREFETCH");
        const char* major = std::getenv("STRATA_HY4_FLASH_PREFILL_LAYER_MAJOR");
        prefetch = ahead && std::atoi(ahead) != 0 && !(major && std::atoi(major));
        const auto* path = std::getenv("STRATA_HY4_FLASH_EP_PROFILE");
        auto profile = answer_counts(path ? path : std::getenv("STRATA_HY4_FLASH_SMART_PROFILE"));
        size_t stride = 0;
        for (const auto& l : layers) {
            if (l.type[0] != l.type[1] || !(l.clamp > 0)) throw std::invalid_argument("EP gate/up or clamp");
            for (int i = 0; i < 3; ++i) {
                if (!l.data[i] || !l.stride[i] || (live_slots && l.stride[i]%16)) throw std::invalid_argument("EP expects mapped GGUF planes");
#ifdef STRATA_HY41_SM86_MOE
                if (use_sm86(l) && l.stride[i] != sm86::bytes(l.type[i]))
                    throw std::invalid_argument("EP SM86 plane stride mismatch");
#endif
                if (!use_sm86(l) && !own::mmvq_supported(l.type[i])) throw std::invalid_argument(
                    "EP needs STRATA_HY41_SM86_MOE for GGUF type " + std::to_string(l.type[i]));
                if (own::mmvq_supported(l.type[i]) && l.stride[i] != own::mmvq_weight_bytes(l.type[i], dim, dim))
                    throw std::invalid_argument("EP plane stride mismatch");
                stride += l.stride[i];
            }
        }
        std::array<int,4> caps{};
        for (int g = 0; g < R; ++g) caps[g] = experts/R;
        if (R == 2) { caps[0] = 144; caps[1] = 232; }
        if (const auto* env = std::getenv("STRATA_HY4_FLASH_EP_SLOTS")) {
            std::istringstream in(env);
            for (int g = 0; g < R; ++g)
                if ((g && in.get() != ',') || !(in >> caps[g])) throw std::invalid_argument("EP_SLOTS syntax");
            if (in.peek() != EOF) throw std::invalid_argument("EP_SLOTS count");
        } else if (dense[0]) {
            // KV has already been allocated. Leave a conservative allowance for
            // scratch, staging and the draft network in addition to GGUF tensors.
            // This is a planning estimate, not a guarantee for arbitrary chunks.
            std::array<size_t,4> room{};
            for (int g = 0; g < R; ++g) {
                select(g);
                size_t free, total;
                check(cudaMemGetInfo(&free, &total), "EP budget");
                const size_t reserve = g ? (size_t(1024) << 20) :
                    (size_t(3072) << 20) + primary_workspace;
                if (free > dense[g] && free - dense[g] > reserve)
                    room[g] = free - dense[g] - reserve;
                room[g] -= std::min(room[g], live_slots * stride);
            }
            if (budget) room[0] = std::min(room[0], budget);
            caps = fit(R, stride, room);
        }
        const auto plan = place(Heat{}, R, caps);
        if (budget && size_t(caps[0]+std::min(live_slots, plan.staged[0]))*stride > budget)
            throw std::invalid_argument("EP primary slots exceed --expert-vram; lower EP_SLOTS");
        for (int g = 0; g < R; ++g) {
            sequence_reserve[g] = (size_t(384) << 20) + (tp ? dense[g] : 0);
            std::fprintf(stderr, "HY4_FLASH_EP_PLAN rank=%d per_block=%d bytes=%zu dense_estimate=%zu\n",
                         g, caps[g], size_t(caps[g])*stride, dense[g]);
        }
        size_t stage[R]{};
        for (const auto& l : layers) {
            auto& b = blocks[l.block];
            b.layer = l;
            b.plan = place(profile[l.block], R, caps);
            for (int g = 0; g < R; ++g) {
                stage[g] = std::max(stage[g], b.plan.staged[g]*(l.stride[0]+l.stride[1]+l.stride[2]));
                b.partial |= b.plan.staged[g] != 0;
            }
            if (b.partial) {
                std::string err;
                if (!CpuExperts::make_format(l.type[0], l.type[2], dim, dim, l.clamp, b.fmt, err))
                    throw std::runtime_error("EP CPU format: " + err);
            }
#ifdef STRATA_HY41_SM86_MOE
            // A resident map cannot change during replay. Leave live
            // cache and ordered paths on their per-rank maps.
            if (post && !b.partial && use_sm86(l) && sm86::fused_window()) {
                static_assert(window*picks >= 8*(picks+1));
                Map table;
                for (int i=0; i<experts; ++i) table[i] = b.plan.owner[i]*experts+b.plan.slot[i];
                select(0);
                b.placement = a[0].template alloc<int>(experts);
                check(cudaMemcpy(b.placement,table.data(),sizeof(table),cudaMemcpyHostToDevice),"EP placement");
                if (blocks.size()==1) std::fprintf(stderr,"HY4_FLASH_EP_ROOT posted_row_bytes=1728\n");
            }
#endif
        }
        if (stage[0] && !ordered) {
            select(0);
            init_forecasts();
            const auto* workers = std::getenv("STRATA_HY4_FLASH_EP_THREADS");
            const int threads = workers ? std::atoi(workers) : 16;
            if (threads < 1 || threads > 128) throw std::invalid_argument("EP_THREADS must be 1..128");
            pool = std::make_unique<CpuExperts>(threads, true);
            ids_host = a[0].template alloc<int32_t>(window*picks, true);
            input_host = a[0].template alloc<float>(window*dim, true);
            weights_host = a[0].template alloc<float>(window*picks, true);
            sums_host = a[0].template alloc<uint16_t>(window*dim, true);
            cpu_dev = a[0].template alloc<uint16_t>(window*dim);
        }
        const bool fallback = !std::all_of(layers.begin(), layers.end(), use_sm86);
        for (int g = 0; g < R; ++g) init_rank(g, stage[g], fallback);
        if (!pool) {
            select(0);
            status_host = a[0].template alloc<unsigned>(R,true,true);
            check(cudaHostGetDevicePointer(&status_dev,status_host,0),"EP replay status");
        }
        const auto* parallel = std::getenv("STRATA_HY4_FLASH_EP_UPLOAD");
        if (parallel && std::atoi(parallel) && (std::accumulate(caps.begin(), caps.end(), 0) == experts ||
                                                (ordered && std::atoi(parallel) == 2))) {
            const auto start = std::chrono::steady_clock::now();
            if (std::atoi(parallel) == 2) {
                upload_direct();
            } else {
                std::future<void> workers[R];
                for (int g = 0; g < R; ++g) {
                    const size_t bytes = size_t(caps[g])*stride;
                    workers[g] = std::async(std::launch::async, [this,g,bytes] { upload_resident(g, bytes); });
                    stats.slots += caps[g]*blocks.size();
                    stats.bytes += bytes;
                }
                for (auto& w : workers) w.get();
            }
            const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
            std::fprintf(stderr, "HY4_FLASH_EP_UPLOAD ranks=%d seconds=%.3f\n", R, elapsed.count());
        } else {
            const auto* setting = std::getenv("STRATA_HY41_EP_STAGE_THREADS");
            const int workers = setting ? std::atoi(setting) : 0;
            if (workers < 0 || workers > 32) throw std::invalid_argument("EP staging requires 0..32 workers");
            struct UploadBuffer {
                uint8_t* data = nullptr;
                ~UploadBuffer() { if (data) cudaFreeHost(data); }
            } staging;
            const auto load_start = std::chrono::steady_clock::now();
            size_t peak = 0;
            if (workers) {
                for (const auto& item : blocks) {
                    const auto& b = item.second;
                    const auto& l = b.layer;
                    for (int g = 0; g < R; ++g)
                        peak = std::max(peak, b.plan.resident[g] * (l.stride[0] + l.stride[1] + l.stride[2]));
                }
                if (peak) check(cudaHostAlloc(&staging.data, peak, cudaHostAllocPortable), "EP upload staging");
            }
            for (auto& it : blocks) for (int g = 0; g < R; ++g) upload(it.second, g, staging.data, workers);
            if (workers || strata::hy4_flash::profile::active)
                std::fprintf(stderr, "HY41_EP_UPLOAD workers=%d pinned=%zu bytes=%llu wall_ms=%.3f\n",
                             workers, peak, (unsigned long long) stats.bytes, std::chrono::duration<double, std::milli>(
                             std::chrono::steady_clock::now() - load_start).count());
        }
        if (mapped_checks) {
            for (int g = 0; g < R; ++g) {
                select(g);
                for (auto& it : blocks) {
                    auto& local = it.second.local[g];
                    if (local.cold)
                        check(cudaHostGetDevicePointer(&local.mapped, local.cold, 0), "EP mapped cold weights");
                }
            }
            std::fprintf(stderr, "HY4_FLASH_EP_ORDERED mapped_windows=1\n");
        }
        for (int g=0; g<R; ++g) {
            select(g);
            size_t free,total;
            check(cudaMemGetInfo(&free,&total),"EP post-upload budget");
            std::fprintf(stderr,"HY4_FLASH_EP_MEMORY rank=%d free=%zu total=%zu\n",g,free,total);
        }
        std::fprintf(stderr, "HY4_FLASH_EP ranks=%d slots=%d bytes=%zu tp_output=%d cpu=%d tile=%d ordered=%d live_slots=%d\n",
                     R, stats.slots, stats.bytes, int(tp), int(bool(pool)), tile, int(ordered), live_slots);
    }

    void moe(int block, const float* x, const int32_t* ids, const float* weights, float* latent,
             int rows, void* stream, const float* hidden) override {
        // Keep the posted packet, live-slot bookkeeping and CPU fallbacks
        // within their original bounds. No per-rank state is widened.
        if (rows > 8 && ragged_window(rows)) {
            moe(block,x,ids,weights,latent,8,stream,nullptr);
            moe(block,x+8*dim,ids+8*picks,weights+8*picks,latent+8*dim,rows-8,stream,nullptr);
            return;
        }
        Restore restore;
        auto& b = blocks.at(block);
        // A normal forward pass drains once at its end. Standalone layer
        // callers may immediately reuse a map without calling finish().
        if (b.live_pending) finish(0);
        b.live_pending = b.partial && live_slots;
        const int step = use_sm86(b.layer) ? tile : std::min(tile, fallback_tile);
        const int predicted = predictor && hidden && rows <= strata::moe::kExpertNetMaxWindowT ?
            predictor->predict_cross_layer(block, hidden, rows, ids, stream) : -1;
        if (timing && rows > window) {
            if (!routed) routed = std::make_unique<PrefillProfile::Series>();
            routed->mark(static_cast<cudaStream_t>(stream));
        }
        const bool stage_all = ordered || rows > window;
        auto it = prefetch && b.partial && stage_all ? blocks.upper_bound(block) : blocks.end();
        for (int off = 0; off < rows; off += step)
            run(b, std::min(step, rows-off), off, x + off*dim, ids + off*picks, weights + off*picks,
                latent + off*dim, static_cast<cudaStream_t>(stream), stage_all,
                off + step >= rows && it != blocks.end() ? &it->second : nullptr, predicted);
        if (timing && rows > window) routed->mark(static_cast<cudaStream_t>(stream));
    }

    // A completed index pool is immutable. On a contiguous pass, publish
    // only newly completed groups. An interrupted pool is still computed on
    // the primary and does not enter this mirror until its last token arrives.
    const void* index_prefix(const IndexTile& x, int g) {
        const auto& range = index_range;
        if (range.block < 0 || range.base < 0 || range.capacity < x.live ||
            x.pool <= 0 || (range.base+x.rows)/x.pool != x.live) return nullptr;
        const size_t row = indexer_pool_row_bytes(128,x.format);
        auto& r = a[g];
        auto [it,first] = r.pools.try_emplace(range.block);
        auto& pool = it->second;
        if (first) {
            const size_t bytes = size_t(range.capacity)*row;
            size_t free,total;
            check(cudaMemGetInfo(&free,&total),"EP index pool budget");
            if (free < sequence_reserve[g]+bytes) return nullptr;
            pool.rows = r.template alloc<char>(bytes);
            pool.capacity = bytes;
        }
        if (pool.capacity < row*x.live) return nullptr;
        const bool append = pool.epoch == prefix_epoch && pool.end == range.base &&
            pool.source == x.pools && pool.format == x.format && pool.live == range.base/x.pool;
        const size_t offset = append ? row*pool.live : 0;
        if (row*x.live > offset)
            check(cudaMemcpyPeerAsync(pool.rows+offset,g,static_cast<const char*>(x.pools)+offset,
                                      0,row*x.live-offset,r.stream),"EP pooled prefix");
        pool.epoch = prefix_epoch;
        pool.end = range.base+x.rows;
        pool.source = x.pools;
        pool.live = x.live;
        pool.format = x.format;
        return pool.rows;
    }

    void index(const IndexTile& x, void* stream) override {
        Restore restore;
        auto main = static_cast<cudaStream_t>(stream);
        // No MoE reads its parts until this selection and the ensuing attention
        // have joined the main stream. Reuse them for the score matrix instead
        // of reserving rows * context/4 scores on the primary.
        constexpr int width = 16*128;
        const int stride = (x.live + 3) & ~3;
        const size_t capacity = size_t(tile)*picks*dim;
        const size_t key_bytes = x.live * indexer_pool_row_bytes(128, x.format);
        const size_t key_words = ((key_bytes + 15) / 16) * 4;
        const size_t row_words = size_t(stride) + width + 16 + x.cells + 1;
        if (x.rows < R || x.live < 1 || x.cells < 1 || capacity < row_words)
            throw std::invalid_argument("EP indexer tile exceeds scratch");
        select(0);
        fork(main);
        for (int g = R-1; g >= 0; --g) {
            select(g);
            auto s = a[g].stream;
            float* base = a[g].parts;
            const void* keys = x.pools;
            size_t room = capacity;
            // Replicate the compact pooled prefix once per layer. For an
            // unusually small arena, reads may use the verified peer mapping.
            const void* cached = g ? index_prefix(x,g) : nullptr;
            if (cached) keys = cached;
            else if (g && key_words + row_words <= room) {
                check(cudaMemcpyPeerAsync(base, g, x.pools, 0, key_bytes, s), "EP pooled keys");
                keys = base;
                base += key_words;
                room -= key_words;
            }
            const int end = (g+1)*x.rows/R;
            const int step = int(room / (g ? row_words : size_t(stride)));
            for (int start = g*x.rows/R; start < end; start += step) {
                const int m = std::min(step, end-start);
                const float* q = x.queries + start*width;
                const float* w = x.weights + start*16;
                const int32_t* pos = x.positions + start;
                int32_t* dst = x.selection + start*x.cells;
                int32_t* out = dst;
                if (g) {
                    auto* local_q = base + size_t(m)*stride;
                    auto* local_w = local_q + m*width;
                    auto* local_p = reinterpret_cast<int32_t*>(local_w + m*16);
                    out = local_p + m;
                    check(cudaMemcpyPeerAsync(local_q, g, q, 0, m*width*sizeof(float), s), "EP index query");
                    check(cudaMemcpyPeerAsync(local_w, g, w, 0, m*16*sizeof(float), s), "EP index weight");
                    check(cudaMemcpyPeerAsync(local_p, g, pos, 0, m*sizeof(int32_t), s), "EP index position");
                    q = local_q;
                    w = local_w;
                    pos = local_p;
                }
                indexer_score_and_select(q, w, keys, x.format, base, out, stride, x.live, m,
                                         x.pool, x.top, x.cells, pos, x.tail, true, s);
                check(cudaPeekAtLastError(), "EP index score and selection");
                if (g) check(cudaMemcpyPeerAsync(dst, 0, out, g, size_t(m)*x.cells*sizeof(int32_t), s),
                             "EP index result");
            }
        }
        join(main);
    }

    // QB and WO run sequentially and share the same rank-local GEMM arena.
    void prepare_gemm(Rank& r) {
        if (r.wo) return;
        // Match mat_ctx's dequantization stripes. For 64 heads the
        // 81 MiB slab splits gate/WO where a 96 MiB slab would not.
        constexpr size_t workspace = 32u << 20;
        const size_t elems = projection_elems;
        // QB writes at most 256*32 floats per row and WO uses at most
        // 16384/2 + 3072. Neither uses the upper half of the routed
        // arena. Keep the dequantization slab size identical in both cases.
        constexpr int split = dim*picks/2;
        static_assert(16384/2 + 3072 <= split && 256*32 <= split);
        auto* tmp = size_t(tile)*split*sizeof(float) >= elems*sizeof(uint16_t)
            ? reinterpret_cast<uint16_t*>(r.parts + size_t(tile)*split)
            : r.template alloc<uint16_t>(elems);
        auto* ws = r.template alloc<char>(workspace);
        r.wo = std::make_unique<pgemm::DenseGemm>();
        std::string err;
        if (!r.wo->init_external(r.stream, tmp, elems, ws, workspace, err))
            throw std::runtime_error("EP projection: " + err);
    }

    // The parts arena is idle between index selection and routed experts.
    // During QB and the two output GEMMs its upper half belongs to DenseGemm.
    // During attention the same space is available for absorbed Q and scratch.
    bool plan_sequence(const SequenceShape& x) override {
        if (x.rows < 512 || x.rows % R || x.rows > tile || (x.heads != 32 && x.heads != 64) ||
            x.stride < x.rows || (x.window && !x.ring) || x.max_sel < 0) return false;
        const int m = x.rows/R;
        const size_t ne = size_t(x.heads)*m;
        const size_t room = size_t(tile)*dim*picks;
        const size_t extra = std::max(mla_absorb_scratch_bytes(192,m,x.heads),
            mla_attention_scratch_bytes(512,256,x.heads,m,x.stride,x.max_sel,false,x.window,x.heads*R));
        if (640*ne > room/2 || (640+512)*ne*4+extra > room*4 ||
            size_t(m)*(2049+x.max_sel)+x.heads > size_t(tile)*dim) return false;
        // Small output GEMMs can switch to split-K when T is divided
        // over devices. Keep the full column shape for those layouts.
        if (m <= 1024 && (size_t(512+256*R)*ne > room/2 ||
                          size_t(m)*(512+1536*R) > size_t(tile)*dim)) return false;
        auto& plan = sequences[x.block];
        const size_t capacity = x.ring ? x.ring+1 : x.stride;
        if (plan.rows) return plan.ready && plan.capacity == capacity;
        plan.rows = x.rows;
        plan.capacity = capacity;
        const int width = x.heads*256;
        // mat_apply consumes the original FP32 activation for F32 and
        // BF16 projections. Those must never round through a half image.
        auto native = [](int type) { return type != 0 && type != 30 && pgemm::dequant_supported(type); };
        if (!native(x.qt) || !native(x.gate_type) || !native(x.wo_type)) return false;
        auto size = [](int type, int n, int cols) {
            return type == 30 || type == 1 ? size_t(n)*cols*2 : own::mmvq_weight_bytes(type,n,cols);
        };
        plan.bytes[0] = size(x.qt,1024,width);
        plan.bytes[1] = x.heads*size(x.kt,192,512);
        plan.bytes[2] = x.heads*size(x.vt,512,256);
        plan.bytes[3] = size(x.gate_type,3072,width);
        plan.bytes[4] = size(x.wo_type,width,3072);
        const bool project = x.qa_type >= 0 && x.kva_type >= 0;
        if (project) {
            if (!native(x.qa_type) || !native(x.kva_type)) return false;
            plan.bytes[5] = size(x.qa_type,3072,1024);
            plan.bytes[6] = size(x.kva_type,3072,576);
            plan.bytes[7] = 1024*4;
            plan.bytes[8] = 512*4;
        }
        for (int i=0; i<(project ? 9 : 5); ++i) {
            if (!plan.bytes[i]) return false;
            plan.matrix += plan.bytes[i];
        }
        Restore restore;
        const size_t kv_bytes = capacity*(x.ring ? 672 : 676);
        const size_t need = plan.matrix + kv_bytes;
        for (int g = R-1; g >= 0; --g) {
            auto& r = a[g];
            select(g);
            size_t free,total;
            check(cudaMemGetInfo(&free,&total),"EP sequence budget");
            const size_t gemm = r.wo ? 0 : (32ull<<20) + (room < projection_elems ? 2*projection_elems : 0);
            const auto found = r.replica.find(x.block);
            const auto* old = found == r.replica.end() ? nullptr : &found->second;
            if (old && old->cache && old->capacity != capacity) return false;
            if (free < (g ? (old && old->cache ? plan.matrix : need) : 0) + gemm + (g ? sequence_reserve[g] : (64ull<<20))) {
                std::fprintf(stderr,"HY4_FLASH_EP_SEQ skip block=%d rank=%d free=%zu replica=%zu\n",
                             x.block,g,free,need);
                return false;
            }
        }
        for (int g = R-1; g >= 0; --g) {
            auto& r = a[g];
            select(g);
            prepare_gemm(r);
            if (g) {
                auto& v = r.replica[x.block];
                v.weights = r.template alloc<char>(v.cache ? plan.matrix : need);
                if (!v.cache) v.cache = v.weights+plan.matrix;
                v.capacity = capacity;
            }
        }
        std::fprintf(stderr,"HY4_FLASH_EP_SEQ block=%d ranks=%d heads=%d rows=%d local=%d replica=%zu\n",
                     x.block,R,x.heads,x.rows,m,need);
        plan.ready = true;
        return true;
    }

    void project_sequence(const SequenceInput& x, void* stream) override {
        Restore restore;
        const auto& plan = sequences.at(x.block);
        if (!plan.ready || !plan.bytes[5] || x.rows%R || !x.cache || !x.cache->q8 ||
            x.cache->is_dsa_tiered(x.block) || x.base < 0 || x.base+x.rows > x.cache->max_tokens)
            throw std::invalid_argument("EP latent layout");
        auto main = static_cast<cudaStream_t>(stream);
        const int m = x.rows/R;
        select(0);
        fork(main);
        for (int g=R-1; g>=0; --g) {
            select(g);
            auto& r = a[g];
            auto s = r.stream;
            const int begin = m*g;
            const void* weights[] = {x.qa,x.kva,x.qn,x.kn};
            auto* input = reinterpret_cast<uint16_t*>(r.input);
            const auto* hidden = x.hidden+begin*3072;
            const auto* pos = x.positions+begin;
            if (g) {
                auto& v = r.replica.at(x.block);
                char* ptr = v.weights+plan.matrix;
                for (int i=3; i>=0; --i) {
                    ptr -= plan.bytes[5+i];
                    if (!v.latent_loaded)
                        check(cudaMemcpyPeerAsync(ptr,g,weights[i],0,plan.bytes[5+i],s),"EP latent weights");
                    weights[i] = ptr;
                }
                v.latent_loaded = true;
                auto* local = reinterpret_cast<int32_t*>(input+4096*m);
                check(cudaMemcpyPeerAsync(input+1024*m,g,hidden,0,m*6144,s),"EP hidden rows");
                check(cudaMemcpyPeerAsync(local,g,pos,0,m*4,s),"EP query positions");
                hidden = input+1024*m;
                pos = local;
            }
            // Input is preserved across the indexer, which borrows only
            // parts. The primary needs complete residuals for DSA alone.
            auto* q = r.parts;
            auto* kv = q+1024*m;
            auto* latent = kv+576*m;
            auto* rope = latent+512*m;
            auto* q8 = rope+64*m;
            if (!r.wo->native(hidden,x.qa_type,weights[0],q,m,1024,3072) ||
                !r.wo->native(hidden,x.kva_type,weights[1],kv,m,576,3072))
                throw std::runtime_error("EP latent projection");
            auto* qn = static_cast<const float*>(weights[2]);
            if (own::fused_glue_enabled())
                own::rms_norm_quantize_act(q,qn,q,q8,m,1024,x.eps,s);
            else {
                own::rms_norm_weighted_wide(q,qn,m,1024,x.eps,s);
                if (x.quantized) own::quantize_act(q,q8,1024,m,s);
            }
            sequence_image<<<4*m,256,0,s>>>(q,input,m*1024);
            gather_slice(kv,latent,576,0,512,1,m,s);
            own::rms_norm_weighted_wide(latent,static_cast<const float*>(weights[3]),m,512,x.eps,s);
            rope_norm(kv,rope,64,64,1,m,pos,x.rope_base,s,576,512);
            // Store the compressed Q8 and rotary rows directly in disjoint
            // slots on the primary. The join precedes every KV mirror copy.
            std::string err;
            if (!kv_cache_append(*x.cache,x.block,x.base+begin,latent,rope,m,err,s))
                throw std::runtime_error(err);
            if (x.residual && x.quantized) {
                auto* dest = x.residual+begin*1024;
                auto* packed = static_cast<char*>(x.quantized)+own::act_size(1024,begin);
                check(cudaMemcpyAsync(dest,q,m*4096,cudaMemcpyDefault,s),"EP index residual");
                check(cudaMemcpyAsync(packed,q8,own::act_size(1024,m),cudaMemcpyDefault,s),"EP index activation");
            }
        }
        join(main);
    }

    void sequence(const AttentionTile& x, const SequenceOutput& out, void* stream) override {
        Restore restore;
        const auto& plan = sequences.at(x.block);
        if (!plan.ready || !x.qb || (!out.prepared && !x.latent) || x.pq || x.slots || x.n_kv < x.rows ||
            (!x.ring && x.n_kv > x.stride) || x.rows%R || x.n_sel > x.max_sel || !out.hidden ||
            !out.gate || !out.wo || !out.result || (x.window && !x.ring))
            throw std::invalid_argument("EP sequence layout");
        const int h = x.heads, m = x.rows/R, ne = h*m;
        const int base = x.n_kv - x.rows;
        const int width = h*256;
        auto main = static_cast<cudaStream_t>(stream);
        select(0);
        fork(main);
        for (int g = R-1; g >= 0; --g) {
            select(g);
            auto& r = a[g];
            auto s = r.stream;
            const int begin = g*m;
            const void* weights[5] = {x.qb,x.kb,x.vb,out.gate,out.wo};
            const auto* qr = out.prepared ? reinterpret_cast<const uint16_t*>(r.input) :
                static_cast<const uint16_t*>(x.latent)+begin*1024;
            const auto* hidden = out.hidden+begin*3072;
            const auto* pos = x.pos+begin;
            const auto* sel = x.sel ? x.sel+size_t(begin)*x.n_sel : nullptr;
            const auto* sinks = x.sinks;
            const auto* keys = x.kv_pos;
            const void* lat = x.lat;
            const void* pe = x.pe;
            if (g) {
                auto copy = [&](void* to, const void* from, size_t bytes) {
                    check(cudaMemcpyPeerAsync(to,g,from,0,bytes,s),"EP sequence copy");
                };
                auto& v = r.replica.at(x.block);
                char* dst = v.weights;
                for (int i = 0; i < 5; ++i) {
                    if (!v.loaded) copy(dst,weights[i],plan.bytes[i]);
                    weights[i] = dst;
                    dst += plan.bytes[i];
                }
                v.loaded = true;
                auto* input = reinterpret_cast<uint16_t*>(r.input);
                auto* meta = reinterpret_cast<int32_t*>(input+4096*m);
                if (!out.prepared) {
                    copy(input,qr,m*2048);
                    copy(input+1024*m,hidden,m*6144);
                    copy(meta,pos,m*4);
                }
                qr = input;
                hidden = input+1024*m;
                pos = meta;
                if (sinks) {
                    copy(meta+m,sinks,h*4);
                    sinks = reinterpret_cast<float*>(meta+m);
                }
                if (sel) {
                    copy(meta+m+h,sel,size_t(m)*x.n_sel*4);
                    sel = meta+m+h;
                }
                // Only contiguous calls of this same request can append.
                // A rewind, non-sequential view or new session reloads the
                // whole live prefix (only the visible part of an SWA ring).
                char* rot = v.cache+544*v.capacity;
                char* indices = rot+128*v.capacity;
                auto range = [&](int first, int n) {
                    copy(v.cache+544ull*first,static_cast<const char*>(lat)+544ull*first,544ull*n);
                    copy(rot+128ull*first,static_cast<const char*>(pe)+128ull*first,128ull*n);
                    if (!x.ring && keys) copy(indices+4ull*first,keys+first,4ull*n);
                };
                int from = v.epoch == prefix_epoch && v.end == base ? base : 0;
                v.linear = x.linear && (x.ring || (keys && (!from || v.linear)));
                if (x.ring) {
                    from = std::max(from,base-x.window+1);
                    const int slot = from & x.ring;
                    const int count = std::min(x.n_kv-from,x.ring+1-slot);
                    range(slot,count);
                    if (from+count < x.n_kv) range(0,x.n_kv-from-count);
                } else {
                    range(from,x.n_kv-from);
                    if (keys) keys = reinterpret_cast<const int32_t*>(indices);
                }
                lat = v.cache;
                pe = rot;
                v.end = x.n_kv;
                v.epoch = prefix_epoch;
            }
            auto* q = r.parts;
            auto* y = q + 256*ne;
            auto* rope = y + 256*ne;
            auto* qa = q + 640*ne;
            void* sc = qa + 512*ne;
            if (!r.wo->native(qr,x.qt,weights[0],q,m,width,1024))
                throw std::runtime_error("EP sequence QB");
            rope_norm(q,rope,64,64,h,m,pos,x.rope_base,s,256,192);
            mla_absorb(q,weights[1],x.kt,256,192,512,h,m,qa,sc,s);
            // The split planner uses heads * query rows. Preserve the
            // unsliced grid size without inflating actual heads or buffers.
            mla_attention(qa,rope,lat,pe,kKvQ8,sinks,weights[2],x.vt,512,64,256,h,m,x.n_kv,
                          pos,keys,x.window,1.f/16.f,y,sc,s,x.stride,nullptr,sel,x.n_sel,x.max_sel,
                          nullptr,x.ring,x.linear,false,nullptr,h*R);
            if (out.raw) check(cudaMemcpyAsync(out.raw+size_t(begin)*width,y,ne*256ull*4,
                                               cudaMemcpyDefault,s),"EP sequence raw output");
            // cuBLAS can change its K reduction at small column counts.
            // Retain the parent shape on those two GEMMs only. Leave the
            // much larger KV attention and absorbed queries fully sharded.
            // The queue has consumed pos, sinks and selection at this point.
            const bool keep_shape = m <= 1024;
            const int cols = keep_shape ? x.rows : m;
            if (keep_shape && g) {
                auto* tail = reinterpret_cast<uint16_t*>(r.input)+4096*m;
                check(cudaMemsetAsync(tail,0,size_t(cols-m)*6144,s),"EP gate padding");
            }
            auto* gate = keep_shape ? rope : q;
            if (!r.wo->native(hidden,out.gate_type,weights[3],gate,cols,width,3072))
                throw std::runtime_error("EP sequence gate");
            auto* gated = reinterpret_cast<uint16_t*>(keep_shape ? q : rope);
            gate_sequence<<<ne,256,0,s>>>(y,gate,gated,256*ne);
            if (keep_shape)
                check(cudaMemsetAsync(gated+size_t(m)*width,0,size_t(cols-m)*width*2,s),"EP WO padding");
            auto* result = out.result+size_t(begin)*3072;
            auto* dst = keep_shape ? rope : g ? q : result;
            if (!r.wo->native(gated,out.wo_type,weights[4],dst,cols,3072,width))
                throw std::runtime_error("EP sequence WO");
            if (g) check(cudaMemcpyPeerAsync(result,0,dst,g,size_t(m)*3072*4,s),"EP sequence gather");
            else if (keep_shape) check(cudaMemcpyAsync(result,dst,size_t(m)*3072*4,
                                                      cudaMemcpyDeviceToDevice,s),"EP local WO");
            check(cudaPeekAtLastError(),"EP sequence launch");
        }
        join(main);
    }

    void verifier_prefix(bool active, int base, void* stream) override {
        mirror_active = active && (attention_mode() & 16);
        const int completed = completed_prompt;
        completed_prompt = -1;
        if (!mirror_active) {
            previous_base = -1;
            return;
        }
        constexpr size_t count = mirror_layers*kMirrorCtas;
        if (!mirror_cursors) mirror_cursors = a[0].template alloc<int>(count);
        if (previous_base < 0 && base > 0 && completed == base) {
            // A normal sequence pass has already joined the same KV writes
            // to every peer stream. Seed only layers for which every peer
            // has this exact prefix, with matching linear slot metadata.
            // A skipped layer, a rewind or a session swap still starts at 0.
            MirrorSeeds seeds{};
            static_assert(sizeof(seeds.end)/sizeof(int) == mirror_layers);
            int seeded = 0;
            for (const auto& [block,plan] : sequences) {
                if (!plan.ready || block < 0 || block >= mirror_layers) continue;
                bool valid = true;
                for (int g=1; g<R; ++g) {
                    const auto& v = a[g].replica.at(block);
                    valid &= v.cache && v.linear && v.capacity == plan.capacity &&
                             v.end == base && v.epoch+1 == prefix_epoch;
                }
                if (valid) { seeds.end[block] = base; ++seeded; }
            }
            seed_mirrors<<<mirror_layers,kMirrorCtas,0,static_cast<cudaStream_t>(stream)>>>(mirror_cursors,seeds);
            check(cudaPeekAtLastError(),"EP seed verifier prefix");
            std::fprintf(stderr,"HY4_FLASH_EP_SEED base=%d layers=%d ranks=%d\n",base,seeded,R);
        } else if (previous_base < 0 || base < previous_base || !base)
            check(cudaMemsetAsync(mirror_cursors,0,count*sizeof(int),static_cast<cudaStream_t>(stream)),
                  "EP refresh verifier prefix");
        previous_base = base;
    }

    bool mirror(const AttentionTile& x) {
        if (!mirror_active || x.rows>window || !x.linear || x.slots || x.block<0 ||
            x.block>=mirror_layers || (!x.ring && (x.window || !x.kv_pos)) ||
            (x.ring && (!x.window || x.ring+1<x.rows+x.window-1))) return false;
        const size_t cap = x.ring ? x.ring+1 : x.stride;
        auto [it,first] = mirror_plan.emplace(x.block,false);
        if (!first) return it->second && a[1].replica.at(x.block).capacity == cap;
        const size_t bytes = cap*(x.ring ? 672 : 676);
        // Warm-up only. A declined layer still uses the selected-key or
        // sliding-window scatter and never allocates during capture.
        for (int g=1; g<R; ++g) {
            const auto& v = a[g].replica[x.block];
            if (v.cache) {
                if (v.capacity != cap) return false;
                continue;
            }
            select(g);
            size_t free,total;
            check(cudaMemGetInfo(&free,&total),"EP verifier budget");
            if (free < bytes+sequence_reserve[g]) return false;
        }
        for (int g=1; g<R; ++g) {
            auto& v = a[g].replica[x.block];
            if (!v.cache) {
                select(g);
                v.cache = a[g].template alloc<char>(bytes);
                v.capacity = cap;
            }
        }
        std::fprintf(stderr,"HY4_FLASH_EP_MIRROR block=%d cap=%zu bytes=%zu\n",x.block,cap,bytes);
        return it->second = true;
    }

    void attend(const AttentionTile& x, void* stream) override {
        Restore restore;
        const auto main = static_cast<cudaStream_t>(stream);
        const int h = x.heads / R, m = x.rows, ne = h * m;
        const auto kb = x.kt == 30 ? 192*512*2ull : own::mmvq_weight_bytes(x.kt,192,512);
        const auto vb = x.vt == 30 ? 512*256*2ull : own::mmvq_weight_bytes(x.vt,512,256);
        const size_t qb = x.qb ? own::mmvq_weight_bytes(x.qt,1024,h*256) : 0;
        const bool gemm = m > kGemmT;
        if (x.qb && (!x.latent || !qb || (gemm && !pgemm::dequant_supported(x.qt))))
            throw std::invalid_argument("EP query projection");
        if (m > tile || !kb || !vb || h*576 > picks*dim ||
            (x.resident_rows && (x.ring || m <= window || x.slots || x.resident_rows < 0 ||
                                 x.resident_rows != x.n_kv-m)) ||
            (!x.ring && m > window && (x.n_kv < m || x.n_kv > x.stride)))
            throw std::invalid_argument("EP head geometry");
        const size_t absorbed = size_t(ne)*512*4;
        const bool cached = mirror(x);
        const bool stage_keys = !cached && (attention_mode() & 8) && m <= window && !x.ring && !x.slots &&
            !x.window && x.kv_pos && (!x.sel || (x.n_sel > 0 && x.max_sel >= x.n_sel));
        const size_t scratch = std::max(mla_absorb_scratch_bytes(192,m,h),
            mla_attention_scratch_bytes(512,256,h,m,x.stride,x.max_sel,x.pq != nullptr,x.window,x.heads));
        HeadPackets<R> packets{};
        ProjectionInputs<R> residuals{};
        char* work[R]{};
        // Temporary query slices fit in the otherwise idle routed parts.
        // Preserve prior allocations referenced by already captured graphs.
        for (int g = R-1; g >= 0; --g) {
            auto& r = a[g];
            select(g);
            packets.q[g] = r.parts;
            packets.rope[g] = r.parts + 256*ne;
            // The dequantization slab above is dead once QB has finished.
            // Reuse the space after Q, RoPE and Y for the rest of attention.
            const size_t used = size_t(ne)*576;
            if ((size_t(tile)*dim*picks-used)*sizeof(float) >= absorbed+scratch) {
                work[g] = reinterpret_cast<char*>(r.parts+used);
            } else {
                auto& buffer = r.head_work;
                if (buffer.second < absorbed + scratch) {
                    buffer.first = r.template alloc<char>(absorbed+scratch);
                    buffer.second = absorbed+scratch;
                }
                work[g] = buffer.first;
            }
            if (qb && gemm) prepare_gemm(r);
            if (!g) continue;
            if (qb) {
                residuals.remote[g-1] = reinterpret_cast<uint4*>(r.input);
                auto& image = r.qb_weights[x.block];
                if (!image) {
                    image = r.template alloc<uint8_t>(qb);
                    check(cudaMemcpyPeerAsync(image,g,static_cast<const uint8_t*>(x.qb)+g*qb,
                                              0,qb,r.stream), "EP query weights");
                }
            }
            const size_t rows = cached ? 0 : x.ring ? x.ring+1 : m > window || stage_keys ? x.stride : 0;
            const size_t bytes = rows * (x.ring ? 672 : 672 + sizeof(int32_t));
            if (bytes > r.head_kv.second) {
                if (x.resident_rows) throw std::invalid_argument("EP missing peer KV prefix");
                r.head_kv.first = r.template alloc<char>(bytes);
                r.head_kv.second = bytes;
            }
            packets.ring[g] = cached ? r.replica.at(x.block).cache : r.head_kv.first;
            auto& w = r.head_weights[x.block];
            if (!w) {
                w = r.template alloc<char>((kb+vb)*h);
                check(cudaMemcpyPeerAsync(w,g,static_cast<const char*>(x.kb)+g*h*kb,0,h*kb,r.stream), "EP key weights");
                check(cudaMemcpyPeerAsync(w+h*kb,g,static_cast<const char*>(x.vb)+g*h*vb,0,h*vb,r.stream), "EP value weights");
            }
        }
        int latent_words = 0;
        if (qb) {
            // A single 1024-element row replaces up to 64 projected FP32
            // heads and their rotary channels. r.input is idle until MoE.
            const int n = int((gemm ? size_t(2048)*m : own::act_size(1024,m))/sizeof(uint4));
            latent_words = 4*n;
            if (n < ne || latent_words + 2*m + ne + h > dim*m)
                throw std::invalid_argument("EP query metadata dimensions");
            const QueryMeta meta{x.pos,x.pq ? x.pq->n_kv : x.length,
                                 x.pq ? x.pq->head_of : nullptr,x.sinks,m,h};
            publish_projection<R,true><<<(n+255)/256,256,0,main>>>(
                residuals,static_cast<const uint4*>(x.latent),n,meta);
        } else {
            const int vectors = x.heads*m*64;
            scatter_queries<R><<<(vectors+255)/256,256,0,main>>>(packets,
                reinterpret_cast<const float4*>(x.query),reinterpret_cast<const float4*>(x.rope),x.heads,m);
        }
        const int selection_offset = latent_words+2*m+ne+h;
        const int cells = cached && x.sel && x.n_sel>0 && x.n_sel<=(tile*dim-selection_offset)/m ?
                          x.n_sel*m : 0;
        if (cached) {
            if (cells) for (int g=1; g<R; ++g)
                packets.selections[g] = reinterpret_cast<int32_t*>(a[g].input+selection_offset);
            append_visible<R><<<kMirrorCtas,256,0,main>>>(packets,
                static_cast<const uint4*>(x.lat),static_cast<const uint4*>(x.pe),x.pos,
                m,x.ring ? x.ring+1 : x.stride,x.ring,x.window,
                mirror_cursors+x.block*kMirrorCtas,x.sel,cells);
        } else if (x.ring) {
            scatter_window<R><<<((m+x.window-1)*42+255)/256,256,0,main>>>(packets,
                static_cast<const uint4*>(x.lat), static_cast<const uint4*>(x.pe), x.pos,x.window,m,x.ring);
        } else if (stage_keys) {
            // Reserve the mask in the dense warm-up too. A newly engaged
            // indexer can then be captured without growing this allocation.
            const size_t words = (size_t(x.stride)+31)/32;
            if (visible_slots.second < words)
                visible_slots = {a[0].template alloc<unsigned>(words),words};
            if (x.sel) check(cudaMemsetAsync(visible_slots.first,0,words*sizeof(unsigned),main),
                             "EP clear sparse key marks");
            scatter_visible<R><<<256,256,0,main>>>(packets,
                static_cast<const uint4*>(x.lat),static_cast<const uint4*>(x.pe),x.kv_pos,x.sel,x.n_sel,
                x.pq ? x.pq->n_kv : x.length,x.pq != nullptr,x.n_kv,m,x.stride,visible_slots.first);
        }
        check(cudaPeekAtLastError(), "EP query and ring scatter");
        fork(main);
        for (int g = R-1; g >= 0; --g) {
            auto& r = a[g];
            select(g);
            auto s = r.stream;
            const void* k = g ? r.head_weights.at(x.block) : x.kb;
            const void* v = g ? r.head_weights.at(x.block)+h*kb : x.vb;
            auto* buf = work[g];
            auto* qa = reinterpret_cast<float*>(buf);
            void* sc = buf + absorbed;
            float* y = packets.rope[g] + 64*ne;
            const int32_t* pos = x.pos;
            const int32_t* length = x.length;
            const float* sinks = x.sinks ? x.sinks+g*h : nullptr;
            const MlaPerQuery* pq = x.pq;
            MlaPerQuery local{};
            if (g && qb) {
                pos = reinterpret_cast<const int32_t*>(r.input+latent_words);
                if (sinks) sinks = reinterpret_cast<const float*>(pos+2*m+ne);
                if (pq) {
                    local = *pq;
                    local.n_kv = pos+m;
                    local.head_of = pos+2*m;
                    pq = &local;
                } else if (length) length = pos+m;
            }
            if (qb) {
                const void* weights = g ? r.qb_weights.at(x.block) : x.qb;
                const void* qr = g ? r.input : x.latent;
                if (gemm) {
                    if (!r.wo->native(static_cast<const uint16_t*>(qr),x.qt,weights,packets.q[g],m,h*256,1024))
                        throw std::runtime_error("EP query projection GEMM");
                } else {
                    own::mmvq(x.qt,weights,qr,packets.q[g],1024,h*256,m,s);
                }
                rope_norm(packets.q[g],packets.rope[g],64,64,h,m,pos,x.rope_base,s,256,192);
            }
            // Per-query head indices start at zero on every shard. The
            // same prefix of the original metadata describes that layout.
            mla_absorb(packets.q[g], k, x.kt, 256,192,512,h,m,qa,sc,s,pq);
            const void* lat = x.lat;
            const void* pe = x.pe;
            const int32_t* positions = x.kv_pos;
            if (g && (cached || x.ring || m > window || stage_keys)) {
                char* to = packets.ring[g];
                char* rot = to + size_t(x.ring ? x.ring+1 : x.stride)*544;
                if (!x.ring && cached)
                    positions = reinterpret_cast<const int32_t*>(rot+size_t(x.stride)*128);
                if (!x.ring && !stage_keys && !cached) {
                    const size_t first = x.resident_rows, count = x.n_kv - first;
                    auto append = [&](char* dst, const void* src, size_t width, const char* label) {
                        check(cudaMemcpyPeerAsync(dst + first*width,g,
                            static_cast<const char*>(src) + first*width,0,count*width,s),label);
                    };
                    append(to,x.lat,544,"EP latent KV");
                    append(rot,x.pe,128,"EP rope KV");
                    // sel_slots and the attention kernel repeatedly look up
                    // positions. Keep their random reads off the peer link.
                    if (positions) {
                        char* local = rot + size_t(x.stride)*128;
                        append(local,positions,sizeof(int32_t),"EP key positions");
                        positions = reinterpret_cast<int32_t*>(local);
                    }
                }
                lat = to;
                pe = rot;
            }
            mla_attention(qa, packets.rope[g], lat, pe, kKvQ8, sinks, v, x.vt,
                          512,64,256,h,m,x.n_kv,pos,positions,x.window,1.0f/16.0f,y,sc,s,
                          x.stride,pq ? nullptr : length,g && cells ? packets.selections[g] : x.sel,x.n_sel,x.max_sel,
                          pq,x.ring,x.linear,x.slots,nullptr,x.heads);
            gather_heads<<<(ne*64+255)/256,256,0,s>>>(reinterpret_cast<float4*>(x.result),
                reinterpret_cast<const float4*>(y),g,R,h*64,ne*64);
            check(cudaPeekAtLastError(), "EP head return");
        }
        join(main);
        const int bit = 1 << (int(x.window != 0)*2 + int(m <= window));
        if (!(reported_heads & bit)) {
            std::fprintf(stderr, "HY4_FLASH_EP_HEADS block=%d rows=%d heads=%d local=%d ring=%d qb=%d\n",
                         x.block,m,x.heads,h,x.ring,int(qb != 0));
            reported_heads |= bit;
        }
    }

    bool project_prompt(int block, int type, const void* weight, const uint16_t* input,
                        float* output, int in, int cols, int rows, void* stream) override {
        static const bool enabled = [] {
            const auto* v = std::getenv("STRATA_HY4_FLASH_EP_WO");
            return v && std::atoi(v) != 0;
        }();
        if (!enabled || !input || rows < 128 || rows > tile || cols != 3072 || in > 16384 ||
            in <= 0 || in%256 || !pgemm::dequant_supported(type) || !own::mmvq_supported(type))
            return false;
        Restore restore;
        auto main = static_cast<cudaStream_t>(stream);
        const size_t bytes = own::mmvq_weight_bytes(type, in, cols);
        if (!bytes) return false;
        fork(main);
        for (int g = R-1; g >= 0; --g) {
            select(g);
            auto& r = a[g];
            if (!g && !reported_wo) {
                std::fprintf(stderr, "HY4_FLASH_EP_WO ranks=%d rows=%d\n", R, rows);
                reported_wo = true;
            }
            prepare_gemm(r);
            const int start = rows*g/R, count = rows*(g+1)/R - start;
            const auto* x = input + start*in;
            auto* y = output + start*cols;
            const void* w = weight;
            if (g) {
                auto& cached = r.wo_weights[block];
                if (!cached) {
                    cached = r.template alloc<uint8_t>(bytes);
                    check(cudaMemcpyPeerAsync(cached, g, weight, 0, bytes, r.stream), "EP WO weights");
                }
                w = cached;
                // The routed parts are idle until after attention. A token
                // needs at most 8192 floats for input and 3072 for output.
                static_assert(8192 + 3072 <= dim*picks);
                check(cudaMemcpyPeerAsync(r.parts, g, x, 0, count*in*2, r.stream), "EP WO input");
                x = reinterpret_cast<uint16_t*>(r.parts);
                y = r.parts + count*(in/2);
            }
            if (!r.wo->native(x, type, w, y, count, cols, in))
                throw std::runtime_error("EP output projection GEMM");
            if (g) check(cudaMemcpyPeerAsync(output + start*cols, 0, y, g, count*cols*4,
                                              r.stream), "EP WO result");
        }
        join(main);
        return true;
    }

    bool project(int block, bool shared, int type, const void* weight, const void* q8, float* out,
                 int in, int cols, int rows, void* stream) override {
        const bool vocab = direct_tp && block == -1 && !shared && cols == 120832 && in == 3072;
        if (!tp || rows < 1 || rows > window || !q8 || !weight || !out || (cols != 3072 && !vocab) ||
            in <= 0 || in > 16384 || !own::mmvq_supported(type))
            return false;
        Restore restore;
        auto main = static_cast<cudaStream_t>(stream);
        const int width = cols / R;
        const size_t bytes = own::mmvq_weight_bytes(type, in, width);
        if (direct_tp) {
            ProjectionInputs<R> dst{};
            for (int g = 1; g < R; ++g)
                dst.remote[g-1] = reinterpret_cast<uint4*>(a[g].q);
            const int n = int(own::act_size(in, rows)/sizeof(uint4));
            publish_projection<R><<<(n+255)/256,256,0,main>>>(dst, static_cast<const uint4*>(q8), n, {});
            check(cudaPeekAtLastError(), "TP posted Q8 image");
        }
        fork(main);
        for (int g = R-1; g >= 0; --g) {
            select(g);
            auto& r = a[g];
            const void* w = weight;
            if (g && !shared && r.wo_weights.count(block)) {
                w = r.wo_weights.at(block) + bytes*g;
            } else if (g) {
                auto& cached = r.projections[{block,shared}];
                if (!cached) {
                    cached = r.template alloc<uint8_t>(bytes);
                    check(cudaMemcpyPeerAsync(cached, g, static_cast<const uint8_t*>(weight) + bytes*g,
                                              0, bytes, r.stream), "TP weights");
                }
                w = cached;
            }
            if (direct_tp) {
                // Disjoint output rows in primary memory. The join below
                // fences all producers before normalization or sampling.
                own::mmvq_strided(type, w, g ? r.q : q8, out + g*width, in, width, rows, cols, r.stream);
                continue;
            }
            check(cudaMemcpyAsync(r.q, q8, own::act_size(in, rows), cudaMemcpyDefault, r.stream), "TP input");
            own::mmvq(type, w, r.q, r.projection, in, width, rows, r.stream);
            put_rows<<<(rows*width+255)/256,256,0,r.stream>>>(out, r.projection, g*width, cols, width, rows*width);
            check(cudaPeekAtLastError(), "TP output");
        }
        join(main);
        return true;
    }

    void cancel_steps() noexcept override { stepping = false; }

    void capture_steps(void* stream) override {
        if (!steps.local[0]) return;
        select(0);
        fork(static_cast<cudaStream_t>(stream));
        select(0);
        stepping = true;
    }

    void capture_status(void* stream) override {
        if (stepping) {
            stepping = false;
            join(static_cast<cudaStream_t>(stream));
        }
        if (!status_dev) return;
        RankErrors<R> sources{};
        for (int g=0; g<R; ++g) sources.words[g] = box[g].error;
        collect_status<<<1,32,0,static_cast<cudaStream_t>(stream)>>>(sources,status_dev);
        check(cudaPeekAtLastError(),"EP collect status");
    }

    Stats finish(int replay_rows, bool captured_status = false) override {
        // The primary graph already waited for every producer and the
        // caller waited for that graph. Keep all error bits, without R
        // additional context switches and blocking one-word DMA calls.
        if (captured_status && replay_rows && status_host) {
            for (int g=0; g<R; ++g)
                if (status_host[g]) throw std::runtime_error("EP collective failed on rank " +
                    std::to_string(g) + ", bits " + std::to_string(status_host[g]));
            stats.gpu_picks += replay_rows * picks * long(blocks.size());
            return stats;
        }
        Restore restore;
        for (int g = 0; g < R; ++g) {
            select(g);
            unsigned error;
            check(cudaStreamSynchronize(a[g].stream), "EP completion");
            if (a[g].copy) check(cudaStreamSynchronize(a[g].copy), "EP cold DMA completion");
            check(cudaMemcpy(&error, box[g].error, sizeof(error), cudaMemcpyDeviceToHost), "EP error");
            if (error) throw std::runtime_error("EP collective failed on rank " + std::to_string(g) +
                                                ", bits " + std::to_string(error));
        }
        select(0);
        stats.routed_ms = routed ? routed->ms() : 0;
        routed.reset();
        if (live_slots) for (auto& entry : blocks) entry.second.live_pending = false;
        stats.gpu_picks += replay_rows * picks * long(blocks.size());
        return stats;
    }
};
}  // namespace

std::unique_ptr<Team> Team::create(int ranks, const std::vector<Layer>& layers, size_t budget,
                                   std::array<size_t,4> dense, int chunk, size_t primary_workspace) {
    if (ranks == 2) {
        auto g = std::make_unique<Group<2>>();
        g->init(layers, budget, dense, chunk, primary_workspace);
        return g;
    }
    if (ranks == 4) {
        auto g = std::make_unique<Group<4>>();
        g->init(layers, budget, dense, chunk, primary_workspace);
        return g;
    }
    throw std::invalid_argument("STRATA_HY4_FLASH_EP must be 2 or 4");
}
}  // namespace strata::hy4_flash::peer
