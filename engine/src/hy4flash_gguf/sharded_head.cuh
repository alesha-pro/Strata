// SPDX-License-Identifier: MIT
#include <cfloat>

// Included from head.cu. EP's peer mesh is established and probed before
// this code runs. No peer link is enabled or disabled by the head.
namespace strata::hy4_flash::own {

#if defined(__HIP_PLATFORM_AMD__) || defined(STRATA_USE_HIP)
struct ShardedHead::Impl {};
int ShardedHead::mode() { return false; }
bool ShardedHead::prepare(int, const void*, int, int, int, void*) { return false; }
void ShardedHead::run(const void*, float*, int, int, void*) { throw std::logic_error("CUDA head unavailable"); }
#else

namespace {
void head_check(cudaError_t status, const char* where) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string("TP head ") + where + ": " + cudaGetErrorString(status));
}

// Fan out one activation row image, independently of the number of peers.
// A greedy consumer accepts a sparse score image. Initialize it in parallel
// with the activation stores before publishing the fork event.
__global__ void head_publish(const uint4* input, int count, uint4* one, uint4* two,
                             uint4* three, float4* clear, int fill) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        const uint4 v = input[i];
        one[i] = v;
        if (two) {
            two[i] = v;
            three[i] = v;
        }
        __threadfence_system();
    }
    if (i < fill) {
        // The sampler checks every score for finiteness before its argmax.
        const float z = -FLT_MAX;
        clear[i] = make_float4(z, z, z, z);
    }
}

// Retain the best K per tile. The global best K must be among these,
// including tied scores and a possible single banned token. The consumer
// already picks across the original vocabulary, in original token order.
__global__ void head_candidates(const float* scores, float* logits, int offset, int width,
                                int vocab, int k) {
    const int t = blockIdx.y;
    const int i = threadIdx.x;
    const int first = blockIdx.x * 1024;
    scores += t * width;
    logits += t * vocab + offset;
    __shared__ float values[8];
    __shared__ int ids[8];
    __shared__ int exclude;
    for (int pass = 0; pass < k; ++pass) {
        const int skip = pass ? exclude : -1;
        float best = __int_as_float(0xff800000);
        int id = width;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int col = first + i + 256 * j;
            if (col < width && col != skip) {
                const float v = scores[col];
                if (!isfinite(v)) {
                    if (!pass) logits[col] = v;  // Preserve genuine model errors.
                    continue;
                }
                if (v > best || (v == best && col < id)) { best = v; id = col; }
            }
        }
        for (int d = 16; d; d >>= 1) {
            float other = __shfl_xor_sync(0xffffffffu, best, d);
            int oid = __shfl_xor_sync(0xffffffffu, id, d);
            if (other > best || (other == best && oid < id)) { best = other; id = oid; }
        }
        if (!(i & 31)) { values[i >> 5] = best; ids[i >> 5] = id; }
        __syncthreads();
        if (!i) {
#pragma unroll
            for (int w = 1; w < 8; ++w) {
                if (values[w] > best || (values[w] == best && ids[w] < id)) {
                    best = values[w];
                    id = ids[w];
                }
            }
            exclude = id;
            if (id < width) logits[id] = best;
        }
        __syncthreads();
    }
    if (!i) __threadfence_system();
}

__global__ void head_rows(const float4* scores, float4* logits, int offset4, int width4, int vocab4) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (i < width4) logits[t * vocab4 + offset4 + i] = scores[t * width4 + i];
}

struct HeadDeviceGuard {
    ~HeadDeviceGuard() { cudaSetDevice(0); }
};
} // namespace

struct ShardedHead::Impl {
    struct Rank {
        cudaStream_t stream{};
        cudaEvent_t done{};
        void* weight{};
        uint4* image{};
        float* scores{};
    } rank[4]{};
    cudaEvent_t ready{};
    const void* base{};
    int ranks{}, type{}, input{}, vocab{};

    ~Impl() {
        HeadDeviceGuard guard;
        for (int g = 0; g < ranks; ++g) {
            cudaSetDevice(g);
            auto& r = rank[g];
            if (r.stream) cudaStreamDestroy(r.stream);
            if (r.done) cudaEventDestroy(r.done);
            if (r.image) cudaFree(r.image);
            if (r.scores) cudaFree(r.scores);
            if (r.weight) cudaFree(r.weight);
        }
        cudaSetDevice(0);
        if (ready) cudaEventDestroy(ready);
    }
};

int ShardedHead::mode() {
    static const int on = [] {
        const char* v = std::getenv("STRATA_HY41_TP_HEAD");
        const int value = v ? std::atoi(v) : 0;
        return value == 1 || value == 2 ? value : 0;
    }();
    return on;
}

bool ShardedHead::prepare(int ranks, const void* weights, int type, int input, int vocab, void* stream) {
    if (impl) return impl->base == weights && impl->type == type && impl->ranks == ranks &&
                     impl->vocab == vocab && impl->input == input;
    if ((ranks != 2 && ranks != 4) || !weights || !mmvq_supported(type) || input <= 0 ||
        input % 256 || vocab <= 0 || vocab % (4 * ranks)) return false;
    auto main = static_cast<cudaStream_t>(stream);
    cudaStreamCaptureStatus status{};
    head_check(cudaStreamIsCapturing(main, &status), "capture state");
    if (status != cudaStreamCaptureStatusNone) return false;
    HeadDeviceGuard guard;
    auto h = std::make_unique<Impl>();
    h->ranks = ranks;
    h->base = weights;
    h->type = type;
    h->input = input;
    h->vocab = vocab;
    const int width = vocab / ranks;
    const size_t bytes = mmvq_weight_bytes(type, input, width);
    head_check(cudaEventCreateWithFlags(&h->ready, cudaEventDisableTiming), "ready event");
    head_check(cudaEventRecord(h->ready, main), "weight readiness");
    for (int g = 0; g < ranks; ++g) {
        head_check(cudaSetDevice(g), "initialization device");
        auto& r = h->rank[g];
        head_check(cudaMalloc(&r.scores, size_t(kMaxRows) * width * sizeof(float)), "shard scores");
        if (!g) continue;
        head_check(cudaStreamCreateWithFlags(&r.stream, cudaStreamNonBlocking), "shard stream");
        head_check(cudaEventCreateWithFlags(&r.done, cudaEventDisableTiming), "done event");
        head_check(cudaMalloc(&r.image, act_size(input, kMaxRows)), "shard activations");
        head_check(cudaMalloc(&r.weight, bytes), "shard weights");
        head_check(cudaStreamWaitEvent(r.stream, h->ready, 0), "weight dependency");
        head_check(cudaMemcpyPeerAsync(r.weight, g, static_cast<const char*>(weights) + g * bytes, 0,
                                       bytes, r.stream), "weight copy");
        head_check(cudaStreamSynchronize(r.stream), "weight initialization");
    }
    std::fprintf(stderr, "HY41_TP_HEAD ranks=%d width=%d type=%d bytes_per_rank=%zu\n",
                 ranks, width, type, bytes);
    impl = std::move(h);
    return true;
}

void ShardedHead::run(const void* q8, float* logits, int rows, int candidates, void* stream) {
    if (!impl || !q8 || !logits || rows < 1 || rows > kMaxRows) throw std::logic_error("invalid TP head call");
    HeadDeviceGuard guard;
    auto& h = *impl;
    auto main = static_cast<cudaStream_t>(stream);
    const int width = h.vocab / h.ranks;
    const int count = int(act_size(h.input, rows) / sizeof(uint4));
    const bool sparse = candidates == 1 || candidates == 2;
    const int fill = sparse ? rows * h.vocab / 4 : 0;
    head_publish<<<((count > fill ? count : fill) + 255) / 256, 256, 0, main>>>(
        static_cast<const uint4*>(q8), count, h.rank[1].image, h.rank[2].image,
        h.rank[3].image, reinterpret_cast<float4*>(logits), fill);
    head_check(cudaEventRecord(h.ready, main), "publish");
    for (int g = h.ranks - 1; g >= 0; --g) {
        head_check(cudaSetDevice(g), "rank");
        auto& r = h.rank[g];
        const auto s = g ? r.stream : main;
        if (g) head_check(cudaStreamWaitEvent(s, h.ready, 0), "fork");
        mmvq(h.type, g ? r.weight : h.base, g ? r.image : q8, r.scores, h.input, width, rows, s);
        if (sparse) {
            head_candidates<<<dim3((width + 1023) / 1024, rows), 256, 0, s>>>(
                r.scores, logits, g * width, width, h.vocab, candidates);
        } else {
            head_rows<<<dim3((width / 4 + 255) / 256, rows), 256, 0, s>>>(
                reinterpret_cast<const float4*>(r.scores), reinterpret_cast<float4*>(logits),
                g * width / 4, width / 4, h.vocab / 4);
        }
        head_check(cudaPeekAtLastError(), "result");
        if (g) head_check(cudaEventRecord(r.done, s), "rank complete");
    }
    for (int g = 1; g < h.ranks; ++g)
        head_check(cudaStreamWaitEvent(main, h.rank[g].done, 0), "join");
}
#endif

ShardedHead::ShardedHead() = default;
ShardedHead::~ShardedHead() = default;

}  // namespace strata::hy4_flash::own
