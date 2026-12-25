// Included in forward.cu. The router's input is still live on the routing
// stream immediately after top-k. Capture it before scratch can be reused.
namespace {
__global__ void trace_half_k(const float* src, __half* dst, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) dst[i] = __float2half_rn(src[i]);
}

void trace_check(cudaError_t status) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string("router trace: ") + cudaGetErrorString(status));
}

struct TraceTile final : SmartExpertCache {
    static constexpr int layers = 41, dim = 3072, k = 16;
    const int capacity;
    Buf half;
    std::array<int, layers> next{};
    int start = 0, size = 0;
    uint16_t* hidden = nullptr;
    int32_t* ids = nullptr;
    cudaEvent_t copied = nullptr;
    bool active = false;

    explicit TraceTile(int n) : capacity(n), half(size_t(n) * dim * sizeof(uint16_t)) {
        if (!half.p) throw std::runtime_error("router trace conversion buffer allocation failed");
        const size_t rows = size_t(n) * layers;
        trace_check(cudaMallocHost(reinterpret_cast<void**>(&hidden), rows * (dim * 2 + k * 4)));
        ids = reinterpret_cast<int32_t*>(hidden + rows * dim);
        const auto rc = cudaEventCreateWithFlags(&copied, cudaEventDisableTiming);
        if (rc != cudaSuccess) {
            cudaFreeHost(hidden);
            trace_check(rc);
        }
    }
    ~TraceTile() override {
        if (active) cudaDeviceSynchronize(); // error during transfer
        cudaEventDestroy(copied);
        cudaFreeHost(hidden);
    }
    void begin(int pos, int n) {
        start = pos;
        size = n;
        next.fill(start);
    }
    void routed(const RouteTap& tap) override {
        const int layer = tap.block - 1;
        if (layer < 0 || layer >= layers || tap.hidden_dim != dim || tap.top_k != k ||
            tap.experts != 512 || !tap.hidden || !tap.ids || tap.tokens < 1 ||
            next[layer] != tap.position || tap.position + tap.tokens > start + size)
            throw std::runtime_error("unexpected Hy4.1 trace span or geometry");
        // Layer-major prefill can retire the stream between calls. Fence use
        // of the reusable conversion buffer without keeping a stale handle.
        const auto stream = static_cast<cudaStream_t>(tap.stream);
        if (active) trace_check(cudaStreamWaitEvent(stream, copied, 0));
        active = true;
        const size_t row = size_t(layer) * capacity + (tap.position - start);
        const int count = tap.tokens * dim;
        trace_half_k<<<(count + 255) / 256, 256, 0, stream>>>(tap.hidden, static_cast<__half*>(half.p), count);
        trace_check(cudaGetLastError());
        trace_check(cudaMemcpyAsync(hidden + row * dim, half.p, count * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
        trace_check(cudaMemcpyAsync(ids + row * k, tap.ids, tap.tokens * k * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        trace_check(cudaEventRecord(copied, stream));
        next[layer] += tap.tokens;
    }
    void flush(const std::vector<int32_t>& tokens, size_t decode_start, std::ostream& routes, std::ostream& states) {
        if (std::any_of(next.begin(), next.end(), [&](int pos) { return pos != start + size; }))
            throw std::runtime_error("missing Hy4.1 router tap");
        trace_check(cudaEventSynchronize(copied));
        active = false;
        // Transpose the layer-major staging area to [position, block-1, channel].
        std::vector<uint16_t> packed(layers * dim);
        for (int t = 0; t < size; ++t) {
            const int pos = start + t;
            const char* phase = size_t(pos) < decode_start ? "prefill" : "decode";
            for (int layer = 0; layer < layers; ++layer) {
                const size_t row = size_t(layer) * capacity + t;
                const int32_t* top = ids + row * k;
                std::memcpy(packed.data() + layer * dim, hidden + row * dim, dim * sizeof(uint16_t));
                routes << "{\"pos\":" << pos << ",\"token_id\":" << tokens[pos] << ",\"phase\":\"" << phase
                       << "\",\"block_id\":" << layer + 1 << ",\"true_top16\":[";
                for (int r = 0; r < k; ++r) {
                    if (top[r] < 0 || top[r] >= 512 || std::find(top, top + r, top[r]) != top + r)
                        throw std::runtime_error("invalid top-16 selection in trace");
                    if (r) routes << ',';
                    routes << top[r];
                }
                routes << "]}\n";
            }
            for (uint16_t v : packed)
                if ((v & 0x7c00) == 0x7c00) throw std::runtime_error("nonfinite FP16 trace input");
            states.write(reinterpret_cast<const char*>(packed.data()), packed.size() * sizeof(uint16_t));
        }
    }
};
}  // namespace

bool forward_router_trace(const std::string& path, const Geometry& g, const std::string& pack,
                          const std::vector<int32_t>& tokens, const std::string& directory, size_t decode_start,
                          std::string& err, ForwardOptions opt) try {
    namespace fs = std::filesystem;
    const fs::path out(directory);
    if (tokens.empty() || !opt.cache || opt.cache->len || opt.on_routing || opt.hooks || decode_start > tokens.size())
        throw std::runtime_error("trace needs a fresh target and exclusive router hooks");
    fs::create_directories(out);
    if (!fs::is_empty(out)) throw std::runtime_error("router trace output directory must be empty");
    std::ofstream routes(out / "router_trace.jsonl.part"), states(out / "hidden.f16.part", std::ios::binary);
    routes.exceptions(std::ios::failbit | std::ios::badbit);
    states.exceptions(std::ios::failbit | std::ios::badbit);
    const int chunk = std::min({int(tokens.size()), 5120, prefill_chunk_max()});
    TraceTile tile(chunk);
    Hooks hooks;
    hooks.cache = &tile;
    opt.hooks = &hooks;
    opt.history = &tokens;
    opt.want_logits = false;
    opt.logits_last_only = true;
    const auto begin = std::chrono::steady_clock::now();
    for (int pos = 0; pos < int(tokens.size()); pos += chunk) {
        const int n = std::min(chunk, int(tokens.size()) - pos);
        tile.begin(pos, n);
        std::vector<int32_t> part(tokens.begin() + pos, tokens.begin() + pos + n);
        std::vector<float> unused;
        if (!forward_prefill(path, g, pack, part, unused, err, opt)) return false;
        tile.flush(tokens, decode_start, routes, states);
    }
    routes.close();
    states.close();
    fs::rename(out / "hidden.f16.part", out / "hidden.f16");
    fs::rename(out / "router_trace.jsonl.part", out / "router_trace.jsonl");
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
    std::ofstream meta(out / "trace.json.part");
    meta.exceptions(std::ios::failbit | std::ios::badbit);
    meta << "{\"mode\":\"teacher-forced\",\"dtype\":\"<f2\",\"shape\":[" << tokens.size()
         << ",41,3072],\"decode_start\":" << decode_start << ",\"seconds\":" << seconds << "}\n";
    meta.close();
    fs::rename(out / "trace.json.part", out / "trace.json");
    std::fprintf(stderr, "HY41_TRACE tokens=%zu decode_start=%zu rows=%zu chunk=%d seconds=%.3f\n",
                 tokens.size(), decode_start, tokens.size() * 41, chunk, seconds);
    return true;
} catch (const std::exception& e) {
    err = e.what();
    return false;
}
