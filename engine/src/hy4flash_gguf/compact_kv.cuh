// Included inside attention.cu's private namespace. One 256-thread CTA
// follows rms_norm_k's 512-wide reduction tree, then writes KV in place.
struct KvDestination {
    int8_t* latent;
    __half* rope;
    __device__ void write(int pos, int d, int8_t q, __half scale) const {
        int8_t* p = latent + size_t(pos) * 544;
        p[d] = q;
        if (!(d & 31)) reinterpret_cast<__half*>(p + 512)[d / 32] = scale;
    }
    __device__ void rotate(int pos, int j, __half2 pair) const {
        reinterpret_cast<__half2*>(rope)[size_t(pos) * 32 + j] = pair;
    }
};

__global__ void append_latent_k(const float* src, const float* weight, const int* positions,
                                const int* start, float eps, float theta_scale, KvDestination recent,
                                int mask, KvDestination prefix, int keep, KvDestination host,
                                const float* query, float* roped, char* q8) {
    // CTA 0 of each token appends its latent. Each additional CTA owns
    // one query head. Six warps produce the non-rotary Q8 image directly
    // in head-major order, and one rotates the tail in token-major order.
    if (blockIdx.y) {
        const int h = blockIdx.y - 1, heads = gridDim.y - 1;
        const int t = blockIdx.x, i = threadIdx.x;
        const float* x = query + (t * heads + h) * 256;
        if (i < 192) {
            const float v = x[i];
            const float amax = warp_max_f(fabsf(v));
            const bool live = amax >= own::kActFlush;
            const float scale = live ? __fdiv_rn(127.f, amax) : 0.f;
            const int q = max(-127, min(127, int(own::round_half_away_dev(__fmul_rn(v, scale)))));
            char* out = q8 + (h * gridDim.x + t) * 256;
            out[i] = static_cast<char>(q);
            int sum = q;
#pragma unroll
            for (int lane = 16; lane; lane >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, lane);
            if (!(i & 31)) {
                const float d = live ? __fdiv_rn(amax, 127.f) : 0.f;
                reinterpret_cast<float*>(out + 192)[i >> 5] = d;
                reinterpret_cast<float*>(out + 224)[i >> 5] = __fmul_rn(d, float(sum));
            }
        } else if (i < 224) {
            const int j = i - 192;
            const float theta = float(positions[t]) * __powf(theta_scale, float(j));
            const float c = __cosf(theta), s = __sinf(theta);
            const float a = x[192 + 2 * j], b = x[193 + 2 * j];
            float* dst = roped + (t * heads + h) * 64;
            dst[2 * j] = a * c - b * s;
            dst[2 * j + 1] = a * s + b * c;
        }
        return;
    }
    const int i = threadIdx.x, t = blockIdx.x, p = *start + t;
    const int slot = mask ? p & mask : p;
    const float* row = src + size_t(t) * 576;
    const float a = row[i], b = row[i + 256];
    float sum = warp_sum(__fmaf_rn(b, b, __fmaf_rn(a, a, 0.f)));
    __shared__ float partial[8];
    if (!(i & 31)) partial[i >> 5] = sum;
    __syncthreads();
    float total = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) total = __fadd_rn(total, partial[j]);
    const float inv = __fdiv_rn(1.f, __fsqrt_rn(__fadd_rn(__fdiv_rn(total, 512.f), eps)));
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        const int d = i + 256 * k;
        const float v = __fmul_rn(__fmul_rn(k ? b : a, inv), weight[d]);
        const __half scale = __float2half_rn(warp_max_f(fabsf(v)) / 127.f);
        const float step = __half2float(scale);
        const int8_t q = step > 0 ? max(-127, min(127, __float2int_rn(v / step))) : 0;
        recent.write(slot, d, q, scale);
        if (p < keep) prefix.write(p, d, q, scale);
        if (host.latent) host.write(p, d, q, scale);
    }
    if (i < 32) {
        const float theta = float(positions[t]) * __powf(theta_scale, float(i));
        const float c = __cosf(theta), s = __sinf(theta);
        const float x = row[512 + 2 * i], y = row[513 + 2 * i];
        const __half2 pair = __floats2half2_rn(x * c - y * s, x * s + y * c);
        recent.rotate(slot, i, pair);
        if (p < keep) prefix.rotate(p, i, pair);
        if (host.rope) host.rotate(p, i, pair);
    }
}

void append_latent(KvCache& cache, int layer, const float* src, const float* weight, const int* positions,
                   const int* start, int tokens, float eps, float base, void* stream,
                   int heads, const float* query, float* roped, void* q8) {
    auto dst = [layer](const auto& lat, const auto& pe) {
        return KvDestination{static_cast<int8_t*>(lat[layer]), static_cast<__half*>(pe[layer])};
    };
    const bool tier = cache.is_dsa_tiered(layer);
    const int mask = tier ? cache.dsa_recent_slots - 1 : cache.ring_mask_of(layer);
    const int keep = tier && cache.dsa_prefix_slots ? cache.dsa_prefix_slots : 0;
    const auto prefix = keep ? dst(cache.dsa_prefix_cmpr, cache.dsa_prefix_pe) : KvDestination{};
    const auto host = tier ? dst(cache.dev_host_kv_cmpr, cache.dev_host_k_pe) : KvDestination{};
    static_assert(own::act_size(192) == 256);
    append_latent_k<<<dim3(tokens, q8 ? heads + 1 : 1), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        src, weight, positions, start, eps, powf(base, -2.f / 64.f), dst(cache.kv_cmpr, cache.k_pe),
        mask, prefix, keep, host, query, roped, static_cast<char*>(q8));
    if (cudaGetLastError() != cudaSuccess) throw std::runtime_error("compact latent KV append failed");
}

__global__ void split_prompt_k(const float* joined, int na, int nb, float* a, float* b) {
    const int t = blockIdx.x;
    const float* row = joined + size_t(t) * (na + nb);
    for (int i = threadIdx.x; i < na + nb; i += blockDim.x) {
        if (i < na) a[t * na + i] = row[i];
        else b[t * nb + i - na] = row[i];
    }
}
