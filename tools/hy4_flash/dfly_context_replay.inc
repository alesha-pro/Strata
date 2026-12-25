// SPDX-License-Identifier: MIT
// Tail of the isolated proposal test. The CPU reference has already applied
// RoPE to each target key. Repack those rows with the device's Q8 KV writer.
const char* input = std::getenv("DFLY_CONTEXT");
require(input, "need DFLY_CONTEXT");
FILE* in = std::fopen(input, "rb");
require(in, "cannot open contexts");
mat_set_decode_equivalent(true);
auto read = [&](void* p, size_t n) { require(std::fread(p, 1, n, in) == n, "short read"); };
const char* tap = std::getenv("DFLY_TAP_DELTA");
const int delta = tap ? std::atoi(tap) : 0;
require(delta >= -1 && delta <= 0, "invalid tap offset");
cap.n_rows = 1;
cap.n_sel = 0;
cap.engaged = false;
using Clock = std::chrono::steady_clock;
auto begin = Clock::now();
for (int n; std::fread(&n, 4, 1, in);) {
    int k;
    read(&k, 4);
    require(n >= 2 && n <= 2040 && k >= 3 && k <= 2040 - n, "unsupported context width");
    const int t = n + k;
    std::vector<int> tokens(t);
    std::vector<float> norm(t * 3072);
    read(tokens.data(), t * 4);
    read(norm.data(), t * 3072 * 4);
    float* kv[5];
    float* pe[5];
    for (int b = 0; b < 5; ++b) {
        require(d.target_layers()[b] == 25 + 4*b, "unexpected DSA layer");
        std::vector<float> raw(t * 576), hkv(t * 512), hpe(t * 64);
        read(raw.data(), t * 576 * 4);
        for (int i = 0; i < t; ++i) {
            std::copy_n(raw.data() + i*576, 512, hkv.data() + i*512);
            std::copy_n(raw.data() + i*576 + 512, 64, hpe.data() + i*64);
        }
        gpu(cudaMalloc(&kv[b], hkv.size() * 4));
        gpu(cudaMalloc(&pe[b], hpe.size() * 4));
        gpu(cudaMemcpy(kv[b], hkv.data(), hkv.size() * 4, cudaMemcpyHostToDevice));
        gpu(cudaMemcpy(pe[b], hpe.data(), hpe.size() * 4, cudaMemcpyHostToDevice));
    }
    for (int i = n; i < t-2; ++i) {
        // Earlier speculative KV at i-1 is replaced by the teacher row.
        // Copy no keys from i or later, even when reusing a longer cache.
        const int start = i == n ? 0 : i-1;
        for (int b = 0; b < 5; ++b)
            require(kv_cache_append(cache, d.target_layers()[b], start, kv[b] + start*512,
                                    pe[b] + start*64, i-start, err, nullptr), err);
        auto* hidden = norm.data() + (i-1+delta)*3072;
        gpu(cudaMemcpy(cap.hidden, hidden, 3072*4, cudaMemcpyHostToDevice));
        gpu(cudaDeviceSynchronize());
        cache.len = i;
        cap.pos_begin = i-1;
        ++cap.generation;
        DflyContext ctx;
        require(dfly_context_from_capture(cap, 0, d.target_layers(), ctx, err), err);
        int32_t picks[7];
        float conf[7];
        // Match dfly_loop's remaining-1 cap, reserving one verifier token.
        const auto result = d.propose(tokens[i], i, ctx, std::min(t-2-i, 7), picks, conf, err);
        require(result == DflyResult::ok, err);
        d.drop_pending();
    }
    for (int b = 0; b < 5; ++b) {
        gpu(cudaFree(kv[b]));
        gpu(cudaFree(pe[b]));
    }
    std::printf("done n=%d k=%d elapsed=%.3f\n", n, k, std::chrono::duration<double>(Clock::now()-begin).count());
    std::fflush(nullptr);
}
require(std::feof(in), "context read failed");
std::fclose(in);
d.unbind();
return 0;
