// Bit-exact parity test for prefill Method::Exact128 (128x64 INT8 GEMM)
// against Method::Exact (64x64 INT8 GEMM) across swiglu, down, o, and quad qkvg.
#include "glimmer/prefill/linear.hpp"
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace glimmer;
using namespace glimmer::linear;
using namespace glimmer::prefill;
using namespace std;

namespace {
void ck(cudaError_t e) {
    if (e != cudaSuccess) throw runtime_error(cudaGetErrorString(e));
}
void require(bool ok, const string& msg) {
    if (!ok) throw runtime_error(msg);
}
struct Buf {
    vector<void*> ptrs;
    template <class T> T* alloc(size_t n) {
        T* p = nullptr;
        ck(cudaMalloc(&p, n * sizeof(T)));
        ptrs.push_back(p);
        return p;
    }
    template <class T> T* put(const vector<T>& v) {
        T* p = alloc<T>(v.size());
        ck(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
        return p;
    }
    ~Buf() { for (void* p : ptrs) cudaFree(p); }
};

Weight make_weight(Buf& b, int n, int k, unsigned& seed) {
    Layout l{n, k, 0};
    auto rnd = [&] { seed = seed * 1664525u + 1013904223u; return seed; };
    vector<uint8_t> codes(l.bytes());
    for (auto& x : codes) x = uint8_t(rnd() >> 24);
    vector<Params> meta(l.entries());
    for (auto& p : meta) {
        float sc = 0.01f + float((rnd() >> 16) & 255) * 0.0005f;
        float off = -8.0f + float((rnd() >> 16) & 15) * 0.25f;
        p.scale = __half_as_ushort(__float2half(sc));
        p.offset = __half_as_ushort(__float2half(off));
    }
    return Weight{l, b.put(codes), b.put(meta)};
}

A8 make_a8(Buf& b, int m, int k, unsigned& seed) {
    auto rnd = [&] { seed = seed * 1664525u + 1013904223u; return seed; };
    vector<bf> x(size_t(m) * k);
    for (auto& v : x) v = bf((int((rnd() >> 16) % 2049) - 1024) / 512.f);
    bf* dx = b.put(x);
    A8 a{b.alloc<int8_t>(size_t(m) * k), b.alloc<half>(m), b.alloc<int>(size_t(m) * (k / 256))};
    for (int i = 0; i < m; i += 128) {
        A8 part{a.a + size_t(i) * k, a.scale + i, a.sums + size_t(i) * (k / 256)};
        ck(quantize(dx + size_t(i) * k, 128, k, 0, part, nullptr, nullptr, 0));
    }
    ck(cudaDeviceSynchronize());
    return a;
}

void check_exact(const string& label, const bf* ref_d, const bf* got_d, size_t n) {
    vector<bf> ref(n), got(n);
    ck(cudaMemcpy(ref.data(), ref_d, n * sizeof(bf), cudaMemcpyDeviceToHost));
    ck(cudaMemcpy(got.data(), got_d, n * sizeof(bf), cudaMemcpyDeviceToHost));
    size_t diff = 0;
    for (size_t i = 0; i < n; ++i) diff += memcmp(&ref[i], &got[i], sizeof(bf)) != 0;
    cout << label << " diff=" << diff << "/" << n << "\n";
    require(diff == 0, label + " mismatch");
}
}  // namespace

int main() {
    try {
        Buf b;
        unsigned seed = 409089u;
        constexpr int H = 6656, I = 19968, Q = 4096, KV = 256;
        // Allocate synthetic weights with real Muse Glimmer dimensions.
        Weight wq = make_weight(b, Q, H, seed);
        Weight wk = make_weight(b, KV, H, seed);
        Weight wv = make_weight(b, KV, H, seed);
        Weight wgate = make_weight(b, Q, H, seed);
        Weight wo = make_weight(b, H, Q, seed);
        Weight wg = make_weight(b, I, H, seed);
        Weight wu = make_weight(b, I, H, seed);
        Weight wd = make_weight(b, H, I, seed);

        size_t scratch_bytes = 128ull << 20;
        void* scratch = b.alloc<char>(scratch_bytes);
        int* halves = b.alloc<int>(512 * 4);
        bf* out_ref = b.alloc<bf>(size_t(512) * I);
        bf* out_got = b.alloc<bf>(size_t(512) * I);
        bf* dq_ref = b.alloc<bf>(size_t(512) * Q);
        bf* dk_ref = b.alloc<bf>(size_t(512) * KV);
        bf* dv_ref = b.alloc<bf>(size_t(512) * KV);
        bf* dg_ref = b.alloc<bf>(size_t(512) * Q);
        bf* dq_got = b.alloc<bf>(size_t(512) * Q);
        bf* dk_got = b.alloc<bf>(size_t(512) * KV);
        bf* dv_got = b.alloc<bf>(size_t(512) * KV);
        bf* dg_got = b.alloc<bf>(size_t(512) * Q);

        prefill::Linear op_ref(Method::Exact, 64);
        prefill::Linear op_auto(Method::Exact, 0);
        prefill::Linear op_64x128(Method::Exact, 128);
        prefill::Linear op_128x64(Method::Exact128, 64);

        for (int m : {256, 512}) {
            A8 ah = make_a8(b, m, H, seed);
            A8 aq = make_a8(b, m, Q, seed);
            A8 ai = make_a8(b, m, I, seed);

            // 1. SwiGLU (gate + up, Pair=true, split=1)
            {
                Job j{}; j.m = m; j.count = 2; j.swiglu = j.single_silu = true;
                j.w[0] = wg; j.w[1] = wu; j.a = ah; j.split = 1;
                j.rounded = out_ref; ck(op_ref.run(j, scratch, scratch_bytes, 0));
                j.rounded = out_got; ck(op_auto.run(j, scratch, scratch_bytes, 0));
                ck(cudaDeviceSynchronize());
                check_exact("m" + to_string(m) + "_swiglu_auto", out_ref, out_got, size_t(m) * I);
                j.rounded = out_got; ck(op_64x128.run(j, scratch, scratch_bytes, 0));
                ck(cudaDeviceSynchronize());
                check_exact("m" + to_string(m) + "_swiglu_64x128", out_ref, out_got, size_t(m) * I);
                j.rounded = out_got; ck(op_128x64.run(j, scratch, scratch_bytes, 0));
                ck(cudaDeviceSynchronize());
                check_exact("m" + to_string(m) + "_swiglu_128x64", out_ref, out_got, size_t(m) * I);
            }
            // 2. Down (split=4, compact, quarters)
            {
                Job j{}; j.m = m; j.count = 1; j.w[0] = wd; j.a = ai;
                j.split = 4; j.compact = true; j.quarters = true; j.half_sums = halves;
                j.rounded = out_ref; ck(op_ref.run(j, scratch, scratch_bytes, 0));
                j.rounded = out_got; ck(op_auto.run(j, scratch, scratch_bytes, 0));
                ck(cudaDeviceSynchronize());
                check_exact("m" + to_string(m) + "_down_auto", out_ref, out_got, size_t(m) * H);
                j.rounded = out_got; ck(op_64x128.run(j, scratch, scratch_bytes, 0));
                ck(cudaDeviceSynchronize());
                check_exact("m" + to_string(m) + "_down_64x128", out_ref, out_got, size_t(m) * H);
                j.rounded = out_got; ck(op_128x64.run(j, scratch, scratch_bytes, 0));
                ck(cudaDeviceSynchronize());
                check_exact("m" + to_string(m) + "_down_128x64", out_ref, out_got, size_t(m) * H);
            }
            // 3. O projection (Join=true, split=4, compact, quarters)
            {
                Job j{}; j.m = m; j.count = 1; j.w[0] = wo; j.a = aq;
                j.split = 4; j.compact = true; j.quarters = true; j.half_sums = halves;
                j.rounded = out_ref; ck(op_ref.run(j, scratch, scratch_bytes, 0));
                j.rounded = out_got; ck(op_auto.run(j, scratch, scratch_bytes, 0));
                ck(cudaDeviceSynchronize());
                check_exact("m" + to_string(m) + "_o_auto", out_ref, out_got, size_t(m) * H);
                j.rounded = out_got; ck(op_128x64.run(j, scratch, scratch_bytes, 0));
                ck(cudaDeviceSynchronize());
                check_exact("m" + to_string(m) + "_o_128x64", out_ref, out_got, size_t(m) * H);
            }
            // 4. Quad QKVG (count=4, direct outputs, split=4)
            {
                Job j{}; j.m = m; j.count = 4; j.a = ah; j.split = 4; j.compact = true;
                j.w[0] = wq; j.w[1] = wk; j.w[2] = wv; j.w[3] = wgate;
                j.direct[0] = dq_ref; j.direct[1] = dk_ref; j.direct[2] = dv_ref; j.direct[3] = dg_ref;
                ck(op_ref.run(j, scratch, scratch_bytes, 0));
                j.direct[0] = dq_got; j.direct[1] = dk_got; j.direct[2] = dv_got; j.direct[3] = dg_got;
                ck(op_auto.run(j, scratch, scratch_bytes, 0));
                ck(cudaDeviceSynchronize());
                check_exact("m" + to_string(m) + "_q_auto", dq_ref, dq_got, size_t(m) * Q);
                check_exact("m" + to_string(m) + "_k_auto", dk_ref, dk_got, size_t(m) * KV);
                check_exact("m" + to_string(m) + "_v_auto", dv_ref, dv_got, size_t(m) * KV);
                check_exact("m" + to_string(m) + "_gate_auto", dg_ref, dg_got, size_t(m) * Q);
                j.direct[0] = dq_got; j.direct[1] = dk_got; j.direct[2] = dv_got; j.direct[3] = dg_got;
                ck(op_128x64.run(j, scratch, scratch_bytes, 0));
                ck(cudaDeviceSynchronize());
                check_exact("m" + to_string(m) + "_q_128x64", dq_ref, dq_got, size_t(m) * Q);
                check_exact("m" + to_string(m) + "_k_128x64", dk_ref, dk_got, size_t(m) * KV);
                check_exact("m" + to_string(m) + "_v_128x64", dv_ref, dv_got, size_t(m) * KV);
                check_exact("m" + to_string(m) + "_gate_128x64", dg_ref, dg_got, size_t(m) * Q);
            }
        }
        cout << "PASS test_prefill_parity auto/64x128/128x64 bit-exact\n";
        return 0;
    } catch (const exception& e) {
        cerr << "FAIL " << e.what() << "\n";
        return 1;
    }
}
