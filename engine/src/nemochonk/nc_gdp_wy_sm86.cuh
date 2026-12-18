#pragma once
#include "nc_kernels.cuh"
namespace strata::nemochonk::sm86 {
namespace gdp {
using B = __nv_bfloat16;
struct Conv {
    const B *x;
    B *out;
    B *state;
    const B *weight;
    B *hist;
};
struct Args {
    const B *q, *k, *v, *decay, *beta;
    const float *A, *bias;
    float *state;
    B *out;
    int T, H;
    float floor;
    float *hist;
    const B *gate, *weight;
    B *gated;
    float eps;
    int8_t* pack=nullptr;
};
__device__ __forceinline__ float silu(float x) { return x / (1 + expf(-x)); }
__device__ __forceinline__ float sigmoid(float x) { return 1.f / (1.f + expf(-x)); }
__device__ __forceinline__ float decay(Args a, int th, int h) {
    float x = float(a.decay[th]) + a.bias[h];
    return expf(fmaxf(-expf(a.A[h]) * (x <= 20 ? log1pf(expf(x)) : x), a.floor));
}
// The first CTA on the time axis owns the state. Later CTAs only
// need input samples at t-3..t, so they can run concurrently.
static __global__ void conv(Conv q, Conv k, Conv v, int T, int H) {
    int u = blockIdx.x * 128 + threadIdx.x;
    if (u >= 704 * H) return;
    int nq = 128 * H, nk = 384 * H;
    Conv a = u < nq ? q : u < nq + nk ? k : v;
    int C = u < nq ? nq : u < nq + nk ? nk : 192 * H;
    int d = u < nq ? u : u < nq + nk ? u - nq : u - nq - nk;
    int t0 = blockIdx.y * 8;
    B *st = a.state + d * 3;
    const B *p = t0 ? a.x + (t0 - 3) * C + d : st;
    int stride = t0 ? C : 1;
    float l = float(p[0]), m = float(p[stride]), n = float(p[2 * stride]);
    const B *w = a.weight + d * 4;
    for (int t = t0; t < min(t0 + 8, T); t++) {
        float x = float(a.x[t * C + d]);
        float y = fmaf(l, float(w[0]), fmaf(m, float(w[1]), fmaf(n, float(w[2]), x * float(w[3]))));
        a.out[t * C + d] = B(silu(y));
        l = m;
        m = n;
        n = x;
        if (a.hist) {
            B *dst = a.hist + (t * C + d) * 3;
            dst[0] = B(l);
            dst[1] = B(m);
            dst[2] = B(n);
        }
    }
    if (!t0) {
        st[0] = T > 8 ? a.x[(T - 3) * C + d] : B(l);
        st[1] = T > 8 ? a.x[(T - 2) * C + d] : B(m);
        st[2] = T > 8 ? a.x[(T - 1) * C + d] : B(n);
    }
}
__device__ __forceinline__ float sum(float v) {
#pragma unroll
    for (int i = 16; i; i /= 2)
        v += __shfl_xor_sync(~0u, v, i);
    return v;
}
// Preserve stock order within the four groups of 32 scalar dimensions.
__device__ __forceinline__ float dot(float4 a, float4 b) {
    float x = a.x * b.x, y = a.y * b.y, z = a.z * b.z, w = a.w * b.w;
#pragma unroll
    for (int i = 4; i; i /= 2) {
        x += __shfl_xor_sync(~0u, x, i);
        y += __shfl_xor_sync(~0u, y, i);
        z += __shfl_xor_sync(~0u, z, i);
        w += __shfl_xor_sync(~0u, w, i);
    }
    float u = (x + z) + (y + w);
    return __shfl_sync(~0u, u, 0) + __shfl_sync(~0u, u, 8) + __shfl_sync(~0u, u, 16) + __shfl_sync(~0u, u, 24);
}
__device__ __forceinline__ float4 mul(float4 a, float v) {
    return make_float4(a.x * v, a.y * v, a.z * v, a.w * v);
}
__device__ __forceinline__ float4 norm(const B *x, int lane) {
    x += lane * 4;
    float4 a = make_float4(float(x[0]), float(x[1]), float(x[2]), float(x[3]));
    return mul(a, rsqrtf(dot(a, a) + 1e-6f));
}
template <bool Fused, int Rows> static __global__ void recur(Args a) {
    int h = blockIdx.x, l = threadIdx.x % 32, row = blockIdx.y * blockDim.x / 32 * Rows + threadIdx.x / 32 * Rows;
    int off = (h * 64 + row) * 32 + l;
    float4 *state = reinterpret_cast<float4 *>(a.state) + off;
    float4 s[Rows];
    __shared__ float gate[64], ss[2];
#pragma unroll
    for (int j = 0; j < Rows; j++)
        s[j] = state[j * 32];
    for (int t = 0; t < a.T; t++) {
        int th = t * a.H + h;
        float g = decay(a, th, h);
#pragma unroll
        for (int j = 0; j < Rows; j++)
            s[j] = mul(s[j], g);
#pragma unroll
        for (int u = 0; u < 3; u++) {
            int i = th * 3 + u;
            float4 k = norm(a.k + i * 128, l);
            float b = sigmoid(float(a.beta[i]));
#pragma unroll
            for (int j = 0; j < Rows; j++) {
                float d = (float(a.v[i * 64 + row + j]) - dot(s[j], k)) * b;
                s[j].x = fmaf(k.x, d, s[j].x);
                s[j].y = fmaf(k.y, d, s[j].y);
                s[j].z = fmaf(k.z, d, s[j].z);
                s[j].w = fmaf(k.w, d, s[j].w);
            }
        }
        float4 q = mul(norm(a.q + th * 128, l), rsqrtf(128.f));
#pragma unroll
        for (int j = 0; j < Rows; j++) {
            B y = B(dot(s[j], q));
            if (l == j) {
                int at = th * 64 + row + j;
                a.out[at] = y;
                if (Fused) gate[row + j] = float(y) * silu(float(a.gate[at]));
            }
            if (a.hist) reinterpret_cast<float4 *>(a.hist)[t * a.H * 2048 + off + j * 32] = s[j];
        }
        if (Fused) {
            __syncthreads();
            int d = threadIdx.x;
            float x = 0;
            if (d < 64) {
                x = gate[d];
                float p = sum(x * x);
                if (!l) ss[d / 32] = p;
            }
            __syncthreads();
            if (d < 64)
                a.gated[th * 64 + d] = B(x * rsqrtf((ss[0] + ss[1]) / 64 + a.eps) * float(a.weight[h * 64 + d]));
            __syncthreads();
        }
    }
#pragma unroll
    for (int j = 0; j < Rows; j++)
        state[j * 32] = s[j];
}

// WY layout for C=32. Matrices below are row-major, batched by (chunk,head).
// QK=[K;Q], gram=QK*K^T. rhs=[-g_i K_i,V_i]. Padded updates have beta=0.
struct alignas(128) Block {
    float qk[128][128], gram[128][96], rhs[96][192], wu[128][192];
    float r[160][96], y[160][64];
    float beta[96], g[32], total;
};
static __global__ void prepare(Args a, Block *blocks) {
    int b = blockIdx.y, h = b % a.H, t0 = b / a.H * 32;
    int i = blockIdx.x * 4 + threadIdx.x / 32, l = threadIdx.x % 32;
    int t = t0 + (i < 96 ? i / 3 : i - 96), th = t * a.H + h;
    Block &z = blocks[b];
    float4 x = make_float4(0, 0, 0, 0);
    if (t < a.T) x = i < 96 ? norm(a.k + (3 * th + i % 3) * 128, l) : mul(norm(a.q + th * 128, l), rsqrtf(128.f));
    reinterpret_cast<float4 *>(z.qk[i])[l] = x;
    if (i < 96) {
        int at = 3 * th + i % 3;
        if (!l) z.beta[i] = t < a.T ? sigmoid(float(a.beta[at])) : 0;
        if (!l && i % 3 == 0) z.g[i / 3] = t < a.T ? decay(a, th, h) : 1;
        for (int d = l; d < 64; d += 32)
            z.rhs[i][128 + d] = t < a.T ? float(a.v[at * 64 + d]) : 0;
    }
}
// With D_ij = product of g over tokens (j,i], solve
// (I + tril(beta_i D_ij K_i K_j^T,-1)) delta = beta * (V - g K S^T).
// Binary block inversion: [A 0; C D]^-1 has cross term -D^-1 C A^-1.
// Only the cross block changes at each level. No division by a cumulative decay.
template <int M> __device__ __forceinline__ void invert(float (&L)[96][97]) {
    constexpr int bottom = M == 64 ? 32 : M;
    constexpr int items = (96 + 2 * M - 1) / (2 * M) * M * bottom;
    constexpr int count = (items + 255) / 256;
    float v[count];
#pragma unroll
    for (int phase = 0; phase < 2; phase++) {
#pragma unroll
        for (int j = 0; j < count; j++) {
            int id = j * 256 + threadIdx.x;
            int base = id / (M * bottom) * (2 * M), row = base + M + id / M % bottom, col = base + id % M;
            float x = 0;
            if (row < 96) {
#pragma unroll 4
                for (int k = 0; k < (phase ? bottom : M); k++) {
                    int p = base + (phase ? M : 0) + k;
                    x += L[row][p] * L[p][col];
                }
            }
            v[j] = phase ? -x : x;
        }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < count; j++) {
            int id = j * 256 + threadIdx.x;
            int base = id / (M * bottom) * (2 * M), row = base + M + id / M % bottom, col = base + id % M;
            if (row < 96) L[row][col] = v[j];
        }
        __syncthreads();
    }
}
static __global__ void factor(Block *blocks) {
    Block &z = blocks[blockIdx.x];
    __shared__ float L[96][97], g[32][33];
    int id = threadIdx.x;
    if (id < 32) {
        float f = 1;
        for (int j = id; j >= 0; j--) {
            g[id][j + 1] = f;
            f *= z.g[j];
        }
        g[id][0] = f;
    }
    __syncthreads();
    for (int p = id; p < 96 * 96; p += 256) {
        int i = p / 96, j = p % 96;
        L[i][j] = j == i ? 1 : j < i ? z.beta[i] * z.gram[i][j] * g[i / 3][j / 3 + 1] : 0;
    }
    __syncthreads();
    invert<1>(L);
    invert<2>(L);
    invert<4>(L);
    invert<8>(L);
    invert<16>(L);
    invert<32>(L);
    invert<64>(L);
    for (int p = id; p < 96 * 96; p += 256) {
        int i = p / 96, j = p % 96;
        z.gram[i][j] = L[i][j] * z.beta[j];
    }
    for (int p = id; p < 128 * 96; p += 256) {
        int i = p / 128, j = p % 128;
        float k = z.qk[i][j];
        z.rhs[i][j] = -g[i / 3][0] * k;
        z.r[32 + j][i] = g[31][i / 3 + 1] * k;
    }
    for (int p = id; p < 32 * 96; p += 256) {
        int i = p / 96, j = p % 96;
        z.r[i][j] = j / 3 <= i ? g[i][j / 3 + 1] * z.gram[96 + i][j] : 0;
    }
    if (id == 0) z.total = g[31][0];
    for (int p = id; p < 32 * 192; p += 256) {
        int i = p / 192, j = p % 192;
        z.wu[96 + i][j] = j < 128 ? g[i][0] * z.qk[96 + i][j] : 0;
    }
}
static __global__ void store(Args a, Block *blocks, int start) {
    int h = blockIdx.y;
    Block &z = blocks[h];
    for (int p = blockIdx.x * 256 + threadIdx.x; p < 160 * 64; p += gridDim.x * 256) {
        int i = p / 64, j = p % 64;
        float y = z.y[i][j];
        if (i < 32) {
            if (start + i < a.T) a.out[((start + i) * a.H + h) * 64 + j] = B(y + z.wu[96 + i][128 + j]);
        } else {
            int idx = (h * 64 + j) * 128 + i - 32;
            a.state[idx] = fmaf(z.total, a.state[idx], y);
        }
    }
}
} // namespace gdp
inline void nc_gdp_conv_sm86(gdp::Conv q, gdp::Conv k, gdp::Conv v, int T, int H, cudaStream_t stream) {
    gdp::conv<<<dim3((704 * H + 127) / 128, (T + 7) / 8), 128, 0, stream>>>(q, k, v, T, H);
}
inline void nc_gdp_decode_sm86(gdp::Args a, cudaStream_t stream, bool fuse = false) {
    if (fuse)
        gdp::recur<true, 4><<<a.H, 512, 0, stream>>>(a);
    else {
        gdp::recur<false, 2><<<dim3(a.H, 16), 64, 0, stream>>>(a);
        nc_gdp_o_norm_gated(a.out, a.gate, a.weight, a.gated, a.T, a.H, 64, a.eps, stream, a.pack);
    }
}
// Caller owns a stream-bound FP32 cuBLAS handle, host pointer mode.
// Allocate ceil(T/32)*H Blocks. History uses the decode path.
inline cublasStatus_t nc_gdp_wy_sm86(gdp::Args a, gdp::Block *blocks, cublasHandle_t handle,
                                     cudaStream_t stream) {
    using namespace gdp;
    if (a.hist) return CUBLAS_STATUS_INVALID_VALUE;
    int count = (a.T + 31) / 32 * a.H;
    prepare<<<dim3(32, count), 128, 0, stream>>>(a, blocks);
    constexpr long stride = sizeof(Block) / sizeof(float);
    float one = 1, zero = 0;
    auto mm = [&](int M, int N, int K, const float *A, int lda, const float *Bp, int ldb, float *C, int ldc,
                  int batch, bool tr, bool add, bool state) {
        return cublasSgemmStridedBatched(handle, tr ? CUBLAS_OP_T : CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &one, Bp,
                                         ldb, state ? 8192 : stride, A, lda, stride, add ? &one : &zero, C, ldc,
                                         stride, batch);
    };
    auto z = blocks;
    auto rc = mm(128, 96, 128, *z->qk, 128, *z->qk, 128, *z->gram, 96, count, true, false, false);
    if (rc) return rc;
    factor<<<count, 256, 0, stream>>>(z);
    rc = mm(96, 192, 96, *z->gram, 96, *z->rhs, 192, *z->wu, 192, count, false, false, false);
    if (rc) return rc;
    for (int start = 0; start < a.T; start += 32, z += a.H) {
        // First 128 columns contain -W. Add (-W)*S^T to U in the last 64.
        rc = mm(128, 64, 128, *z->wu, 192, a.state, 128, *z->wu + 128, 192, a.H, true, true, true);
        if (rc) return rc;
        rc = mm(160, 64, 96, *z->r, 96, *z->wu + 128, 192, *z->y, 64, a.H, false, false, false);
        if (rc) return rc;
        store<<<dim3(40, a.H), 256, 0, stream>>>(a, z, start);
    }
    nc_gdp_o_norm_gated(a.out, a.gate, a.weight, a.gated, a.T, a.H, 64, a.eps, stream);
    return CUBLAS_STATUS_SUCCESS;
}
} // namespace strata::nemochonk::sm86
