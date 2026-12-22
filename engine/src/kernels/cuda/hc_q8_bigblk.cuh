// src/kernels/cuda/hc_q8_bigblk.cuh - STRATA_HC_Q8_BIGBLK=1 (off by default): the Q8_0 hyper-connection read of a 2048 x 4 / 256 model
// with one large block an SM, for sm_86 cards with 64 SMs or more.  Included by fused_gr.cu.  Every value written equals the default
// pair's bit for bit (gr_down_q8_fast_kernel + gr_up_q8_tc_kernel with the q8_1 tail): the same partials (a row's dot over one
// 1024-column chunk is one warp's: 8 steps, x y z w, the tsum butterfly), the same sums of squares, the same int8 up projection in
// four splits.  hc_q8_bigblk_parity compares every output byte.
//
// Only the shape differs: every SM gets one block a step, so no block waits for a second wave, and the loads overlap the work.
//   down  64 blocks of 32 rows x 1024 columns (the default: 72, or 136 at T = 1, 2).  Half of the warps load weights while the other half
//         stages the activations, and an inject row is one more row of the last warp instead of 8 more blocks.
//   up    64 blocks of 32 columns (the default: 256 of 8, each reading every partial again).  Every global read is issued at the start,
//         the partials are reduced to lo while the weights arrive, a lane owns a column's four streams, and a block owns its q8_1
//         group, so nothing is counted.
#pragma once
constexpr int HCB_ROWS = 32, HCB_RG = LR / HCB_ROWS, HCB_RPW = 2;         // rows a down block; row groups; rows a warp
constexpr int HCB_COLS = 32, HCB_UP = N / HCB_COLS, HCB_THREADS = 512;    // columns an up block; blocks; threads of either

template <int T> struct HcBigDown {   // only what the kernel reads: GrMulti is 1.2 KB a launch
    const float *R[T], *bo[T], *ij[T];
    const float* w_norm;
    const uint8_t* w;
    const void* w_inj;      // D bf16 values a row, or Q8_0 blocks as the down rows (inj_q8)
    float *part, *ssg;
    bool apply, inj_q8;
};
template <int T> struct HcBigUp {
    const float *R[T], *bo[T], *ij[T];
    float *R_out[T], *rs[T], *inj[T], *mixed[T];
    uint8_t* q81[T];
    const float *w_norm, *part, *ssg;
    const uint8_t* w;
    float eps;
    bool apply, has_inj;
};

template <int T>
__global__ void __launch_bounds__(HCB_THREADS, 1) gr_down_q8_bigblk_kernel(const HcBigDown<T> m) {
    constexpr int RPW = HCB_RPW, WR = HCB_ROWS / RPW, P = pow2_ceil(T);
    static_assert(32 * WR == HCB_THREADS, "a warp every RPW rows");
    __shared__ __align__(16) float xs[T][Q8_KC];
    __shared__ float red[8][T];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int rg = blockIdx.x, kc = blockIdx.y, c = kc / Q8_CPS;
    const bool inj = warp == WR - 1 && m.w_inj != nullptr && rg < HC;    // this warp also has inject row rg
    const int sub = lane & 7, bl = lane >> 3;
    const int tk = tsum_token<P>(lane);
    const bool owner = lane == tsum_lane<P>(tk) && tk < T;
    uint32_t q[RPW][Q8_SPB], dh[RPW][Q8_SPB];
    uint2 ib[Q8_SPB];
    auto weights = [&] {   // loads only
#pragma unroll
        for (int s = 0; s < Q8_SPB; ++s)
#pragma unroll
            for (int r = 0; r < RPW; ++r) {
                const uint8_t* blk = m.w + ((size_t) (rg * HCB_ROWS + warp * RPW + r) * (D / 32) + kc * (Q8_KC / 32) + 4 * s + bl) * Q8B;
                dh[r][s] = q8_ld16(blk);
                q[r][s] = q8_ld16(blk + 2 + 4 * sub) | q8_ld16(blk + 4 + 4 * sub) << 16;
            }
        if (inj)
#pragma unroll
            for (int s = 0; s < Q8_SPB; ++s)
                if (m.inj_q8) {
                    const uint8_t* blk = (const uint8_t*) m.w_inj + ((size_t) rg * (D / 32) + kc * (Q8_KC / 32) + 4 * s + bl) * Q8B;
                    ib[s].y = q8_ld16(blk);
                    ib[s].x = q8_ld16(blk + 2 + 4 * sub) | q8_ld16(blk + 4 + 4 * sub) << 16;
                } else
                    ib[s] = __ldg(reinterpret_cast<const uint2*>((const uint16_t*) m.w_inj + (size_t) rg * D + (size_t) kc * Q8_KC + 32 * (4 * s + bl) + 4 * sub));
    };
    // A warp whose loads fill the L1's miss queue stands still.  So the staging warps ask for their weights only once the activations are
    // in shared memory, and the other half of the block keeps the memory busy until then.
    if (warp < 8) {
        const int col = kc * Q8_KC + 4 * t;
        float4 rr[T], bb[T];
        float ij[T], ssp[P];
        const float4 gn = __ldg(reinterpret_cast<const float4*>(m.w_norm + col));
#pragma unroll
        for (int k = 0; k < T; ++k) rr[k] = __ldg(reinterpret_cast<const float4*>(m.R[k] + col));
        if (m.apply)
#pragma unroll
            for (int k = 0; k < T; ++k) {
                bb[k] = __ldg(reinterpret_cast<const float4*>(m.bo[k] + (col - c * N)));
                ij[k] = __ldg(m.ij[k] + c);
            }
#pragma unroll
        for (int k = 0; k < P; ++k) ssp[k] = 0.0f;
#pragma unroll
        for (int k = 0; k < T; ++k) {
            float4 r = rr[k];
            if (m.apply) {
                const float gw = 2.0f * sigmoidf_(ij[k] / (float) HC);
                r.x = fmaf(bb[k].x, gw, r.x); r.y = fmaf(bb[k].y, gw, r.y);
                r.z = fmaf(bb[k].z, gw, r.z); r.w = fmaf(bb[k].w, gw, r.w);
            }
            if (rg == 0) ssp[k] += r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w;
            *reinterpret_cast<float4*>(&xs[k][4 * t]) = make_float4(r.x * gn.x, r.y * gn.y, r.z * gn.z, r.w * gn.w);
        }
        if (rg == 0) {
            const float v = tsum<P>(ssp, lane);
            if (owner) red[warp][tk] = v;
        }
    } else {
        weights();
    }
    __syncthreads();
    if (warp < 8) weights();
    if (rg == 0 && t < T) {
        float s = 0.0f;
        for (int w = 0; w < 8; ++w) s += red[w][t];
        m.ssg[t * Q8_NKC + kc] = s;
    }
    {
        float acc[RPW][P], aj[P];   // aj: the inject row's
#pragma unroll
        for (int r = 0; r < RPW; ++r)
#pragma unroll
            for (int k = 0; k < P; ++k) acc[r][k] = 0.0f;
#pragma unroll
        for (int k = 0; k < P; ++k) aj[k] = 0.0f;
#pragma unroll
        for (int s = 0; s < Q8_SPB; ++s) {
            const int v = 32 * (4 * s + bl) + 4 * sub;
            float4 w[RPW];
#pragma unroll
            for (int r = 0; r < RPW; ++r) w[r] = q8_four(q[r][s], q8_half(dh[r][s]));
            float4 wj = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (inj) wj = m.inj_q8 ? q8_four(ib[s].x, q8_half(ib[s].y))
                                   : make_float4(__uint_as_float(ib[s].x << 16), __uint_as_float(ib[s].x & 0xffff0000u),
                                                 __uint_as_float(ib[s].y << 16), __uint_as_float(ib[s].y & 0xffff0000u));
#pragma unroll
            for (int k = 0; k < T; ++k) {
                const float4 x = *reinterpret_cast<const float4*>(&xs[k][v]);
#pragma unroll
                for (int r = 0; r < RPW; ++r) {
                    acc[r][k] = fmaf(w[r].x, x.x, acc[r][k]); acc[r][k] = fmaf(w[r].y, x.y, acc[r][k]);
                    acc[r][k] = fmaf(w[r].z, x.z, acc[r][k]); acc[r][k] = fmaf(w[r].w, x.w, acc[r][k]);
                }
                if (inj) {
                    aj[k] = fmaf(wj.x, x.x, aj[k]); aj[k] = fmaf(wj.y, x.y, aj[k]);
                    aj[k] = fmaf(wj.z, x.z, aj[k]); aj[k] = fmaf(wj.w, x.w, aj[k]);
                }
            }
        }
#pragma unroll
        for (int r = 0; r < RPW; ++r) {
            const float v = tsum<P>(acc[r], lane);
            if (owner) m.part[((size_t) tk * Q8_NKC + kc) * PR + rg * HCB_ROWS + warp * RPW + r] = v;
        }
        if (inj) {
            const float v = tsum<P>(aj, lane);
            if (owner) m.part[((size_t) tk * Q8_NKC + kc) * PR + LR + rg] = v;
        }
    }
}

template <int T>
__global__ void __launch_bounds__(HCB_THREADS, 1) gr_up_q8_bigblk_kernel(const HcBigUp<T> m) {
#if STRATA_GR_Q8_TC_SM80
    constexpr int NB = LR / 32, ROW = NB * Q8B, STREAM_U4 = HCB_COLS * ROW / 16, NU4 = HC * STREAM_U4, WPT = (NU4 + 255) / 256;
    static_assert(NB == 8, "a reducing warp a block of 32 of lo");
    __shared__ alignas(16) uint4 s_w[NU4];
    __shared__ alignas(16) int8_t lo_q[T][LR];
    __shared__ float lo_d[T][NB];
    __shared__ float rsS[T][HC];
    __shared__ float p_acc[2][T][HC * HCB_COLS];     // splits 0 + 1, 2 + 3
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int d0 = blockIdx.x * HCB_COLS, col = d0 + lane;
    const int tk = T == 1 ? 0 : warp - 8;            // the epilogue: a warp a token, a lane a column
    const bool epi = warp >= 8 && warp - 8 < T;
    float eR[HC], eN[HC], eJ[HC], eB = 0.0f;
    if (warp >= 8) {
        uint4 wv[WPT];
#pragma unroll
        for (int i = 0; i < WPT; ++i) {
            const int u = t - 256 + i * 256, lc = u / STREAM_U4;
            if (u < NU4) wv[i] = __ldg(reinterpret_cast<const uint4*>(m.w + (size_t) (lc * N + d0) * ROW) + (u - lc * STREAM_U4));
        }
        if (epi) {
#pragma unroll
            for (int sc = 0; sc < HC; ++sc) { eR[sc] = __ldg(m.R[tk] + sc * N + col); eN[sc] = __ldg(m.w_norm + sc * N + col); }
            if (m.apply) {
                eB = __ldg(m.bo[tk] + col);
#pragma unroll
                for (int sc = 0; sc < HC; ++sc) eJ[sc] = __ldg(m.ij[tk] + sc);
            }
        }
#pragma unroll
        for (int i = 0; i < WPT; ++i) if (t - 256 + i * 256 < NU4) s_w[t - 256 + i * 256] = wv[i];
    } else {   // partials -> lo, while the weights are on their way
        const int b = warp, r = b * 32 + lane;
#pragma unroll
        for (int k0 = 0; k0 < T; k0 += 4) {
            constexpr int C = T < 4 ? T : 4;
            float pv[C][Q8_NKC];
            float4 sv[C][2];
#pragma unroll
            for (int j = 0; j < C; ++j) if (k0 + j < T) {
                sv[j][0] = __ldg(reinterpret_cast<const float4*>(m.ssg + (k0 + j) * Q8_NKC));
                sv[j][1] = __ldg(reinterpret_cast<const float4*>(m.ssg + (k0 + j) * Q8_NKC) + 1);
#pragma unroll
                for (int i = 0; i < Q8_NKC; ++i) pv[j][i] = __ldg(m.part + ((size_t) (k0 + j) * Q8_NKC + i) * PR + r);
            }
#pragma unroll
            for (int j = 0; j < C; ++j) if (k0 + j < T) {
                const int k = k0 + j;
                const float ss[HC] = { 0.0f + sv[j][0].x + sv[j][0].y, 0.0f + sv[j][0].z + sv[j][0].w, 0.0f + sv[j][1].x + sv[j][1].y, 0.0f + sv[j][1].z + sv[j][1].w };
                float sum = 0.0f;
#pragma unroll
                for (int cc = 0; cc < HC; ++cc) {
                    const float rs = rsqrtf(ss[cc] / (float) N + m.eps);
                    if (warp == 0 && lane == cc) { rsS[k][cc] = rs; if (blockIdx.x == 0) m.rs[k][cc] = rs; }
                    float p = 0.0f;
#pragma unroll
                    for (int i = 0; i < Q8_CPS; ++i) p += pv[j][cc * Q8_CPS + i];
                    sum = fmaf(rs, p, sum);
                }
                const float x = sum / (float) HC;
                const float xv = x / (1.0f + __expf(-x));
                float amax = fabsf(xv);
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
                const float dx = amax * (1.0f / 127.0f);
                const float inv = dx > 0.0f ? (1.0f / dx) : 0.0f;
                int qv = dx > 0.0f ? __float2int_rn(xv * inv) : 0;
                qv = max(-127, min(127, qv));
                lo_q[k][r] = (int8_t) qv;
                if (lane == 0) lo_d[k][b] = dx;
            }
        }
    }
    __syncthreads();
    if (blockIdx.x == 0 && m.has_inj && t < T * HC) {
        const int k = T == 1 ? 0 : t / HC, ir = t % HC;   // (a variable index into an array of one would copy the arguments to the stack)
        float sum = 0.0f;
#pragma unroll
        for (int cc = 0; cc < HC; ++cc) {
            float p = 0.0f;
#pragma unroll
            for (int j = 0; j < Q8_CPS; ++j) p += m.part[((size_t) k * Q8_NKC + cc * Q8_CPS + j) * PR + LR + ir];
            sum = fmaf(rsS[k][cc], p, sum);
        }
        m.inj[k][ir] = sum;
    }
    const int g = lane >> 2, tig = lane & 3, t0 = 2 * tig, t1 = t0 + 1;
    static_assert(HCB_THREADS / 32 == 16, "8 groups of 16 rows x 2 halves of a row");
    const int rows = (warp >> 1) * 16, half = warp & 1;
    float pr[4];
#pragma unroll 1
    for (int kh = 2 * half; kh < 2 * half + 2; ++kh) {   // two of the four splits of the 8 blocks along a row
        const uint8_t* w0 = reinterpret_cast<const uint8_t*>(s_w) + (rows + g) * ROW;
        const uint8_t* w1 = w0 + 8 * ROW;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int i = 0; i < NB / 4; ++i) {
            const int b = kh * (NB / 4) + i;
            const uint8_t* blk0 = w0 + b * Q8B;
            const uint8_t* blk1 = w1 + b * Q8B;
            const float dw0 = q8_half(q8_smem_ld16(blk0));
            const float dw1 = q8_half(q8_smem_ld16(blk1));
            const uint32_t a0 = q8_smem_ld16(blk0 + 2 + tig * 4) | (q8_smem_ld16(blk0 + 4 + tig * 4) << 16);
            const uint32_t a2 = q8_smem_ld16(blk0 + 18 + tig * 4) | (q8_smem_ld16(blk0 + 20 + tig * 4) << 16);
            const uint32_t a1 = q8_smem_ld16(blk1 + 2 + tig * 4) | (q8_smem_ld16(blk1 + 4 + tig * 4) << 16);
            const uint32_t a3 = q8_smem_ld16(blk1 + 18 + tig * 4) | (q8_smem_ld16(blk1 + 20 + tig * 4) << 16);
            const uint32_t b0 = (g < T) ? *reinterpret_cast<const uint32_t*>(&lo_q[g][b * 32 + tig * 4]) : 0u;
            const uint32_t b1 = (g < T) ? *reinterpret_cast<const uint32_t*>(&lo_q[g][b * 32 + 16 + tig * 4]) : 0u;
            int32_t d[4] = {0, 0, 0, 0};
            gr_mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);
            if (t0 < T) {
                const float dx0 = lo_d[t0][b];
                acc[0] = fmaf(dw0 * dx0, (float) d[0], acc[0]);
                acc[2] = fmaf(dw1 * dx0, (float) d[2], acc[2]);
            }
            if (t1 < T) {
                const float dx1 = lo_d[t1][b];
                acc[1] = fmaf(dw0 * dx1, (float) d[1], acc[1]);
                acc[3] = fmaf(dw1 * dx1, (float) d[3], acc[3]);
            }
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) pr[i] = (kh & 1) ? pr[i] + acc[i] : acc[i];
    }
    if (t0 < T) { p_acc[half][t0][rows + g] = pr[0]; p_acc[half][t0][rows + 8 + g] = pr[2]; }
    if (t1 < T) { p_acc[half][t1][rows + g] = pr[1]; p_acc[half][t1][rows + 8 + g] = pr[3]; }
    __syncthreads();
    if (!epi) return;
    float sum = 0.0f;
#pragma unroll
    for (int sc = 0; sc < HC; ++sc) {
        const int row = sc * HCB_COLS + lane;
        const float dot = p_acc[0][tk][row] + p_acc[1][tk][row];
        float rv = eR[sc];
        if (m.apply) {
            rv = fmaf(eB, 2.0f * sigmoidf_(eJ[sc] / (float) HC), rv);
            m.R_out[tk][sc * N + col] = rv;
        }
        sum = __fadd_rn(sum, __fmul_rn(rv * eN[sc] * rsS[tk][sc], sigmoidf_(dot)));   // never one fma: the default stores the product
    }
    const float xi = sum / (float) HC;
    m.mixed[tk][col] = xi;
    // the q8_1 image, as gr_q8_tail_n
    float amax = fabsf(xi), qs = xi;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) qs += __shfl_xor_sync(0xffffffffu, qs, o);
    const float d = q8_1_finite(q81_div(amax, 127.0f));
    GrQ81* y = reinterpret_cast<GrQ81*>(m.q81[tk]) + d0 / 32;
    y->qs[lane] = q8_1_quant(xi, d, amax);
    if (lane == 0) y->ds = q8_1_ds(d, qs);
#else
    (void) m;
#endif
}

static std::atomic<long long> g_hc_q8_bigblk_reads{ 0 };   // reads launched (or captured into a graph) by launch_hc_q8_bigblk
// STRATA_HC_Q8_BIGBLK=1 on an sm_86 card with 64 SMs or more (read on every call: a verify window's reads are captured once)
static bool hc_q8_bigblk_on() {
    const char* v = std::getenv("STRATA_HC_Q8_BIGBLK");
    if (v == nullptr || v[0] != '1' || !strata::core::q4_opt_enabled()) return false;
    static std::atomic<int> ok[64]{};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void) cudaGetLastError(); return false; }
    int cur = ok[dev].load(std::memory_order_acquire);
    if (cur == 0) {
        int ma = 0, mi = 0, sm = 0;
        const bool good = cudaDeviceGetAttribute(&ma, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                          cudaDeviceGetAttribute(&mi, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess &&
                          cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && ma == 8 && mi == 6 && sm >= HCB_RG * Q8_NKC;
        if (!good) (void) cudaGetLastError();
        cur = good ? 1 : -1;
        ok[dev].store(cur, std::memory_order_release);
    }
    return cur > 0;
}
// False, and nothing launched, unless every token has a q8_1 destination and all share the commit flag and eps.
template <int T> static bool launch_hc_q8_bigblk(const GrMulti& m, float* part, float* ssg, cudaStream_t st, unsigned long long* stamp_buf, int stamp_i0) {
    if constexpr (N == 2048 && HC == 4 && LR == 256 && Q8_KC == 1024) {
        if (!hc_q8_bigblk_on() || m.a[0].q8_mixed == nullptr) return false;
        for (int t = 1; t < T; ++t) if (m.a[t].q8_mixed == nullptr || m.a[t].apply != m.a[0].apply || m.a[t].eps != m.a[0].eps) return false;
        HcBigDown<T> d{};
        HcBigUp<T> u{};
        for (int t = 0; t < T; ++t) {
            const FusedGrArgs& a = m.a[t];
            d.R[t] = u.R[t] = a.R; d.bo[t] = u.bo[t] = a.bo_prev; d.ij[t] = u.ij[t] = a.inj_prev;
            u.R_out[t] = a.R_out; u.rs[t] = a.rs; u.inj[t] = a.inject_out; u.mixed[t] = a.mixed; u.q81[t] = a.q8_mixed;
        }
        const FusedGrArgs& a = m.a[0];
        d.w_norm = u.w_norm = a.w_norm; d.w = a.q8_down; u.w = a.q8_up; d.inj_q8 = a.q8_inject != nullptr;
        d.w_inj = d.inj_q8 ? (const void*) a.q8_inject : a.w_inject; u.has_inj = d.w_inj != nullptr;
        d.part = part; d.ssg = ssg; u.part = part; u.ssg = ssg; d.apply = u.apply = a.apply; u.eps = a.eps;
        if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, (void*) st);
        gr_down_q8_bigblk_kernel<T><<<dim3(HCB_RG, Q8_NKC), HCB_THREADS, 0, st>>>(d);
        if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, (void*) st);
        gr_up_q8_bigblk_kernel<T><<<HCB_UP, HCB_THREADS, 0, st>>>(u);
        if (g_hc_q8_bigblk_reads.fetch_add(1) == 0) std::fprintf(stderr, "strata: STRATA_HC_Q8_BIGBLK=1: the Q8_0 hyper-connection read uses one large block an SM\n");
        return true;
    }
    return false;
}
