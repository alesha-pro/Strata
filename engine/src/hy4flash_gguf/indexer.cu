#include "strata/hy4flash_gguf/indexer.hpp"
#include "strata/kernels/tree_rows.cuh"
#include "peer_team.hpp"
#include "strata/hy4flash_gguf/round_state.hpp"

#include "strata/hy4flash_gguf/attention.hpp"
#include "strata/hy4flash_gguf/mat.hpp"
#include "strata/hy4flash_gguf/own_decode.hpp"
#include "own/device.hpp"
#include "compact.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/hy4flash_gguf/own.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/pdl.hpp"



#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include "sm86_select.cuh"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace strata::hy4_flash {
namespace {

constexpr int kBlock = 256;
__global__ void commit_carry_k(float* vg,const float* saved,int kd,int kp,int base,int old_end,const RoundVerdict* verdict,const DeviceLoopState* state=nullptr) {
    if(state){base=state->base;old_end+=base;}
    const int pos=verdict->next_position,carry=pos%kp;
    if(!verdict->count||pos==old_end||carry==0||pos/kp==old_end/kp)return;
    const int offset=(pos/kp-base/kp)*kp*2*kd;
    for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<carry*2*kd;i+=gridDim.x*blockDim.x)vg[i]=saved[offset+i];
}
__global__ void commit_counters_k(int* counters,int kp,const RoundVerdict* verdict) {
    if(!threadIdx.x && verdict->count){counters[0]=verdict->next_position%kp;counters[1]=verdict->next_position/kp;}
}

inline int grid_for(long long n) { return (int) ((n + kBlock - 1) / kBlock); }

/// This device's SM count, once. `score_k`'s grid is a multiple of it rather than of the pool count, so the
/// launch does not move with the position - see the note in that kernel.
inline int idx_sm_count() {
    return strata::hy4_flash::own::sm_count();
}

/// Use fixed grids and device counters so the same graph can replay pooling at a new position.
__device__ inline int idx_carry(const int32_t* cnt) { return cnt[0]; }
__device__ inline int idx_npool(const int32_t* cnt) { return cnt[1]; }
__device__ inline int idx_nnew(const int32_t* cnt, int n_tok, int kpool) {
    // A tree stages one possible pool per physical row. A stride of
    // one bypasses the logical carry for staging and scoring only.
    return kpool == 1 ? n_tok : (idx_carry(cnt) + n_tok) / kpool;
}

/// The unfinished group's rows, from the layer's own store into the front of `vgs`.
__global__ void carry_load_k(const float* __restrict__ vg, float* __restrict__ vgs, int key_dim, int kpool,
                             const int32_t* __restrict__ cnt) {
    const long long n = (long long) 2 * key_dim * idx_carry(cnt);
    for (long long i = (long long) blockIdx.x * kBlock + threadIdx.x; i < n;
         i += (long long) gridDim.x * kBlock)
        vgs[i] = vg[i];
}

// A fixed grid copies only the live carry + window rows. Both the copy extent and its
// position change between graph replays, so neither can be a captured host memcpy size.
__global__ void save_window_k(const float* src, float* dst, int kd, int nt, const int32_t* cnt) {
    const long long n = (long long) 2 * kd * (idx_carry(cnt) + nt);
    for (long long i = (long long) blockIdx.x * kBlock + threadIdx.x; i < n;
         i += (long long) gridDim.x * kBlock) dst[i] = src[i];
}

/// Pack `value` and `gate` into the `[2 * key_dim, n]` column layout `pool_k` reads, after the carry.
__global__ void pack_vg(const float* __restrict__ v, const float* __restrict__ g, float* __restrict__ out,
                        int key_dim, int n, const int32_t* __restrict__ cnt, bool reference) {
    const long long base = (long long) 2 * key_dim * idx_carry(cnt);
    const long long total = (long long) key_dim * n;
    for (long long i = (long long) blockIdx.x * kBlock + threadIdx.x; i < total;
         i += (long long) gridDim.x * kBlock) {
        const int d = (int) (i % key_dim), tk = (int) (i / key_dim);
        out[base + (std::size_t)tk * 2 * key_dim + d] = reference ? __half2float(__float2half_rn(v[i])) : v[i];
        out[base + (std::size_t)tk * 2 * key_dim + key_dim + d] =
            reference ? __half2float(__float2half_rn(g[i])) : g[i];
    }
}

/// Launch to reserved capacity and check the live group count on device.
__global__ void pool_k(const float* __restrict__ vgs, const float* __restrict__ ape, float* __restrict__ out,
                       int key_dim, int kpool, int n_tok, const int32_t* __restrict__ cnt,
                       const uint8_t* mask, const int32_t* pos) {
    const int g = (int) blockIdx.x;
    const int d = (int) threadIdx.x;
    if (d >= key_dim) return;
    if (mask ? (pos[g] + 1) % kpool != 0 : g >= idx_nnew(cnt, n_tok, kpool)) {
        out[(std::size_t) g * key_dim + d] = 0.f;
        return;
    }
    const int row = 2 * key_dim;

    // Only rows that close a logical pool reach here. Incoming carry
    // rows precede the root. New members are ancestors of this row.
    auto member = [=](int k) {
        if (!mask) return kpool * g + k;
        const int depth = pos[g] - pos[0] + 1 - kpool + k;
        return idx_carry(cnt) + (depth < 0 ? depth : kernels::tree_row(mask[g], depth));
    };
    // softmax over the kpool members, independently per dimension
    float mx = -INFINITY;
    for (int k = 0; k < kpool; ++k) {
        const float l = vgs[(std::size_t) member(k) * row + key_dim + d] + ape[(std::size_t) k * key_dim + d];
        mx = l > mx ? l : mx;
    }
    float sum = 0.f, acc = 0.f;
    for (int k = 0; k < kpool; ++k) {
        const float l = vgs[(std::size_t) member(k) * row + key_dim + d] + ape[(std::size_t) k * key_dim + d];
        const float e = __expf(l - mx);
        sum += e;
        acc = __fmaf_rn(e, vgs[(std::size_t) member(k) * row + d], acc);
    }
    out[(std::size_t) g * key_dim + d] = acc / sum;
}

// Match the four-row softmax and the pairwise sum used by GGML.
__global__ void reference_pool_four(const float* input, const float* ape, float* out, int kd, const int32_t* cnt,
                                    int nt) {
    const int group = blockIdx.x, channel = threadIdx.x;
    if (channel >= kd) return;
    if (group >= idx_nnew(cnt, nt, 4)) {
        out[size_t(group)*kd+channel]=0.f;
        return;
    }
    float logits[4], values[4];
#pragma unroll
    for (int j = 0; j < 4; j++) {
        const float* row = input + size_t(4 * group + j) * 2 * kd;
        logits[j] = row[kd + channel] + ape[j * kd + channel];
        values[j] = row[channel];
    }
    float mx = fmaxf(fmaxf(logits[0], logits[2]), fmaxf(logits[1], logits[3]));
    for (int j = 0; j < 4; j++)
        logits[j] = __expf(logits[j] - mx);
    const float sum = (logits[0] + logits[2]) + (logits[1] + logits[3]);
    const float inv = __fdividef(1.f, sum);
    for (int j = 0; j < 4; j++)
        values[j] = __fmul_rn(__fmul_rn(logits[j], inv), values[j]);
    out[size_t(group) * kd + channel] =
        __fadd_rn(__fadd_rn(values[0], values[2]), __fadd_rn(values[1], values[3]));
}

/// The first member's position for each group formed in this call: `kpool * (n_pool + g)`. A dead slot gets
/// 0, which is a position the rope accepts and nothing reads.
__global__ void pool_pos(int32_t* __restrict__ pos, int kpool, int max_new, int n_tok,
                         const int32_t* __restrict__ cnt, const int32_t* tree_pos) {
    const int g = (int) blockIdx.x * kBlock + (int) threadIdx.x;
    if (g >= max_new) return;
    if (tree_pos) { pos[g] = tree_pos[g] / kpool * kpool; return; }
    pos[g] = g < idx_nnew(cnt, n_tok, kpool) ? (int32_t) (kpool * (idx_npool(cnt) + g)) : 0;
}

// The scorer computes one value per physical candidate. Restore logical
// pool order before radix selection, including its original tie breaker.
// The kth closing ancestor always has row >= k, so forward copies are safe.
__global__ void tree_scores(float* scores, int stride, int kp, const int32_t* cnt,
                            const uint8_t* mask, const int32_t* pos, int nt) {
    const int t = threadIdx.x;
    if (t >= nt) return;
    float* row = scores + (size_t)t * stride + idx_npool(cnt);
    const int count = (pos[t] + 1) / kp - idx_npool(cnt);
    for (int g = 0; g < count; ++g)
        row[g] = row[kernels::tree_row(mask[t], (g + 1) * kp - 1 - idx_carry(cnt))];
}

/// Append completed keys after the previously pooled keys in F32, F16, BF16, or Q8_0 (per-32 scale).
__global__ void commit_pooled_f32_k(const float* __restrict__ stage, float* __restrict__ pooled, int key_dim,
                                    int max_new, int n_tok, int kpool, const int32_t* __restrict__ cnt) {
    const int n_new = idx_nnew(cnt, n_tok, kpool);
    const long long total = (long long) key_dim * max_new;
    const long long base = (long long) idx_npool(cnt) * key_dim;
    for (long long i = (long long) blockIdx.x * kBlock + threadIdx.x; i < total;
         i += (long long) gridDim.x * kBlock) {
        if (i >= (long long) key_dim * n_new) return;
        pooled[base + i] = stage[i];
    }
}

__global__ void commit_pooled_f16_k(const float* __restrict__ stage, __half* __restrict__ pooled, int key_dim,
                                    int max_new, int n_tok, int kpool, const int32_t* __restrict__ cnt) {
    const int n_new = idx_nnew(cnt, n_tok, kpool);
    const long long total = (long long) key_dim * max_new;
    const long long base = (long long) idx_npool(cnt) * key_dim;
    for (long long i = (long long) blockIdx.x * kBlock + threadIdx.x; i < total;
         i += (long long) gridDim.x * kBlock) {
        if (i >= (long long) key_dim * n_new) return;
        pooled[base + i] = __float2half_rn(stage[i]);
    }
}

__global__ void commit_pooled_bf16_k(const float* __restrict__ stage, __nv_bfloat16* __restrict__ pooled,
                                     int key_dim, int max_new, int n_tok, int kpool,
                                     const int32_t* __restrict__ cnt) {
    const int n_new = idx_nnew(cnt, n_tok, kpool);
    const long long total = (long long) key_dim * max_new;
    const long long base = (long long) idx_npool(cnt) * key_dim;
    for (long long i = (long long) blockIdx.x * kBlock + threadIdx.x; i < total;
         i += (long long) gridDim.x * kBlock) {
        if (i >= (long long) key_dim * n_new) return;
        pooled[base + i] = __float2bfloat16_rn(stage[i]);
    }
}

/// One warp per 32-element sub-block: layout is [int8_t q[key_dim] | __half scale[key_dim/32]].
__global__ void commit_pooled_q8_k(const float* __restrict__ stage, unsigned char* __restrict__ pooled,
                                   int key_dim, int max_new, int n_tok, int kpool,
                                   const int32_t* __restrict__ cnt) {
    const int n_new = cnt != nullptr ? idx_nnew(cnt, n_tok, kpool) : max_new;
    const int base_pool = cnt != nullptr ? idx_npool(cnt) : 0;
    const int n_sb = key_dim >> 5;
    const int total_sb = n_new * n_sb;
    const int lane = (int) (threadIdx.x & 31);
    const int warp = (int) ((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
    const int n_warps = (int) ((gridDim.x * blockDim.x) >> 5);
    const std::size_t row_bytes = (std::size_t) key_dim + (std::size_t) n_sb * 2;
    for (int g = warp; g < total_sb; g += n_warps) {
        const int r = g / n_sb;
        const int sb = g % n_sb;
        const float v = stage[(std::size_t) r * key_dim + sb * 32 + lane];
        float amax = fabsf(v);
#pragma unroll
        for (int m = 16; m; m >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, m));
        const float scale = amax / 127.0f;
        const float inv = scale > 0.0f ? (127.0f / amax) : 0.0f;
        const int qi = __float2int_rn(v * inv);
        const int8_t q = (int8_t) (qi < -127 ? -127 : (qi > 127 ? 127 : qi));
        unsigned char* dst = pooled + (std::size_t) (base_pool + r) * row_bytes;
        reinterpret_cast<int8_t*>(dst)[sb * 32 + lane] = q;
        if (lane == 0) reinterpret_cast<__half*>(dst + key_dim)[sb] = __float2half_rn(scale);
    }
}

__global__ void quantize_pooled_f16_k(const float* __restrict__ src, __half* __restrict__ dst, long long n) {
    for (long long i = (long long) blockIdx.x * kBlock + threadIdx.x; i < n;
         i += (long long) gridDim.x * kBlock)
        dst[i] = __float2half_rn(src[i]);
}

__global__ void quantize_pooled_bf16_k(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst,
                                       long long n) {
    for (long long i = (long long) blockIdx.x * kBlock + threadIdx.x; i < n;
         i += (long long) gridDim.x * kBlock)
        dst[i] = __float2bfloat16_rn(src[i]);
}

/// What is left of the group still being filled, back into the layer's store.
__global__ void carry_store_k(const float* __restrict__ vgs, float* __restrict__ vg, int key_dim, int kpool,
                              int n_tok, const int32_t* __restrict__ cnt) {
    const int have = idx_carry(cnt) + n_tok;
    const int new_carry = have % kpool;
    const long long n = (long long) 2 * key_dim * new_carry;
    const long long from = (long long) 2 * key_dim * (have - new_carry);
    for (long long i = (long long) blockIdx.x * kBlock + threadIdx.x; i < n;
         i += (long long) gridDim.x * kBlock)
        vg[i] = vgs[from + i];
}

/// Advance the device pair, ONCE for all layers - the same rule the host mirror applies to itself.
__global__ void idx_advance_k(int32_t* __restrict__ cnt, int n_tok, int kpool) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    const int have = cnt[0] + n_tok;
    cnt[1] += have / kpool;
    cnt[0] = have % kpool;
}

// Each warp scores one pool, with four consecutive channels per lane.
template <int kHeads, int kDim>
__global__
__launch_bounds__(kDim) void reference_score_k(const float* __restrict__ iq, const float* __restrict__ wgt,
                                               const float* __restrict__ pooled, float* __restrict__ score,
                                               int pool_stride, int kpool, const int32_t* __restrict__ q_pos,
                                               int n_keep, bool select_tail) {
    const int t = blockIdx.y;
    const int pos = q_pos[t];
    const int visible = (pos + (select_tail ? 0 : 1)) / kpool;
    if (visible <= n_keep)
        return;
    static_assert(kDim == 32 * 4);
    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    const int warps_per_block = blockDim.x / 32;
    for (int j = blockIdx.x * warps_per_block + warp; j < visible; j += gridDim.x * warps_per_block) {
        const float* key = pooled + size_t(j) * kDim + 4 * lane;
        float total = 0.f;
        for (int h = 0; h < kHeads; h++) {
            const float* q = iq + (size_t(t) * kHeads + h) * kDim + 4 * lane;
            float dot = 0.f;
            for (int k = 0; k < 4; k++)
                dot = __fmaf_rn(q[k], key[k], dot);
            for (int off = 16; off; off /= 2)
                dot = __fadd_rn(dot, __shfl_xor_sync(0xffffffff, dot, off));
            if (!lane)
                total = __fmaf_rn(fmaxf(dot, 0.f), wgt[size_t(t) * kHeads + h], total);
        }
        if (!lane)
            score[size_t(t) * pool_stride + j] = total;
    }
}

/// Score each (token, pool) by the weighted sum of its rectified head dot products.
template <int kHeads, int kDim>
__global__ __launch_bounds__(kDim) void score_k(const float* __restrict__ iq, const float* __restrict__ wgt,
                                                const float* __restrict__ pooled, float* __restrict__ score,
                                                int pool_stride, int n_tok, int kpool,
                                                const int32_t* __restrict__ cnt) {
    const int t = (int) blockIdx.y;
    if (t >= n_tok) return;
    const int d = (int) threadIdx.x;
    // Grid-stride over pools to decouple launch dimensions from the active sequence length.
    const int n_live = idx_npool(cnt) + idx_nnew(cnt, n_tok, kpool);

    __shared__ float pk[kDim];
    __shared__ float red[kDim / 32];
    for (int j = (int) blockIdx.x; j < n_live; j += (int) gridDim.x) {
        __syncthreads();                       // the previous iteration's readers are done with pk/red
        pk[d] = pooled[(std::size_t) j * kDim + d];
        __syncthreads();
        float total = 0.f;
        for (int h = 0; h < kHeads; ++h) {
            float dot = iq[(std::size_t) t * kHeads * kDim + (std::size_t) h * kDim + d] * pk[d];
            for (int o = 16; o > 0; o >>= 1) dot += __shfl_down_sync(0xffffffff, dot, o);
            if ((d & 31) == 0) red[d / 32] = dot;
            __syncthreads();
            if (d == 0) {
                float s = 0.f;
                for (int w = 0; w < kDim / 32; ++w) s += red[w];
                total = __fmaf_rn(s > 0.f ? s : 0.f, wgt[(std::size_t) t * kHeads + h], total);
            }
            __syncthreads();
        }
        if (d == 0) score[(std::size_t) t * pool_stride + j] = total;
    }
}

/// Scale by `1 / sqrt(key_dim * heads)`, which is where the reference puts the indexer's score scale.
__global__ void scale_k(float* __restrict__ x, float s, long long n) {
    const long long i = (long long) blockIdx.x * kBlock + threadIdx.x;
    if (i < n) x[i] *= s;
}

/// Retain the highest-scoring visible pools and append the mandatory causal tail.
__global__ __launch_bounds__(kBlock) void select_k(const float* __restrict__ score, int32_t* __restrict__ sel,
                                                   int pool_stride, int n_sel, int kpool, int n_keep,
                                                   const int32_t* __restrict__ q_pos, bool select_tail,
                                                   bool reference) {
    const int t = (int) blockIdx.x;
    const float* sc = score + (std::size_t) t * pool_stride;
    int32_t* out = sel + (std::size_t) t * n_sel;
    // FROM `q_pos`, which is already a device array, rather than from a `base_pos` argument that moves with
    // every token and would be baked by a capture.
    const int pos = (int) q_pos[t];
    // `pos / kpool` when the tail is forced: the token's own group is reserved for it and does not compete.
    // Without a forced tail a complete group has to be reachable through coarse recall, so it becomes
    // visible as soon as it completes - `(pos + 1) / kpool`. This model sets kpool_select_tail.
    const int nv = select_tail ? pos / kpool : (pos + 1) / kpool;
    const int keep = nv < n_keep ? nv : n_keep;

    if (reference && nv <= n_keep) {
        for (int j = threadIdx.x; j < n_keep * kpool; j += kBlock)
            out[j] = j < nv * kpool ? j : -1;
        if (select_tail)
            for (int j = threadIdx.x; j < kpool; j += kBlock)
                out[n_keep * kpool + j] = j <= pos % kpool ? nv * kpool + j : -1;
        return;
    }
    // Map float to an unsigned key that compares the same way, so a bisection on the integer is a
    // bisection on the value. Scores can be negative (wgt is unconstrained), so the sign flip matters.
    auto key = [](float f) -> unsigned {
        unsigned u = __float_as_uint(f);
        return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
    };

    // `lo`/`hi` stay identical across the block because every thread reads the same `cnt_s` and applies
    // the same update, so the bisection needs no broadcast of its own.
    __shared__ int cnt_s;
    unsigned lo = 0u, hi = 0xffffffffu;
    for (int it = 0; it < 32; ++it) {
        // Largest key with at least `keep` scores >= it: the kth-largest score itself.
        // Use the upper midpoint so a two-key interval always makes progress, without overflow.
        const unsigned delta = hi - lo;
        const unsigned mid = lo + (delta >> 1) + (delta & 1u);
        int c = 0;
        for (int j = (int) threadIdx.x; j < nv; j += kBlock)
            if (key(sc[j]) >= mid) ++c;
        __syncthreads();
        if (threadIdx.x == 0) cnt_s = 0;
        __syncthreads();
        atomicAdd(&cnt_s, c);
        __syncthreads();
        if (cnt_s >= keep) lo = mid; else hi = mid - 1;
        __syncthreads();
    }

    // Include all keys above the cutoff, then use index order to resolve cutoff ties.
    const unsigned cut = hi;
    __shared__ int ab[kBlock], eq[kBlock];
    const int span = (nv + kBlock - 1) / kBlock;           // CONTIGUOUS per thread, so a scan orders by j
    const int jlo = (int) threadIdx.x * span;
    const int jhi = min(nv, jlo + span);
    {
        int na = 0, ne = 0;
        for (int j = jlo; j < jhi; ++j) {
            const unsigned k = key(sc[j]);
            if (k > cut) ++na;
            else if (k == cut) ++ne;
        }
        ab[threadIdx.x] = na;
        eq[threadIdx.x] = ne;
    }
    __syncthreads();
    if (threadIdx.x == 0) {                                 // exclusive prefix, both at once
        int sa = 0, se = 0;
        for (int i = 0; i < kBlock; ++i) {
            const int na = ab[i], ne = eq[i];
            ab[i] = sa;
            eq[i] = se;
            sa += na;
            se += ne;
        }
        cnt_s = sa;                                         // total strictly above the cut
    }
    __syncthreads();
    {
        const int need_eq = keep - cnt_s;
        int at = ab[threadIdx.x] + min(eq[threadIdx.x], need_eq > 0 ? need_eq : 0);
        int erank = eq[threadIdx.x];
        for (int j = jlo; j < jhi; ++j) {
            const unsigned k = key(sc[j]);
            bool take = false;
            if (k > cut) take = true;
            else if (k == cut) {
                take = erank < need_eq;
                ++erank;
            }
            if (take && at < keep) {
                for (int kk = 0; kk < kpool; ++kk) out[at * kpool + kk] = (int32_t) (kpool * j + kk);
                ++at;
            }
        }
    }
    __syncthreads();

    // Pad absent pools with invalid indices before appending the token's own group.
    for (int s = keep * kpool + (int) threadIdx.x; s < n_keep * kpool; s += kBlock) out[s] = -1;
    if (select_tail) {
        const int n_tail = pos % kpool + 1;
        const int tail_start = kpool * (pos / kpool);
        for (int k = (int) threadIdx.x; k < kpool; k += kBlock)
            out[n_keep * kpool + k] = k < n_tail ? (int32_t) (tail_start + k) : -1;
    }
}

/// Fast sm_86 Tensor-Core indexer scorer for 16 heads x 128 dims (FP16, BF16, or Q8_0 pooled keys).
/// Each warp holds the entire 16x128 query in 32 registers (zero barriers, zero shared memory) and scores
/// 8 pools simultaneously via 8 mma.sync.m16n8k16 instructions.
template<int kFmt, int kWarpsPerBlock>
__device__ __forceinline__ void score_tc_row(const float* iq, const float* wgt, const void* pooled,
                                              float* sc_out, int t, int n_live) {
    const int lane = (int) (threadIdx.x & 31);
    const int warp = (int) (threadIdx.x >> 5);
    const int grp = lane >> 2;   // 0..7
    const int tid = lane & 3;    // 0..3

    const float w0 = wgt[(std::size_t) t * 16 + grp];
    const float w1 = wgt[(std::size_t) t * 16 + grp + 8];
    const float* iq_t = iq + (std::size_t) t * 16 * 128;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    auto pack2 = [](float x0, float x1) -> uint32_t {
        if constexpr (kFmt == kIdxBF16) {
            const __nv_bfloat162 b = __floats2bfloat162_rn(x0, x1);
            return *reinterpret_cast<const uint32_t*>(&b);
        } else {
            const __half2 h = __floats2half2_rn(x0, x1);
            return *reinterpret_cast<const uint32_t*>(&h);
        }
    };

    uint32_t a0[8], a1[8], a2[8], a3[8];
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        const int c0 = ks * 16 + 2 * tid;
        const int c1 = c0 + 8;
        const float* r0 = iq_t + (std::size_t) grp * 128;
        const float* r1 = iq_t + (std::size_t) (grp + 8) * 128;
        a0[ks] = pack2(r0[c0], r0[c0 + 1]);
        a1[ks] = pack2(r1[c0], r1[c0 + 1]);
        a2[ks] = pack2(r0[c1], r0[c1 + 1]);
        a3[ks] = pack2(r1[c1], r1[c1 + 1]);
    }

    const int stride_pools = (int) gridDim.x * kWarpsPerBlock * 8;
    const int start_pool = ((int) blockIdx.x * kWarpsPerBlock + warp) * 8;

    for (int j0 = start_pool; j0 < n_live; j0 += stride_pools) {
        const int j = j0 + grp;
        const bool valid = j < n_live;
        float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;

        if constexpr (kFmt == kIdxF16 || kFmt == kIdxBF16) {
            const uint32_t* row = valid ? (reinterpret_cast<const uint32_t*>(pooled) + (std::size_t) j * 64)
                                        : nullptr;
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const uint32_t b0 = valid ? row[ks * 8 + tid] : 0u;
                const uint32_t b1 = valid ? row[ks * 8 + 4 + tid] : 0u;
                if constexpr (kFmt == kIdxBF16) {
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
                        : "r"(a0[ks]), "r"(a1[ks]), "r"(a2[ks]), "r"(a3[ks]), "r"(b0), "r"(b1),
                          "f"(d0), "f"(d1), "f"(d2), "f"(d3));
                } else {
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
                        : "r"(a0[ks]), "r"(a1[ks]), "r"(a2[ks]), "r"(a3[ks]), "r"(b0), "r"(b1),
                          "f"(d0), "f"(d1), "f"(d2), "f"(d3));
                }
            }
        } else {
            // kIdxQ8: [int8_t q[128] | __half scale[4]] = 136 bytes per pool.
            constexpr std::size_t kQ8Row = 136;
            const unsigned char* row_b =
                valid ? (static_cast<const unsigned char*>(pooled) + (std::size_t) j * kQ8Row) : nullptr;
            const int8_t* q_ptr = reinterpret_cast<const int8_t*>(row_b);
            const __half* sc_ptr = valid ? reinterpret_cast<const __half*>(row_b + 128) : nullptr;
#pragma unroll
            for (int sb = 0; sb < 4; ++sb) {
                const float sc = valid ? __half2float(sc_ptr[sb]) : 0.f;
#pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int ks = sb * 2 + sub;
                    const int c0 = ks * 16 + 2 * tid;
                    const int c1 = c0 + 8;
                    uint32_t b0 = 0u, b1 = 0u;
                    if (valid) {
                        const __half2 h0 = __floats2half2_rn((float) q_ptr[c0] * sc, (float) q_ptr[c0 + 1] * sc);
                        const __half2 h1 = __floats2half2_rn((float) q_ptr[c1] * sc, (float) q_ptr[c1 + 1] * sc);
                        b0 = *reinterpret_cast<const uint32_t*>(&h0);
                        b1 = *reinterpret_cast<const uint32_t*>(&h1);
                    }
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
                        : "r"(a0[ks]), "r"(a1[ks]), "r"(a2[ks]), "r"(a3[ks]), "r"(b0), "r"(b1),
                          "f"(d0), "f"(d1), "f"(d2), "f"(d3));
                }
            }
        }

        float s_even = __fmaf_rn(fmaxf(d0, 0.f), w0, fmaxf(d2, 0.f) * w1);
        float s_odd  = __fmaf_rn(fmaxf(d1, 0.f), w0, fmaxf(d3, 0.f) * w1);
        s_even += __shfl_xor_sync(0xffffffffu, s_even, 4);
        s_even += __shfl_xor_sync(0xffffffffu, s_even, 8);
        s_even += __shfl_xor_sync(0xffffffffu, s_even, 16);
        s_odd  += __shfl_xor_sync(0xffffffffu, s_odd, 4);
        s_odd  += __shfl_xor_sync(0xffffffffu, s_odd, 8);
        s_odd  += __shfl_xor_sync(0xffffffffu, s_odd, 16);
        if (grp == 0) {
            const int je = j0 + 2 * tid;
            if (je < n_live) sc_out[je] = s_even;
            if (je + 1 < n_live) sc_out[je + 1] = s_odd;
        }
    }
#else
    // SIMT fallback for architectures < sm_80.
    const int warp_id = (int) blockIdx.x * kWarpsPerBlock + warp;
    const int n_warps = (int) gridDim.x * kWarpsPerBlock;
    for (int j = warp_id; j < n_live; j += n_warps) {
        float k4[4];
        if constexpr (kFmt == kIdxF16) {
            const __half* row = reinterpret_cast<const __half*>(pooled) + (std::size_t) j * 128 + 4 * lane;
            for (int r = 0; r < 4; ++r) k4[r] = __half2float(row[r]);
        } else if constexpr (kFmt == kIdxBF16) {
            const __nv_bfloat16* row =
                reinterpret_cast<const __nv_bfloat16*>(pooled) + (std::size_t) j * 128 + 4 * lane;
            for (int r = 0; r < 4; ++r) k4[r] = __bfloat162float(row[r]);
        } else {
            const unsigned char* row = static_cast<const unsigned char*>(pooled) + (std::size_t) j * 136;
            const float sc = __half2float(reinterpret_cast<const __half*>(row + 128)[lane >> 3]);
            const int8_t* qp = reinterpret_cast<const int8_t*>(row) + 4 * lane;
            for (int r = 0; r < 4; ++r) k4[r] = (float) qp[r] * sc;
        }
        float total = 0.f;
        for (int h = 0; h < 16; ++h) {
            const float* q = iq_t + (std::size_t) h * 128 + 4 * lane;
            float dot = 0.f;
            for (int r = 0; r < 4; ++r) dot = __fmaf_rn(q[r], k4[r], dot);
            for (int m = 16; m; m >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, m);
            if (lane == 0) total = __fmaf_rn(fmaxf(dot, 0.f), wgt[(std::size_t) t * 16 + h], total);
        }
        if (lane == 0) sc_out[j] = total;
    }
#endif
}

template <int kFmt>
__global__ __launch_bounds__(256) void score_tc_16x128_k(const float* __restrict__ iq,
                                                         const float* __restrict__ wgt,
                                                         const void* __restrict__ pooled,
                                                         float* __restrict__ score, int pool_stride,
                                                         int n_tok, int kpool,
                                                         const int32_t* __restrict__ cnt,
                                                         int n_live_override) {
    const int t = (int) blockIdx.y;
    if (t >= n_tok) return;
    const int n_live = cnt != nullptr ? (idx_npool(cnt) + idx_nnew(cnt, n_tok, kpool)) : n_live_override;
    if (n_live <= 0) return;

    score_tc_row<kFmt,8>(iq, wgt, pooled, score + (std::size_t)t * pool_stride, t, n_live);
}

// Every warp owns a separate query. All warps reuse the same double-buffered
// FP16 key tile. Accumulate each head in the original eight MMA instructions.
constexpr int kScoreWarps = 8;
constexpr int kScoreKeys = 32;
__global__ __launch_bounds__(32*kScoreWarps) void score_shared_k(
        const float* __restrict__ iq, const float* __restrict__ weight,
        const void* __restrict__ pooled, float* __restrict__ scores,
        int stride, int tokens, int kpool, const int* cnt, int live) {
#if __CUDA_ARCH__ >= 800
    constexpr int Warps = kScoreWarps, Keys = kScoreKeys;
    __shared__ __align__(16) __half stage[2][Keys][128];
    const int warp=threadIdx.x/32, lane=threadIdx.x%32, group=lane/4, pair=lane%4;
    const int t=blockIdx.y*Warps+warp;
    const int n=cnt ? idx_npool(cnt)+idx_nnew(cnt,tokens,kpool) : live;
    int start=blockIdx.x*Keys;
    if (start>=n) return;
    auto copy_tile = [&](int buf,int first) {
#pragma unroll
        for (int i=threadIdx.x;i<Keys*16;i+=32*Warps) {
            // A 16-byte segment per lane. Swizzle eight consecutive rows
            // across the banks read by each ldmatrix instruction.
            int r=i/16, c=i%16;
            int slot=first+r;
            const auto* src=static_cast<const __half*>(pooled)+(slot<n ? slot : 0)*128+c*8;
            unsigned dst=__cvta_generic_to_shared(&stage[buf][r][(c^(r&7))*8]);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::
                         "r"(dst), "l"(src), "r"(slot<n ? 16 : 0) : "memory");
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    copy_tile(0,start);
    // Inactive warps still help stage the last (partial) group of rows.
    const int row=min(t,tokens-1);
    const auto* q=iq+(std::size_t)row*16*128+group*128;
    float w0=weight[row*16+group], w1=weight[row*16+group+8];
    auto fp16x2=[](const float* p) {
        float2 v=*reinterpret_cast<const float2*>(p);
        __half2 h=__floats2half2_rn(v.x,v.y);
        return *reinterpret_cast<const unsigned*>(&h);
    };
    uint4 a[8];
#pragma unroll
    for (int k=0;k<8;++k) {
        const float* p=q+k*16+2*pair;
        a[k]={fp16x2(p),fp16x2(p+8*128),fp16x2(p+8),fp16x2(p+8*128+8)};
    }
    // Each wait publishes the next tile. The block barrier also retires
    // the previous tile before any warp can reuse its buffer.
    const int step=Keys*gridDim.x;
    for (int buf=0;start<n;start+=step,buf^=1) {
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        if (start+step<n) copy_tile(buf^1,start+step);
        float4 d[Keys/8]={};
#pragma unroll
        for (int k=0;k<8;++k) {
#pragma unroll
            for (int i=0;i<Keys/16;++i) {
                int r=i*16+(lane&7)+(lane/16)*8;
                int c=((2*k+((lane/8)&1))^(r&7))*8;
                unsigned addr=__cvta_generic_to_shared(&stage[buf][r][c]);
                unsigned b[4];
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                             : "=r"(b[0]),"=r"(b[1]),"=r"(b[2]),"=r"(b[3]) : "r"(addr));
#pragma unroll
                for (int j=0;j<2;++j) {
                    float4& z=d[2*i+j];
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                                 : "+f"(z.x),"+f"(z.y),"+f"(z.z),"+f"(z.w)
                                 : "r"(a[k].x),"r"(a[k].y),"r"(a[k].z),"r"(a[k].w),
                                   "r"(b[2*j]),"r"(b[2*j+1]));
                }
            }
        }
#pragma unroll
        for (int i=0;i<Keys/8;++i) {
            float x=__fmaf_rn(fmaxf(d[i].x,0.f),w0,fmaxf(d[i].z,0.f)*w1);
            float y=__fmaf_rn(fmaxf(d[i].y,0.f),w0,fmaxf(d[i].w,0.f)*w1);
#pragma unroll
            for (int delta=4;delta<=16;delta*=2) {
                x+=__shfl_xor_sync(0xffffffffu,x,delta);
                y+=__shfl_xor_sync(0xffffffffu,y,delta);
            }
            if (!group && t<tokens) {
                int col=start+8*i+2*pair;
                if (col<n) scores[(std::size_t)t*stride+col]=x;
                if (col+1<n) scores[(std::size_t)t*stride+col+1]=y;
            }
        }
    }
#endif
}

int selection_mode() {
    static const int mode = [] {
        const char* v = std::getenv("STRATA_HY41_SAMPLED_TOPK");
        return v ? std::atoi(v) : 0;
    }();
    return mode;
}

// Use the same launch policy for local and peer-owned query rows. Local
// graph replays get the live pool count from the original device counters.
void score_f16(const float* iq, const float* weights, const void* pooled, float* scores,
               int stride, int tokens, int kpool, const int32_t* cnt, int live,
               dim3 fallback, int sms, cudaStream_t stream) {
    if (selection_mode() == 1 && tokens >= 8 && own::compute_major() >= 8 &&
        !(reinterpret_cast<uintptr_t>(pooled) & 15u) && !(reinterpret_cast<uintptr_t>(iq) & 7u)) {
        const int rows = (tokens + kScoreWarps - 1) / kScoreWarps;
        const int tiles = (stride + kScoreKeys - 1) / kScoreKeys;
        // Short verification already covers the SMs with four waves.
        const int waves = tokens <= 8 ? 4 : 12;
        const int blocks = std::min(tiles, (waves * sms + rows - 1) / rows);
        score_shared_k<<<dim3(blocks, rows), 32*kScoreWarps, 0, stream>>>(
            iq, weights, pooled, scores, stride, tokens, kpool, cnt, live);
    } else {
        score_tc_16x128_k<kIdxF16><<<fallback, 256, 0, stream>>>(
            iq, weights, pooled, scores, stride, tokens, kpool, cnt, live);
    }
}

/// Fast warp-per-pool FP32 scorer keeping all 16x128 queries in 8 KB shared memory (zero loop barriers).
__global__ __launch_bounds__(256) void score_fast_f32_16x128_k(const float* __restrict__ iq,
                                                               const float* __restrict__ wgt,
                                                               const float* __restrict__ pooled,
                                                               float* __restrict__ score, int pool_stride,
                                                               int n_tok, int kpool,
                                                               const int32_t* __restrict__ cnt,
                                                               int n_live_override) {
    const int t = (int) blockIdx.y;
    if (t >= n_tok) return;
    const int n_live = cnt != nullptr ? (idx_npool(cnt) + idx_nnew(cnt, n_tok, kpool)) : n_live_override;
    if (n_live <= 0) return;

    __shared__ float iq_s[16 * 128];
    __shared__ float w_s[16];
    const float* iq_t = iq + (std::size_t) t * 16 * 128;
    for (int i = (int) threadIdx.x; i < 16 * 128; i += 256) iq_s[i] = iq_t[i];
    if (threadIdx.x < 16) w_s[threadIdx.x] = wgt[(std::size_t) t * 16 + threadIdx.x];
    __syncthreads();

    const int lane = (int) (threadIdx.x & 31);
    const int warp = (int) (threadIdx.x >> 5);
    constexpr int kWarpsPerBlock = 8;
    const int start = (int) blockIdx.x * kWarpsPerBlock + warp;
    const int step = (int) gridDim.x * kWarpsPerBlock;
    float* sc_out = score + (std::size_t) t * pool_stride;

    for (int j = start; j < n_live; j += step) {
        const float4 kv = reinterpret_cast<const float4*>(pooled + (std::size_t) j * 128)[lane];
        float total = 0.f;
#pragma unroll
        for (int h = 0; h < 16; ++h) {
            const float4 qv = reinterpret_cast<const float4*>(iq_s + h * 128)[lane];
            float dot = qv.x * kv.x + qv.y * kv.y + qv.z * kv.z + qv.w * kv.w;
#pragma unroll
            for (int m = 16; m; m >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, m);
            if (lane == 0) total = __fmaf_rn(fmaxf(dot, 0.f), w_s[h], total);
        }
        if (lane == 0) sc_out[j] = total;
    }
}

/// 3-pass radix histogram top-k select (11 + 11 + 10 bits) with exact index-order tie-breaking
/// matching `select_k`, replacing 32 binary-search passes with at most 3 scans.
constexpr int kSelectBlock = 512;
template<bool Sample>
__device__ __forceinline__ void select_row(const float* sc, int* out, int n_keep, int kpool,
                                          int pos, bool select_tail) {
    const int nv = select_tail ? pos / kpool : (pos + 1) / kpool;
    const int keep = nv < n_keep ? nv : n_keep;

    if (nv <= n_keep) {
        for (int j = (int) threadIdx.x; j < n_keep * kpool; j += kSelectBlock)
            out[j] = j < nv * kpool ? j : -1;
        if (select_tail) {
            const int n_tail = pos % kpool + 1;
            const int tail_start = kpool * (pos / kpool);
            for (int k = (int) threadIdx.x; k < kpool; k += kSelectBlock)
                out[n_keep * kpool + k] = k < n_tail ? (int32_t) (tail_start + k) : -1;
        }
        return;
    }

    if constexpr (Sample) {
        __shared__ flash86::Selection state;
        if (flash86::sampled(state, sc, nv, keep, kpool, out)) {
            if (select_tail)
                for (int k = threadIdx.x; k < kpool; k += kSelectBlock)
                    out[keep*kpool+k] = k <= pos%kpool ? nv*kpool+k : -1;
            return;
        }
    }

    auto key = [](float f) -> uint32_t {
        const uint32_t u = __float_as_uint(f);
        return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
    };

    __shared__ uint32_t hist[2048];
    __shared__ uint32_t chunk[64];
    __shared__ int s_rem;
    __shared__ int s_shift;
    __shared__ uint32_t s_cut;

    if (threadIdx.x == 0) {
        s_rem = keep;
        s_shift = 0;
        s_cut = 0u;
    }
    __syncthreads();

    // Pick highest bucket with suffix sum >= rem, using 64 chunks of 32 buckets.
    auto find_bucket = [&](int n_buckets) {
        const int n_chunks = n_buckets >> 5;
        if ((int) threadIdx.x < n_chunks) {
            uint32_t s = 0u;
            const int base = (int) threadIdx.x * 32;
#pragma unroll
            for (int i = 0; i < 32; ++i) s += hist[base + i];
            chunk[threadIdx.x] = s;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            uint32_t acc = 0u;
            int hit_chunk = 0;
            for (int c = n_chunks - 1; c >= 0; --c) {
                if (acc + chunk[c] >= (uint32_t) s_rem) {
                    hit_chunk = c;
                    break;
                }
                acc += chunk[c];
            }
            int hit_b = hit_chunk * 32;
            for (int i = 31; i >= 0; --i) {
                const int b = hit_chunk * 32 + i;
                if (acc + hist[b] >= (uint32_t) s_rem) {
                    hit_b = b;
                    break;
                }
                acc += hist[b];
            }
            s_rem -= (int) acc;
            s_cut = (uint32_t) hit_b;
        }
        __syncthreads();
    };

    // IndexerCache reserves an extra pool for carry. Its 65,537-float
    // stride at 256K leaves three out of four query rows misaligned for
    // float4. The scalar tail in each pass can cover the entire row.
    const int nv4 = (reinterpret_cast<uintptr_t>(sc) & 15u) == 0 ? nv >> 2 : 0;
    const float4* sc4 = reinterpret_cast<const float4*>(sc);

    // Pass 1: bits 31..21 (2048 buckets)
    for (int i = (int) threadIdx.x; i < 2048; i += kSelectBlock) hist[i] = 0u;
    __syncthreads();
    for (int j4 = (int) threadIdx.x; j4 < nv4; j4 += kSelectBlock) {
        const float4 v = sc4[j4];
        atomicAdd(&hist[key(v.x) >> 21], 1u);
        atomicAdd(&hist[key(v.y) >> 21], 1u);
        atomicAdd(&hist[key(v.z) >> 21], 1u);
        atomicAdd(&hist[key(v.w) >> 21], 1u);
    }
    for (int j = (nv4 << 2) + (int) threadIdx.x; j < nv; j += kSelectBlock)
        atomicAdd(&hist[key(sc[j]) >> 21], 1u);
    __syncthreads();
    find_bucket(2048);
    const uint32_t b1 = s_cut;
    // All warps must finish reading the current histogram and bucket
    // index before any lane starts the next pass or publishes a prefix.
    const bool unique1 = hist[b1] == 1u;
    __syncthreads();
    if (unique1) {
        if (threadIdx.x == 0) { s_shift = 21; s_cut = b1; }
        __syncthreads();
    } else {
        // Pass 2: bits 20..10 (2048 buckets)
        for (int i = (int) threadIdx.x; i < 2048; i += kSelectBlock) hist[i] = 0u;
        __syncthreads();
        for (int j4 = (int) threadIdx.x; j4 < nv4; j4 += kSelectBlock) {
            const float4 v = sc4[j4];
            const uint32_t k0 = key(v.x), k1 = key(v.y), k2 = key(v.z), k3 = key(v.w);
            if ((k0 >> 21) == b1) atomicAdd(&hist[(k0 >> 10) & 0x7FFu], 1u);
            if ((k1 >> 21) == b1) atomicAdd(&hist[(k1 >> 10) & 0x7FFu], 1u);
            if ((k2 >> 21) == b1) atomicAdd(&hist[(k2 >> 10) & 0x7FFu], 1u);
            if ((k3 >> 21) == b1) atomicAdd(&hist[(k3 >> 10) & 0x7FFu], 1u);
        }
        for (int j = (nv4 << 2) + (int) threadIdx.x; j < nv; j += kSelectBlock) {
            const uint32_t k = key(sc[j]);
            if ((k >> 21) == b1) atomicAdd(&hist[(k >> 10) & 0x7FFu], 1u);
        }
        __syncthreads();
        find_bucket(2048);
        const uint32_t b2 = s_cut;
        const uint32_t p2 = (b1 << 11) | b2;
        const bool unique2 = hist[b2] == 1u;
        __syncthreads();
        if (unique2) {
            if (threadIdx.x == 0) { s_shift = 10; s_cut = p2; }
            __syncthreads();
        } else {
            // Pass 3: bits 9..0 (1024 buckets)
            for (int i = (int) threadIdx.x; i < 1024; i += kSelectBlock) hist[i] = 0u;
            __syncthreads();
            for (int j4 = (int) threadIdx.x; j4 < nv4; j4 += kSelectBlock) {
                const float4 v = sc4[j4];
                const uint32_t k0 = key(v.x), k1 = key(v.y), k2 = key(v.z), k3 = key(v.w);
                if ((k0 >> 10) == p2) atomicAdd(&hist[k0 & 0x3FFu], 1u);
                if ((k1 >> 10) == p2) atomicAdd(&hist[k1 & 0x3FFu], 1u);
                if ((k2 >> 10) == p2) atomicAdd(&hist[k2 & 0x3FFu], 1u);
                if ((k3 >> 10) == p2) atomicAdd(&hist[k3 & 0x3FFu], 1u);
            }
            for (int j = (nv4 << 2) + (int) threadIdx.x; j < nv; j += kSelectBlock) {
                const uint32_t k = key(sc[j]);
                if ((k >> 10) == p2) atomicAdd(&hist[k & 0x3FFu], 1u);
            }
            __syncthreads();
            find_bucket(1024);
            if (threadIdx.x == 0) { s_shift = 0; s_cut = (p2 << 10) | s_cut; }
            __syncthreads();
        }
    }

    const int shift = s_shift;
    const uint32_t cut = s_cut;

    const int span = (nv + kSelectBlock - 1) / kSelectBlock;
    const int jlo = (int) threadIdx.x * span;
    const int jhi = min(nv, jlo + span);
    int na = 0, ne = 0;
    for (int j = jlo; j < jhi; ++j) {
        const uint32_t k = key(sc[j]) >> shift;
        na += k > cut;
        ne += k == cut;
    }
    int above, equal, need_eq;
    if constexpr (Sample) {
        // The radix search already leaves the number of ties to take in
        // s_rem. Scan contiguous ranges in order, preserving the index tie break.
        __shared__ int2 sums[kSelectBlock / 32];
        int2 prior = flash86::block_prefix<kSelectBlock>(na, ne, sums);
        above = prior.x;
        equal = prior.y;
        need_eq = s_rem;
    } else {
        __shared__ int cnt_s;
        __shared__ int ab[kSelectBlock], eq[kSelectBlock];
        ab[threadIdx.x] = na;
        eq[threadIdx.x] = ne;
        __syncthreads();
        if (threadIdx.x == 0) {
            int sa = 0, se = 0;
            for (int i = 0; i < kSelectBlock; ++i) {
                const int n = ab[i], m = eq[i];
                ab[i] = sa;
                eq[i] = se;
                sa += n;
                se += m;
            }
            cnt_s = sa;
        }
        __syncthreads();
        above = ab[threadIdx.x];
        equal = eq[threadIdx.x];
        need_eq = keep - cnt_s;
    }
    {
        int at = above + min(equal, need_eq);
        int erank = equal;
        for (int j = jlo; j < jhi; ++j) {
            const uint32_t k = key(sc[j]) >> shift;
            bool take = false;
            if (k > cut) take = true;
            else if (k == cut) {
                take = erank < need_eq;
                ++erank;
            }
            if (take && at < keep) {
                for (int kk = 0; kk < kpool; ++kk) out[at * kpool + kk] = (int32_t) (kpool * j + kk);
                ++at;
            }
        }
    }
    __syncthreads();

    for (int s = keep * kpool + (int) threadIdx.x; s < n_keep * kpool; s += kSelectBlock) out[s] = -1;
    if (select_tail) {
        const int n_tail = pos % kpool + 1;
        const int tail_start = kpool * (pos / kpool);
        for (int k = (int) threadIdx.x; k < kpool; k += kSelectBlock)
            out[n_keep * kpool + k] = k < n_tail ? (int32_t) (tail_start + k) : -1;
    }
}

template<bool Sample>
__global__ __launch_bounds__(kSelectBlock) void select_radix_k(const float* __restrict__ score,
                                                               int32_t* __restrict__ sel, int pool_stride,
                                                               int n_sel, int kpool, int n_keep,
                                                               const int32_t* __restrict__ q_pos,
                                                               bool select_tail) {
    int t = blockIdx.x;
    select_row<Sample>(score + (std::size_t)t * pool_stride, sel + (std::size_t)t * n_sel,
                       n_keep, kpool, q_pos[t], select_tail);
}

// One block owns a complete query, so only causal pools need scoring.
// The short rows fit in shared memory. Long rows reuse indexer scratch.
template<int Fmt>
__global__ __launch_bounds__(512) void fused_select_k(const float* iq, const float* weights,
        const void* pooled, float* scores, int* cells, int stride, int n_sel, int kp, int top,
        const int* positions, bool tail) {
    const int t = blockIdx.y;
    int pos = positions[t], n = (pos + !tail) / kp;
    __shared__ float local[4096];
    float* row = n <= 4096 ? local : scores + (std::size_t)t * stride;
    if (n > top) score_tc_row<Fmt,16>(iq, weights, pooled, row, t, n);
    __syncthreads();
    select_row<true>(row, cells + (std::size_t)t * n_sel, top, kp, pos, tail);
}

bool fuse_rows(int format, const float* iq, const float* weights, const void* pooled,
               float* scores, int* cells, int stride, int n_sel, int kp, int top,
               const int* positions, bool tail, int tokens, cudaStream_t s) {
    const bool fuse = selection_mode() == 2;
    if (!fuse || tokens < 256 || format != kIdxF16 || own::compute_major() < 8) return false;
    fused_select_k<kIdxF16><<<dim3(1,tokens),512,0,s>>>(iq, weights, pooled, scores, cells,
                                                      stride, n_sel, kp, top, positions, tail);
    return true;
}

void select_rows(const float* scores, int* cells, int stride, int n_sel, int kp, int top,
                 const int* positions, bool tail, int tokens, cudaStream_t stream) {
    const bool sample = selection_mode() != 0;
    auto fn = sample && (stride >= 512 || tokens <= 8) && own::compute_major() >= 8
            ? select_radix_k<true> : select_radix_k<false>;
    fn<<<tokens, kSelectBlock, 0, stream>>>(scores, cells, stride, n_sel, kp, top, positions, tail);
}

bool fast_indexer_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_HY4_FLASH_FAST_INDEXER");
        return v == nullptr || std::atoi(v) != 0;
    }();
    return on;
}

}  // namespace

bool peer::indexer_enabled(int rows) {
    static const bool enabled = [] {
        const auto* flag = std::getenv("STRATA_HY4_FLASH_EP_INDEXER");
        return flag && std::atoi(flag) && fast_indexer_enabled();
    }();
    return enabled && rows >= 256;
}

int indexer_format_default() {
    static const int fmt = [] {
        const char* v = std::getenv("STRATA_HY4_FLASH_INDEXER_FMT");
        if (v == nullptr || v[0] == '\0') return (int) kIdxF16;
        if (std::strcmp(v, "f32") == 0 || std::strcmp(v, "fp32") == 0) return (int) kIdxF32;
        if (std::strcmp(v, "f16") == 0 || std::strcmp(v, "fp16") == 0) return (int) kIdxF16;
        if (std::strcmp(v, "bf16") == 0) return (int) kIdxBF16;
        if (std::strcmp(v, "q8") == 0 || std::strcmp(v, "q8_0") == 0) return (int) kIdxQ8;
        return (int) kIdxF16;
    }();
    return fmt;
}

IndexerCache::~IndexerCache() {
    for (void* p : pooled) cudaFree(p);
    for (void* p : vg) cudaFree(p);
    for (void* p : verify_vg) cudaFree(p);
    if (counters != nullptr) cudaFree(counters);
}

std::size_t indexer_cache_bytes(int n_layers, int key_dim, int kpool, int max_tokens, int format) {
    const std::size_t max_pool = (std::size_t) ((max_tokens + kpool - 1) / kpool) + 8;
    return (std::size_t) n_layers *
           (max_pool * indexer_pool_row_bytes(key_dim, format) +
            (std::size_t) 2 * key_dim * kpool * sizeof(float));
}

bool indexer_cache_init(IndexerCache& c, const std::vector<int32_t>& block_has_indexer, int key_dim,
                        int kpool, int max_tokens, std::string& err) {
    return indexer_cache_init(c, block_has_indexer, key_dim, kpool, max_tokens, indexer_format_default(), err);
}

bool indexer_cache_init(IndexerCache& c, const std::vector<int32_t>& block_has_indexer, int key_dim,
                        int kpool, int max_tokens, int format, std::string& err) {
    if (key_dim <= 0 || kpool <= 0 || max_tokens <= 0) {
        err = "indexer_cache_init: positive extents";
        return false;
    }
    if (format == kIdxQ8 && (key_dim % 32) != 0) {
        err = "indexer_cache_init: Q8_0 requires key_dim divisible by 32";
        return false;
    }
    c.ids.assign(block_has_indexer.size(), -1);
    int n = 0;
    for (std::size_t i = 0; i < block_has_indexer.size(); ++i)
        if (block_has_indexer[i] != 0) c.ids[i] = n++;
    c.n_layers = n;
    c.key_dim = key_dim;
    c.kpool = kpool;
    c.format = format;
    c.max_pool = (max_tokens + kpool - 1) / kpool + 8;
    c.n_pool = 0;
    c.carry = 0;
    c.pooled.assign((std::size_t) n, nullptr);
    c.vg.assign((std::size_t) n, nullptr);
    const std::size_t row_bytes = indexer_pool_row_bytes(key_dim, format);
    // Allocated and ZEROED before anything captures, like the epoch arena in patch 03: a counter a graph
    // reads has to exist and be sane at capture time, not just at replay time.
    if (cudaMalloc(&c.counters, 2 * sizeof(int32_t)) != cudaSuccess ||
        cudaMemset(c.counters, 0, 2 * sizeof(int32_t)) != cudaSuccess) {
        cudaGetLastError();
        err = "indexer_cache_init: no room for the device pool counters";
        return false;
    }
    for (int i = 0; i < n; ++i) {
        if (cudaMalloc(&c.pooled[(std::size_t) i], (std::size_t) c.max_pool * row_bytes) != cudaSuccess ||
            cudaMalloc(&c.vg[(std::size_t) i],
                       (std::size_t) 2 * key_dim * kpool * sizeof(float)) != cudaSuccess) {
            cudaGetLastError();
            err = "indexer_cache_init: no room for the pooled keys (" +
                  std::to_string(indexer_cache_bytes(n, key_dim, kpool, max_tokens, format) / (1024 * 1024)) +
                  " MiB for " + std::to_string(n) + " sparse blocks)";
            return false;
        }
    }
    return true;
}

void indexer_quantize_pooled(const float* src_f32, void* dst_pooled, int key_dim, int n_pools,
                             int format, void* stream) {
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    const long long total = (long long) key_dim * n_pools;
    if (format == kIdxF32) {
        cudaMemcpyAsync(dst_pooled, src_f32, (std::size_t) total * sizeof(float), cudaMemcpyDeviceToDevice, s);
    } else if (format == kIdxF16) {
        quantize_pooled_f16_k<<<grid_for(total), kBlock, 0, s>>>(src_f32, static_cast<__half*>(dst_pooled), total);
    } else if (format == kIdxBF16) {
        quantize_pooled_bf16_k<<<grid_for(total), kBlock, 0, s>>>(src_f32, static_cast<__nv_bfloat16*>(dst_pooled), total);
    } else if (format == kIdxQ8) {
        const int total_sb = n_pools * (key_dim >> 5);
        const int blocks = std::max(1, std::min(4096, (total_sb + 7) / 8));
        commit_pooled_q8_k<<<blocks, 256, 0, s>>>(src_f32, static_cast<unsigned char*>(dst_pooled), key_dim,
                                                  n_pools, 0, 1, nullptr);
    }
}

void indexer_score_and_select(const float* iqr, const float* wgt, const void* pooled, int format,
                              float* score, int32_t* sel_cells, int pool_stride, int n_live, int n_tok,
                              int kpool, int n_top, int n_sel, const int32_t* q_pos, bool select_tail,
                              bool use_fast, void* stream) {
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    const int sms = std::max(1, idx_sm_count());
    const int target_blocks = std::max(4 * sms, n_tok);
    const int score_blocks = std::max(1, std::min((pool_stride + 63) / 64, (target_blocks + n_tok - 1) / n_tok));
    dim3 g((unsigned) score_blocks, (unsigned) n_tok);
    if (use_fast) {
        if (format == kIdxF16) {
            score_f16(iqr, wgt, pooled, score, pool_stride, n_tok, kpool, nullptr, n_live, g, sms, s);
        } else if (format == kIdxBF16) {
            score_tc_16x128_k<kIdxBF16><<<g, 256, 0, s>>>(iqr, wgt, pooled, score, pool_stride, n_tok, kpool,
                                                          nullptr, n_live);
        } else if (format == kIdxQ8) {
            score_tc_16x128_k<kIdxQ8><<<g, 256, 0, s>>>(iqr, wgt, pooled, score, pool_stride, n_tok, kpool,
                                                        nullptr, n_live);
        } else {
            score_fast_f32_16x128_k<<<g, 256, 0, s>>>(iqr, wgt, static_cast<const float*>(pooled), score,
                                                      pool_stride, n_tok, kpool, nullptr, n_live);
        }
        select_rows(score, sel_cells, pool_stride, n_sel, kpool, n_top, q_pos,
                    select_tail, n_tok, s);
    } else {
        // Legacy F32 baseline path (uses a temporary counters pair if needed, here we use score_k via device cnt).
        int32_t* d_cnt = nullptr;
        cudaMalloc(&d_cnt, 2 * sizeof(int32_t));
        const int32_t pair[2] = {0, n_live};
        cudaMemcpyAsync(d_cnt, pair, sizeof pair, cudaMemcpyHostToDevice, s);
        const int old_blocks = std::max(1, std::min(2 * sms, pool_stride));
        dim3 g_old((unsigned) old_blocks, (unsigned) n_tok);
        score_k<16, 128><<<g_old, 128, 0, s>>>(iqr, wgt, static_cast<const float*>(pooled), score, pool_stride,
                                               n_tok, kpool, d_cnt);
        select_k<<<n_tok, kBlock, 0, s>>>(score, sel_cells, pool_stride, n_sel, kpool, n_top, q_pos,
                                          select_tail, false);
        cudaStreamSynchronize(s);
        cudaFree(d_cnt);
    }
}

void indexer_commit_device(IndexerCache& c,const RoundVerdict* verdict,void* stream) {
    if(c.verify_base<0||c.verify_tokens<1||c.verify_vg.size()!=c.vg.size()||!verdict||!stream)
        throw std::runtime_error("indexer device commit requires a live verification checkpoint");
    const auto s=static_cast<cudaStream_t>(stream);
    for(size_t i=0;i<c.vg.size();++i)commit_carry_k<<<(2*c.key_dim*c.kpool+255)/256,256,0,s>>>(
        static_cast<float*>(c.vg[i]),static_cast<const float*>(c.verify_vg[i]),c.key_dim,c.kpool,c.verify_base,c.valid_pos,verdict);
    commit_counters_k<<<1,1,0,s>>>(static_cast<int*>(c.counters),c.kpool,verdict);
    if(cudaGetLastError()!=cudaSuccess)throw std::runtime_error("indexer device commit launch failed");
}
void indexer_commit_loop(IndexerCache& c,const RoundVerdict* verdict,const DeviceLoopState* state,int rows,void* stream) {
    const auto s=static_cast<cudaStream_t>(stream);
    for(size_t i=0;i<c.vg.size();++i)commit_carry_k<<<(2*c.key_dim*c.kpool+255)/256,256,0,s>>>(
        static_cast<float*>(c.vg[i]),static_cast<const float*>(c.verify_vg[i]),c.key_dim,c.kpool,0,rows,verdict,state);
    commit_counters_k<<<1,1,0,s>>>(static_cast<int*>(c.counters),c.kpool,verdict);
    if(cudaGetLastError()!=cudaSuccess)throw std::runtime_error("loop indexer commit launch");
}

bool indexer_cache_rewind(IndexerCache& c, int pos) {
    if (pos == c.valid_pos) return true;
    if (pos > c.valid_pos) return false;         // forward is not a rewind; a gap cannot be filled later
    const int kp = c.kpool > 0 ? c.kpool : 1;
    const int carry = pos % kp;
    if (carry != 0 && pos / kp != c.valid_pos / kp) {
        if (c.verify_base < 0 || pos < c.verify_base || pos > c.verify_base + c.verify_tokens ||
            c.verify_vg.size() != c.vg.size()) return false;
        const std::size_t row = (std::size_t) 2 * c.key_dim * sizeof(float);
        const int from = (pos / kp - c.verify_base / kp) * kp;
        for (std::size_t i = 0; i < c.vg.size(); ++i)
            if (cudaMemcpy(c.vg[i], static_cast<char*>(c.verify_vg[i]) + from * row,
                           carry * row, cudaMemcpyDeviceToDevice) != cudaSuccess) return false;
    }
    c.n_pool = pos / kp;
    c.carry = carry;
    c.valid_pos = pos;
    // Rewind device counters with the host mirror.
    if (c.counters != nullptr) {
        const int32_t pair[2] = {(int32_t) c.carry, (int32_t) c.n_pool};
        if (cudaMemcpy(c.counters, pair, sizeof pair, cudaMemcpyHostToDevice) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
    }
    return true;
}

IndexerPlan indexer_plan(int top_k, int kpool, bool select_tail, int base_pos, int n_tok) {
    IndexerPlan p;
    if (top_k <= 0 || kpool <= 0 || n_tok <= 0) return p;
    // Reserve one group's worth of selection capacity for the tail.
    const int cap = select_tail ? top_k / kpool - 1 : top_k / kpool;
    const int last = base_pos + n_tok - 1;
    // Exclude the token's own pool from coarse recall. Its rows are added by the forced tail.
    const int nv = select_tail ? last / kpool : (last + 1) / kpool;
    p.n_top = nv < cap ? nv : cap;
    p.select_tail = select_tail;
    p.n_sel = kpool * p.n_top + (select_tail ? kpool : 0);
    // The identity below the cap: every visible pool is kept (cells 0 .. kpool*nv-1) and the forced tail is
    // cells kpool*nv .. pos, so the union is 0 .. pos - the whole causal set. Staying dense there is not an
    // approximation, it is the same function.
    p.engaged = nv > cap;
    return p;
}

std::size_t indexer_scratch_bytes(int heads, int key_dim, int kpool, int n_tok, int max_pool, int n_sel) {
    const std::size_t f = sizeof(float);
    std::size_t b = 0;
    auto add = [&b, f](std::size_t n) { b += (n * f + 15) & ~(std::size_t) 15; };
    add((std::size_t) key_dim * n_tok);                       // ik
    add((std::size_t) key_dim * n_tok);                       // iv
    add((std::size_t) key_dim * n_tok);                       // ig
    add((std::size_t) 2 * key_dim * (n_tok + kpool));         // vgs
    add((std::size_t) key_dim * std::max(n_tok / kpool + 2, std::min(n_tok, 8)));       // pooled_raw
    add((std::size_t) key_dim * std::max(n_tok / kpool + 2, std::min(n_tok, 8)));       // the rope's fixed staging, see commit_pooled_k
    add((std::size_t) heads * key_dim * n_tok);               // iq
    add((std::size_t) heads * key_dim * n_tok);               // iq roped
    add((std::size_t) heads * n_tok);                         // wgt
    add((std::size_t) max_pool * n_tok);                      // score
    b += (((std::size_t) std::max(n_tok / kpool + 2, std::min(n_tok, 8)) * sizeof(int32_t)) + 15) & ~(std::size_t) 15;  // pool pos
    b += 4096;  // the Q8_1 images below, rounded up with room for the block padding
    b += (std::size_t) own::act_size(key_dim, n_tok);
    (void) n_sel;
    return b;
}

void indexer_advance(IndexerCache& c, int n_tok, void* stream) {
    if (c.counters == nullptr || c.kpool <= 0 || n_tok <= 0) return;
    // Queue the counter update on the stream so it participates in graph capture.
    idx_advance_k<<<1, 1, 0, static_cast<cudaStream_t>(stream)>>>((int32_t*) c.counters, n_tok, c.kpool);
}

void indexer_select(IndexerCache& c, int layer, const IndexerWeights& w, const IndexerPlan& plan,
                    const void* cur_q8, const float* cur_f16, const void* q_resid_q8, const float* q_resid_f16,
                    MatCtx* mc, int n_embd, int q_lora, int heads, int n_rot, int n_tok, int base_pos,
                    const int32_t* q_pos, float freq_base, float rms_eps, int32_t* sel_cells, void* scratch,
                    void* stream, ImageRope image, float* window_save, const uint8_t* tree_mask) {
    if (layer < 0 || layer >= c.n_layers) throw std::invalid_argument("indexer_select: layer out of range");
    if (cur_q8 == nullptr || q_resid_q8 == nullptr || scratch == nullptr || stream == nullptr)
        throw std::invalid_argument("indexer_select: a stream and non-null inputs");
    const int kd = c.key_dim, kp = c.kpool;
    cudaStream_t s = static_cast<cudaStream_t>(stream);

    char* p = static_cast<char*>(scratch);
    auto take = [&p](std::size_t bytes) {
        void* at = p;
        p += (bytes + 15) & ~(std::size_t) 15;
        return at;
    };
    float* ik = (float*) take((std::size_t) kd * n_tok * sizeof(float));
    float* iv = (float*) take((std::size_t) kd * n_tok * sizeof(float));
    float* ig = (float*) take((std::size_t) kd * n_tok * sizeof(float));
    float* vgs = (float*) take((std::size_t) 2 * kd * (n_tok + kp) * sizeof(float));
    float* praw = (float*) take((std::size_t) kd * std::max(n_tok / kp + 2, std::min(n_tok, 8)) * sizeof(float));
    float* pstage = (float*) take((std::size_t) kd * std::max(n_tok / kp + 2, std::min(n_tok, 8)) * sizeof(float));
    float* iq = (float*) take((std::size_t) heads * kd * n_tok * sizeof(float));
    float* iqr = (float*) take((std::size_t) heads * kd * n_tok * sizeof(float));
    float* wgt = (float*) take((std::size_t) heads * n_tok * sizeof(float));
    float* score = w.query_team ? nullptr : (float*) take((std::size_t) c.max_pool * n_tok * sizeof(float));
    int32_t* ppos = (int32_t*) take((std::size_t) std::max(n_tok / kp + 2, std::min(n_tok, 8)) * sizeof(int32_t));
    void* ikq8 = take((std::size_t) own::act_size(kd, n_tok) + 2048);

    // Derive pooled values and gates from the normalized key projection.
    const MatIn cur_in = mat_staged(mc, const_cast<float*>(cur_f16), cur_q8, n_embd, n_tok, stream, kSiteQA);
    const bool joined = plan.engaged && compact_projections(n_tok) && w.attn_k_type == w.proj_type &&
                        concat_decode(w.attn_k_type, w.attn_k, kd, ik, w.proj, heads, wgt,
                                      cur_in, n_embd, n_tok, stream);
    if (!joined) mat_apply(cur_in, w.attn_k_type, w.attn_k, ik, n_embd, kd, n_tok, stream, kSiteQA);
    // The hook that switched this site to another engine's matmul and pooling is gone: always the own paths.
    const bool reference = false;
    {
        const bool keep_float = w.value_type == 0 || w.gate_type == 0 || w.value_type == 30 || w.gate_type == 30;
        if (own::fused_glue_enabled() && (kd % 32) == 0) {
            own::rms_norm_quantize_act(ik, w.k_norm, (keep_float || mc != nullptr) ? ik : nullptr, ikq8, n_tok, kd, rms_eps, stream);
        } else {
            own::rms_norm_weighted_wide(ik, w.k_norm, n_tok, kd, rms_eps, stream);
            own::quantize_act(ik, ikq8, kd, n_tok, stream);
        }
        const MatIn ik_in = mat_staged(mc, keep_float ? ik : nullptr, ikq8, kd,
                                       n_tok, stream, kSiteQA);
        mat_apply(ik_in, w.value_type, w.value, iv, kd, kd, n_tok, stream, kSiteQA);
        mat_apply(ik_in, w.gate_type, w.gate, ig, kd, kd, n_tok, stream, kSiteQA);
    }

    // Complete pooled keys even when the current sequence is too short to use sparse selection.
    const int32_t* cnt = (const int32_t*) c.counters;
    const int pool_stride = tree_mask ? 1 : kp;
    const int max_new = tree_mask ? n_tok : n_tok / kp + 1;        // the most groups a chunk of n_tok can complete
    carry_load_k<<<grid_for((long long) 2 * kd * kp), kBlock, 0, s>>>((const float*) c.vg[(std::size_t) layer],
                                                                     vgs, kd, kp, cnt);
    pack_vg<<<grid_for((long long)kd * n_tok), kBlock, 0, s>>>(iv, ig, vgs, kd, n_tok, cnt, reference);
    if (c.verify_capacity && n_tok <= c.verify_capacity && !c.verify_vg.empty()) {
        static const bool persistent_dev_save = [] {
            const char* v = std::getenv("STRATA_HY4_FLASH_PERSISTENT_GRAPH");
            return v != nullptr && std::atoi(v) != 0;
        }();
        if (persistent_dev_save) {
            save_window_k<<<grid_for((long long) 2 * kd * (kp - 1 + n_tok)), kBlock, 0, s>>>(
                vgs, static_cast<float*>(c.verify_vg[(std::size_t) layer]), kd, n_tok, cnt);
        } else {
            cudaMemcpyAsync(c.verify_vg[(std::size_t) layer], vgs,
                (std::size_t) 2 * kd * (n_tok + base_pos % kp) * sizeof(float), cudaMemcpyDeviceToDevice, s);
        }
    }
    if (window_save != nullptr)
        save_window_k<<<grid_for((long long) 2 * kd * (kp - 1 + n_tok)), kBlock, 0, s>>>(
            vgs, window_save, kd, n_tok, cnt);
    if (reference && kp != 4)
        throw std::invalid_argument("HY4 reference pooling requires groups of four");
    if (reference)
        reference_pool_four<<<max_new, kd, 0, s>>>(vgs, w.ape, praw, kd, cnt, n_tok);
    else
        pool_k<<<max_new, kd, 0, s>>>(vgs, w.ape, praw, kd, kp, n_tok, cnt, tree_mask, q_pos);
    own::rms_norm_weighted_wide(praw, w.compressor_norm, max_new, kd, rms_eps, stream);
    pool_pos<<<grid_for(max_new), kBlock, 0, s>>>(ppos, kp, max_new, n_tok, cnt, tree_mask ? q_pos : nullptr);
    // Rotate only the tail of the 128-channel head.
    rope_norm_head_tail(praw, pstage, kd, n_rot, 1, max_new, ppos, freq_base, stream, image);
    if (c.format == kIdxF16) {
        commit_pooled_f16_k<<<grid_for((long long) kd * max_new), kBlock, 0, s>>>(
            pstage, static_cast<__half*>(c.pooled[(std::size_t) layer]), kd, max_new, n_tok, pool_stride, cnt);
    } else if (c.format == kIdxBF16) {
        commit_pooled_bf16_k<<<grid_for((long long) kd * max_new), kBlock, 0, s>>>(
            pstage, static_cast<__nv_bfloat16*>(c.pooled[(std::size_t) layer]), kd, max_new, n_tok, pool_stride, cnt);
    } else if (c.format == kIdxQ8) {
        const int total_sb = max_new * (kd >> 5);
        const int blocks = std::max(1, std::min(4096, (total_sb + 7) / 8));
        commit_pooled_q8_k<<<blocks, 256, 0, s>>>(
            pstage, static_cast<unsigned char*>(c.pooled[(std::size_t) layer]), kd, max_new, n_tok, pool_stride, cnt);
    } else {
        commit_pooled_f32_k<<<grid_for((long long) kd * max_new), kBlock, 0, s>>>(
            pstage, static_cast<float*>(c.pooled[(std::size_t) layer]), kd, max_new, n_tok, pool_stride, cnt);
    }
    if (!tree_mask) carry_store_k<<<grid_for((long long) 2 * kd * kp), kBlock, 0, s>>>(vgs, (float*) c.vg[(std::size_t) layer],
                                                                      kd, kp, n_tok, cnt);
    // The caller advances both counters once for all layers; this one only writes its own rows.

    if (!plan.engaged) return;

    // ---- the query half, and the score.
    const MatIn qr_in = mat_staged(mc, const_cast<float*>(q_resid_f16), q_resid_q8, q_lora, n_tok, stream,
                                   kSiteQB);
    mat_apply(qr_in, w.attn_q_b_type, w.attn_q_b, iq, q_lora, heads * kd, n_tok, stream, kSiteQB);
    // The same layout rule as the pooled key, and it has to be: the score is their dot product, so a query
    // roped into different channels from the key is a different function, not a different rounding.
    rope_norm_head_tail(iq, iqr, kd, n_rot, heads, n_tok, q_pos, freq_base, stream, image);
    if (!joined) mat_apply(cur_in, w.proj_type, w.proj, wgt, n_embd, heads, n_tok, stream, kSiteQA);
    scale_k<<<grid_for((long long) heads * n_tok), kBlock, 0, s>>>(
        wgt, 1.f / std::sqrt((float) (kd * heads)), (long long) heads * n_tok);

    if (heads != 16 || kd != 128)
        throw std::invalid_argument("indexer_select: the score kernel is specialised for 16 heads of 128");
    if (w.query_team) {
        // Only ordinary contiguous prefill has a host-known final position.
        // Each query still selects its causal prefix via its device position.
        const int live = (base_pos + n_tok) / kp;
        if (live < 1 || live > c.max_pool) throw std::invalid_argument("EP indexer pool extent");
        w.query_team->index({iqr, wgt, c.pooled[layer], q_pos, sel_cells, c.format, live,
                             n_tok, kp, plan.n_top, plan.n_sel, plan.select_tail}, stream);
        return;
    }
    // Grid-stride over the live pool count read on device (fixed grid for CUDA Graph replay).
    const int sms = std::max(1, idx_sm_count());
    const bool fast_idx = fast_indexer_enabled() && !reference;
    if (fast_idx && fuse_rows(c.format, iqr, wgt, c.pooled[(std::size_t)layer], score, sel_cells,
                              c.max_pool, plan.n_sel, kp, plan.n_top, q_pos, plan.select_tail, n_tok, s)) {
        // The fused path has already emitted the cells, including the tail.
    } else if (fast_idx) {
        const int target_blocks = std::max(4 * sms, n_tok);
        const int score_blocks =
            std::max(1, std::min((c.max_pool + 63) / 64, (target_blocks + n_tok - 1) / n_tok));
        dim3 g((unsigned) score_blocks, (unsigned) n_tok);
        if (c.format == kIdxF16) {
            score_f16(iqr, wgt, c.pooled[(std::size_t)layer], score, c.max_pool, n_tok,
                      pool_stride, cnt, 0, g, sms, s);
        } else if (c.format == kIdxBF16) {
            score_tc_16x128_k<kIdxBF16><<<g, 256, 0, s>>>(iqr, wgt, c.pooled[(std::size_t) layer], score,
                                                          c.max_pool, n_tok, pool_stride, cnt, 0);
        } else if (c.format == kIdxQ8) {
            score_tc_16x128_k<kIdxQ8><<<g, 256, 0, s>>>(iqr, wgt, c.pooled[(std::size_t) layer], score,
                                                        c.max_pool, n_tok, pool_stride, cnt, 0);
        } else {
            score_fast_f32_16x128_k<<<g, 256, 0, s>>>(
                iqr, wgt, static_cast<const float*>(c.pooled[(std::size_t) layer]), score, c.max_pool,
                n_tok, pool_stride, cnt, 0);
        }
        if (tree_mask) tree_scores<<<1, 32, 0, s>>>(score, c.max_pool, kp, cnt, tree_mask, q_pos, n_tok);
        select_rows(score, sel_cells, c.max_pool, plan.n_sel, kp, plan.n_top,
                    q_pos, plan.select_tail, n_tok, s);
    } else {
        if (c.format != kIdxF32)
            throw std::invalid_argument("indexer_select: legacy scorer requires STRATA_HY4_FLASH_INDEXER_FMT=f32");
        const int score_blocks = std::min(2 * sms, c.max_pool);
        dim3 g((unsigned) (score_blocks > 0 ? score_blocks : 1), (unsigned) n_tok);
        if (reference)
            reference_score_k<16, 128><<<g, 128, 0, s>>>(iqr, wgt, (const float*) c.pooled[layer], score, c.max_pool,
                                                         kp, q_pos, plan.n_top, plan.select_tail);
        else
            score_k<16, 128><<<g, 128, 0, s>>>(iqr, wgt, (const float*) c.pooled[(std::size_t) layer], score,
                                               c.max_pool, n_tok, pool_stride, cnt);
        if (tree_mask) tree_scores<<<1, 32, 0, s>>>(score, c.max_pool, kp, cnt, tree_mask, q_pos, n_tok);
        select_k<<<n_tok, kBlock, 0, s>>>(score, sel_cells, c.max_pool, plan.n_sel, kp, plan.n_top, q_pos,
                                          plan.select_tail, reference);
    }
}

bool indexer_restore_window(IndexerCache& c, const std::vector<void*>& windows, int win_start, int end_pos,
                            int new_len, std::string& err) {
    const int kp = c.kpool > 0 ? c.kpool : 1;
    if (c.counters == nullptr || (int) windows.size() != c.n_layers) {
        err = "indexer_restore_window: windows do not match the cache's layers";
        return false;
    }
    if (win_start % kp != 0 || new_len > end_pos || new_len < win_start || c.valid_pos != end_pos) {
        err = "indexer_restore_window: new_len " + std::to_string(new_len) + " outside window [" +
              std::to_string(win_start) + "," + std::to_string(end_pos) + "] or cache at " +
              std::to_string(c.valid_pos);
        return false;
    }
    const int g = new_len / kp, carry = new_len % kp;
    const int first = kp * g;                                 // position of the in-flight group's row 0
    if (first < win_start) {                                  // cannot happen with new_len >= win_start
        err = "indexer_restore_window: the in-flight group starts before the window";
        return false;
    }
    const std::size_t row = (std::size_t) 2 * c.key_dim;
    if (carry > 0) {
        for (int l = 0; l < c.n_layers; ++l) {
            if (windows[(std::size_t) l] == nullptr || c.vg[(std::size_t) l] == nullptr) {
                err = "indexer_restore_window: a layer has no window";
                return false;
            }
            const float* src = (const float*) windows[(std::size_t) l] + (std::size_t) (first - win_start) * row;
            if (cudaMemcpy(c.vg[(std::size_t) l], src, (std::size_t) carry * row * sizeof(float),
                           cudaMemcpyDeviceToDevice) != cudaSuccess) {
                cudaGetLastError();
                err = "indexer_restore_window: a layer's rows could not be restored";
                return false;
            }
        }
    }
    const int32_t pair[2] = {(int32_t) carry, (int32_t) g};
    if (cudaMemcpy(c.counters, pair, sizeof pair, cudaMemcpyHostToDevice) != cudaSuccess ||
        strata::hy4_flash::own::device_sync() != cudaSuccess) {
        cudaGetLastError();
        err = "indexer_restore_window: the device counters could not be moved";
        return false;
    }
    c.n_pool = g;
    c.carry = carry;
    c.valid_pos = new_len;
    return true;
}

bool indexer_force_reset(IndexerCache& c, std::string& err) {
    if (c.counters == nullptr) {
        err = "indexer_force_reset: no device counters";
        return false;
    }
    const int32_t pair[2] = {0, 0};
    if (strata::hy4_flash::own::device_sync() != cudaSuccess ||
        cudaMemcpy(c.counters, pair, sizeof pair, cudaMemcpyHostToDevice) != cudaSuccess ||
        strata::hy4_flash::own::device_sync() != cudaSuccess) {
        cudaGetLastError();
        err = "indexer_force_reset: the device counters could not be written";
        return false;
    }
    c.n_pool = 0;
    c.carry = 0;
    c.valid_pos = 0;
    return true;
}

}  // namespace strata::hy4_flash
