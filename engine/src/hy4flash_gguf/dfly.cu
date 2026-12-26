#include "profile.hpp"
#include "strata/hy4flash_gguf/dfly.hpp"

#include "strata/artifact/gguf_reader.hpp"
#include "strata/hy4flash_gguf/attention.hpp"
#include "strata/hy4flash_gguf/indexer.hpp"
#include "strata/kernels/tree_rows.cuh"
#include "strata/hy4flash_gguf/forward.hpp"
#include "strata/hy4flash_gguf/geometry.hpp"
#include "strata/hy4flash_gguf/head_screen.hpp"
#include "strata/hy4flash_gguf/kv_cache.hpp"
#include "strata/hy4flash_gguf/mat.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/hy4flash_gguf/own.hpp"
#include "strata/hy4flash_gguf/own_decode.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include <cuda_runtime.h>
#ifdef STRATA_HY41_SM86_MOE
#include "own/dfly_q8.cuh"
#include "own/dfly_norm.cuh"
#include "own/dfly_head.cuh"
#include <chrono>
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <stdexcept>

namespace strata::hy4_flash {

namespace {
#include "dfly_tree.cuh"

constexpr int kF32 = 0, kQ8_0 = 8;
constexpr int kThreads = 256;
#ifdef STRATA_HY41_SM86_MOE
// Load-time group-32 quantization for DFly2.1 hidden projections only.
// Fold in the original signed Q8 scale. Try both orientations of [-8,7] and
// refine by least squares on the integer codes before rounding to half.
__global__ void pack_q4_k(const signed char* src, unsigned char* codes, half* scales, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x, g = i >> 5, l = i & 31;
    if (g >= count) return;
    const signed char* p = src + 34 * g;
    const int x = p[2 + l];
    int peak = abs(x);
    for (int s = 16; s; s >>= 1)
        peak = max(peak, __shfl_xor_sync(0xffffffff, peak, s));
    float best = -1, step = 0;
    int code = 0;
    #pragma unroll
    for (int sign = -1; sign <= 1; sign += 2) {
        float d = sign * (max(1, peak) / 8.f);
        #pragma unroll
        for (int iter = 0; iter < 3; ++iter) {
            const int q = max(-8, min(7, __float2int_rn(x / d)));
            int dot = q * x, norm = q * q;
            for (int s = 16; s; s >>= 1) {
                dot += __shfl_xor_sync(0xffffffff, dot, s);
                norm += __shfl_xor_sync(0xffffffff, norm, s);
            }
            if (!norm) break;
            d = float(dot) / norm;
            const float score = d * dot; // residual = sum(x*x) - score
            if (score > best) { best = score; step = d; code = q; }
        }
    }
    const int hi = __shfl_xor_sync(0xffffffff, code + 8, 16);
    if (l < 16) codes[16 * g + l] = (code + 8) | (hi << 4);
    if (!l) scales[g] = __float2half_rn(step * __half2float(*reinterpret_cast<const half*>(p)));
}

struct Q4Upload {
    signed char* tmp = nullptr;
    ~Q4Upload() { if (tmp) cudaFree(tmp); }
    void upload(char* dst, const void* src, std::size_t bytes) {
        constexpr int tile = 1 << 17;
        auto check = [](cudaError_t e) {
            if (e != cudaSuccess) throw std::runtime_error(std::string("DFly Q4 upload: ") + cudaGetErrorString(e));
        };
        if (!tmp) check(cudaMalloc(&tmp, tile * 34));
        const int groups = int(bytes / 34);
        auto* scales = reinterpret_cast<half*>(dst + 16 * groups);
        for (int i = 0; i < groups; i += tile) {
            const int n = std::min(tile, groups - i);
            check(cudaMemcpy(tmp, static_cast<const char*>(src) + 34 * i, n * 34, cudaMemcpyHostToDevice));
            pack_q4_k<<<(n + 3) / 4, 128>>>(tmp, reinterpret_cast<unsigned char*>(dst) + 16 * i, scales + i, n);
            check(cudaGetLastError());
        }
        check(cudaStreamSynchronize(nullptr));
    }
};

// Convert four unsigned nibbles to four signed bytes without cross-byte
// carries. Each lane loads one aligned group and shares it across the window.
__device__ __forceinline__ int signed_q4(unsigned x) {
    return int(((x & 0x0f0f0f0fu) + 0x78787878u) ^ 0x80808080u);
}

template<int C>
__global__ void project_q4_k(const char* w0, const char* w1, const char* x, float* y0, float* y1,
                             int groups, int rows) {
    // For wide proposals reuse the same activation vectors for two
    // neighboring outputs. All schema-2 output widths are even.
    constexpr int tile = C >= 3 ? 2 : 1;
    const int row = (blockIdx.x * 4 + threadIdx.x / 32) * tile, lane = threadIdx.x & 31;
    if (row >= rows) return;
    const char* w = blockIdx.y ? w1 : w0;
    const auto* q = reinterpret_cast<const uint4*>(w) + row * groups;
    const auto* d = reinterpret_cast<const half*>(w + rows * groups * 16) + row * groups;
    float acc[tile][C] = {};
    for (int j = lane; j < groups; j += 32) {
        #pragma unroll
        for (int m = 0; m < tile; ++m) {
            const uint4 b = q[j + m * groups];
            const float dw = __half2float(d[j + m * groups]);
            const int4 lo = make_int4(signed_q4(b.x), signed_q4(b.y), signed_q4(b.z), signed_q4(b.w));
            const int4 hi = make_int4(signed_q4(b.x >> 4), signed_q4(b.y >> 4), signed_q4(b.z >> 4), signed_q4(b.w >> 4));
            #pragma unroll
            for (int c = 0; c < C; ++c) {
                const char* a = x + c * 40 * groups;
                const float da = reinterpret_cast<const float*>(a + groups * 32)[j];
                const int4 u = reinterpret_cast<const int4*>(a)[2 * j];
                const int4 v = reinterpret_cast<const int4*>(a)[2 * j + 1];
                int l = __dp4a(u.x, lo.x, 0), h = __dp4a(v.x, hi.x, 0);
                l = __dp4a(u.y, lo.y, l); h = __dp4a(v.y, hi.y, h);
                l = __dp4a(u.z, lo.z, l); h = __dp4a(v.z, hi.z, h);
                l = __dp4a(u.w, lo.w, l); h = __dp4a(v.w, hi.w, h);
                acc[m][c] = __fmaf_rn(float(l + h), __fmul_rn(dw, da), acc[m][c]);
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < tile; ++m) {
        #pragma unroll
        for (int j = 16; j; j >>= 1)
            #pragma unroll
            for (int c = 0; c < C; ++c)
                acc[m][c] += __shfl_xor_sync(0xffffffff, acc[m][c], j);
        if (!lane) {
            float* y = blockIdx.y ? y1 : y0;
            #pragma unroll
            for (int c = 0; c < C; ++c) y[c * rows + row + m] = acc[m][c];
        }
    }
}

void project_q4(int cols, int in, const void* w, const void* x, float* y, int rows, cudaStream_t stream,
                const void* w1 = nullptr, float* y1 = nullptr) {
    static_assert(own::act_size(128) == 4 * 40);
    if (in % 128 || rows % 2) throw std::invalid_argument("invalid DFly Q4 projection shape");
    const int per = cols >= 3 ? 8 : 4;
    const dim3 grid((rows + per - 1) / per, w1 ? 2 : 1);
#define DFLY_Q4_WIDTH(C) case C: project_q4_k<C><<<grid, 128, 0, stream>>>( \
        static_cast<const char*>(w), static_cast<const char*>(w1), static_cast<const char*>(x), \
        y, y1, in / 32, rows); break
    switch (cols) {
        DFLY_Q4_WIDTH(1); DFLY_Q4_WIDTH(2); DFLY_Q4_WIDTH(3); DFLY_Q4_WIDTH(4);
        DFLY_Q4_WIDTH(5); DFLY_Q4_WIDTH(6); DFLY_Q4_WIDTH(7);
        default: throw std::invalid_argument("invalid DFly Q4 width");
    }
#undef DFLY_Q4_WIDTH
}
#endif

constexpr int kRows = DflyDrafter::kMaxK + 1;   // the widest block this build drafts

unsigned blocks_for(long long n) {
    long long b = (n + kThreads - 1) / kThreads;
    return (unsigned) std::max(1LL, std::min(b, 65535LL));
}

/// x += d * g, the fusion's RAW gate: a learned vector, no sigmoid. Multiply then add, as two roundings, which
/// is what the reference's ggml_mul + ggml_add are.
__global__ void gate_add_k(float* x, const float* d, const float* g, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        x[i] = __fadd_rn(x[i], __fmul_rn(d[i], g[i]));
}

// One grid initializes every schema-2 slot. Avoid a chain of small copy
// nodes and retain the two-rounding gate arithmetic of gate_add_k.
__global__ void init_slots_k(float* x, const float* anchor, const float* mask, const float* delta,
                             const float* g0, const float* g1, const float* g2, int n) {
    const int j = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float h = j ? mask[i] : anchor[i];
    const float* gate = j == 0 ? g0 : j == 1 ? g1 : g2;
    x[j * n + i] = j < 3 ? __fadd_rn(h, __fmul_rn(delta[i], gate[i])) : h;
}

__global__ void iota_k(int32_t* p, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) p[i] = i;
}

/// Row j of the drafter's key list: the target's selection for the source row (`n_ctx` cells, -1 padded, all
/// <= a-1), then the block rows a .. a+j, then -1. The kernel enforces causality on its own as well.
__global__ void sel_rows_k(const int32_t* ctx, int n_ctx, const int32_t* pos, int w, int32_t* rows) {
    const int j = blockIdx.x, width = n_ctx + w;
    for (int t = threadIdx.x; t < width; t += blockDim.x) {
        const int b = t - n_ctx;
        rows[(long long) j * width + t] = t < n_ctx ? ctx[t] : (b <= j ? pos[b] : -1);
    }
}

/// Read the chosen ID on device and gather its embedding for the next slot.
__global__ void row_by_id_k(const uint8_t* src, std::size_t row_bytes, const int32_t* id, int n_rows, uint8_t* dst) {
    const int r = *id;
    const uint8_t* row = src + (std::size_t) (r >= 0 && r < n_rows ? r : 0) * row_bytes;
    for (std::size_t i = blockIdx.x * (std::size_t) blockDim.x + threadIdx.x; i < row_bytes;
         i += (std::size_t) gridDim.x * blockDim.x)
        dst[i] = row[i];
}

/// c = sigmoid(w . h + b), one block.
__global__ void confidence_k(const float* h, const float* w, const float* b, float* out, int n) {
    __shared__ float part[kThreads];
    float s = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) s += h[i] * w[i];
    part[threadIdx.x] = s;
    __syncthreads();
    for (int k = blockDim.x / 2; k > 0; k >>= 1) {
        if ((int) threadIdx.x < k) part[threadIdx.x] += part[threadIdx.x + k];
        __syncthreads();
    }
    if (threadIdx.x == 0) out[0] = 1.f / (1.f + expf(-(part[0] + b[0])));
}

const char* kLayerNames[] = {
    "attn_norm", "attn_q_a", "attn_q_a_norm", "attn_q_b", "attn_kv_a_mqa", "attn_kv_a_norm", "attn_k_b",
    "attn_v_b", "attn_sinks", "attn_gate", "attn_output", "post_attention_norm", "ffn_norm", "ffn_gate",
    "ffn_up", "ffn_down",
};
enum LayerT {
    L_ATTN_NORM, L_Q_A, L_Q_A_NORM, L_Q_B, L_KV_A, L_KV_NORM, L_K_B, L_V_B, L_SINKS, L_GATE, L_WO, L_POST_NORM,
    L_FFN_NORM, L_FFN_GATE, L_FFN_UP, L_FFN_DOWN, L_COUNT
};
enum GlobalT {
    G_OUT_NORM, G_F_ENORM, G_F_HNORM, G_F_EH, G_F_GATE, G_C_HNORM, G_C_ENORM, G_C_GATE, G_C_UP, G_C_DOWN, G_CONF_W,
    G_CONF_B, G_GATE1, G_GATE2, G_LC_OUT, G_LC_SCALE, G_COUNT
};
const char* kGlobalNames[] = {
    "output_norm.weight", "dfly_fusion_enorm.weight", "dfly_fusion_hnorm.weight", "dfly_fusion_eh.weight",
    "dfly_fusion_gate.weight", "dfly_correction_hnorm.weight", "dfly_correction_enorm.weight",
    "dfly_correction_gate.weight", "dfly_correction_up.weight", "dfly_correction_down.weight",
    "dfly_confidence.weight", "dfly_confidence.bias",
};

constexpr int kRank = 128;
const char* kGlobalNames21[] = {
    "output_norm.weight", "dfly_fusion_enorm.weight", "dfly_fusion_hnorm.weight", "dfly_fusion_eh.weight",
    "dfly_fusion_gate.weight", "dfly_logit_correction_hnorm.weight", "dfly_logit_correction_enorm.weight",
    "dfly_logit_correction_gate.weight", "dfly_logit_correction_up.weight", "dfly_logit_correction_down.weight",
    "dfly_confidence.weight", "dfly_confidence.bias", "dfly_fusion_gate1.weight", "dfly_fusion_gate2.weight",
    "dfly_logit_correction_out.weight", "dfly_logit_correction_slot_scale.weight",
};
static_assert(sizeof(kGlobalNames21) / sizeof(*kGlobalNames21) == G_COUNT);
static_assert(sizeof(kGlobalNames) / sizeof(*kGlobalNames) == G_GATE1);

__global__ void scale_rank_k(float* rank, const float* scale, int slot) {
    rank[threadIdx.x] *= scale[slot];
}

struct Expect {
    std::string name;
    int type;
    std::vector<uint64_t> shape;
};

std::string shape_str(const std::vector<uint64_t>& s) {
    std::string r = "[";
    for (std::size_t i = 0; i < s.size(); ++i) r += (i ? "," : "") + std::to_string(s[i]);
    return r + "]";
}

}  // namespace

const char* dfly_result_name(DflyResult r) {
    switch (r) {
    case DflyResult::ok: return "ok";
    case DflyResult::safe_fallback: return "safe_fallback";
    case DflyResult::abort_request: return "abort_request";
    case DflyResult::restart_worker: return "restart_worker";
    }
    return "?";
}

bool dfly_context_from_capture(const DflyCapture& cap, int row, const std::array<int, 5>& layers,
                               DflyContext& out, std::string& err) {
    out = DflyContext{};
    if (!cap.valid) { err = "dfly context: the capture is not valid"; return false; }
    if (row < 0 || row >= cap.n_rows) {
        err = "dfly context: row " + std::to_string(row) + " outside the capture's " + std::to_string(cap.n_rows);
        return false;
    }
    out.source_pos = cap.pos_begin + row;
    out.hidden = (const float*) cap.hidden + (std::size_t) row * cap.n_embd;
    out.engaged = cap.engaged;
    out.n_sel = cap.engaged ? cap.n_sel : 0;
    if (cap.engaged) {
        for (int i = 0; i < 5; ++i) {
            int at = -1;
            for (std::size_t s = 0; s < cap.sel_blocks.size(); ++s)
                if (cap.sel_blocks[s] == layers[(std::size_t) i]) at = (int) s;
            if (at < 0 || at >= (int) cap.sel.size() || cap.sel[(std::size_t) at] == nullptr) {
                err = "dfly context: the capture holds no selection for target block " +
                      std::to_string(layers[(std::size_t) i]);
                out = DflyContext{};
                return false;
            }
            out.sel[(std::size_t) i] = (const int32_t*) cap.sel[(std::size_t) at] + (std::size_t) row * cap.n_sel;
        }
    }
    out.owner = &cap;
    out.generation = cap.generation;
    return true;
}

struct DflyDrafter::Impl {
    // ---- the drafter's hyper-parameters, from its file
    int n_embd = 0, n_ff = 0, n_head = 0, q_lora = 0, kv_lora = 0, n_rot = 0, qk = 0, nope = 0, v_head = 0;
    int n_corr = 0, top_k = 0, mask_id = -1;
    float eps = 0.f, rope_base = 0.f;
    std::array<int, 5> file_layers{};
    // ---- what the target geometry says, kept for bind
    int vocab = 0, t_kpool = 0;
    // ---- the weights, one device arena
    void* arena = nullptr;
    std::size_t arena_bytes = 0;
    struct Wt { const void* p = nullptr; int type = 0; };
    Wt layer[5][L_COUNT];
    Wt glob[G_COUNT];
    bool is_loaded = false, v21 = false;
#ifdef STRATA_HY41_SM86_MOE
    bool packed = false, q4 = false;
    sm86::head::Head head;
    std::array<int, DflyDrafter::kMaxK> exact_ids{};
#endif

    // ---- the binding
    const DenseResidency* res = nullptr;
    KvCache* cache = nullptr;
    DflyTargetWeights tw;
    std::array<int, 5> layers{};
    std::array<void*, 5> kv_ptr{}, pe_ptr{};
    int max_tokens = 0, max_sel = 0, max_drafts = 0;
    bool tree_on = false;
    TreeScratch* tree_scratch = nullptr;
    std::array<DflyAlternative, DflyDrafter::kMaxK> host_alt{};
    cudaStream_t stream = nullptr;
    void* scratch = nullptr;
    std::size_t scratch_bytes = 0;
    bool is_bound = false;
    Pending pending;
    std::array<int32_t, kRows> host_pos{};
    std::vector<int32_t> host_pq;                 // MlaPerQuery's two arrays for this round, staged
    std::array<int32_t, DflyDrafter::kMaxK> host_ids{};
    std::array<uint32_t, DflyDrafter::kMaxK * kernels::kNonfiniteBlocks> host_flags{};
    struct ProposalGraph {
        cudaGraphExec_t exec = nullptr;
        int selections = -1;
    };
    // Separate linear and tree packets. A dense draft within the recent
    // ring must not capture mapped host reads for a 256K reservation.
    ProposalGraph graphs[kRows][3][2]{};
    DraftHost* host = nullptr;
    cudaEvent_t committed = nullptr;
    int prepared_anchor = -1;
    float* source_hidden = nullptr;
    int32_t* source_sel = nullptr;
    bool pq_ok = false;                           // the attention takes every query in one call a stage
    std::size_t emb_row_bytes = 0;                // one row of the target's token_embd

    // scratch views
    int32_t *d_pos = nullptr, *d_kv_pos = nullptr, *d_sel = nullptr;
    int32_t *d_pq = nullptr, *d_ids = nullptr;    // [W key counts | W * n_head head map]; the k picks
    uint32_t* d_flags = nullptr;                  // logits_nonfinite_rows, a row a slot
    void* arg_sc = nullptr;                       // argmax_rows' partials, zero between launches
    uint8_t* emb_row = nullptr;
    float *emask = nullptr, *e0 = nullptr, *eprev = nullptr;
    float *x = nullptr, *u = nullptr, *attn_out = nullptr, *t = nullptr, *ffn_out = nullptr, *hs = nullptr;
    void *u_q8 = nullptr, *t_q8 = nullptr, *f_q8 = nullptr, *ff_q8 = nullptr, *c_q8 = nullptr, *cff_q8 = nullptr,
         *h_q8 = nullptr;
    float *f_in = nullptr, *f_delta = nullptr;
    void *proj_sc = nullptr, *abs_sc = nullptr, *att_sc = nullptr, *out_sc = nullptr;
    float *absorbed = nullptr, *kqv = nullptr, *gate = nullptr, *up = nullptr;
    float* lc_logits = nullptr;
    float *c_in = nullptr, *cg = nullptr, *cu = nullptr, *c_delta = nullptr, *h_corr = nullptr, *logits = nullptr,
          *conf = nullptr;
    own::HeadScreenIndex head_screen;

    ~Impl() { release_binding(); if (arena) cudaFree(arena); }

    void invalidate_graphs() {
        for (auto& widths : graphs) for (auto& pair : widths) for (auto& g : pair) {
            if (g.exec) cudaGraphExecDestroy(g.exec);
            g = {};
        }
    }

    void release_binding() {
        head_screen.release();
        if (stream) { cudaStreamSynchronize(stream); cudaStreamDestroy(stream); stream = nullptr; }
        invalidate_graphs();
        if (host) { cudaFreeHost(host); host = nullptr; }
        if (committed) { cudaEventDestroy(committed); committed = nullptr; }
        prepared_anchor = -1;
        if (scratch) { cudaFree(scratch); scratch = nullptr; }
#ifdef STRATA_HY41_SM86_MOE
        head = {};
#endif
        scratch_bytes = 0;
        res = nullptr; cache = nullptr; tw = DflyTargetWeights{};
        is_bound = false;
        pending = Pending{};
    }

    DflyResult run(int32_t anchor, int a, const DflyContext& ctx, int k, int32_t* draft, float* confidence,
                   std::string& err);
};

DflyDrafter::DflyDrafter() : p_(std::make_unique<Impl>()) {}
DflyDrafter::~DflyDrafter() = default;
void DflyDrafter::invalidate_graphs() { p_->invalidate_graphs(); }

bool DflyDrafter::loaded() const { return p_->is_loaded; }
bool DflyDrafter::bound() const { return p_->is_bound; }
const std::array<int, 5>& DflyDrafter::target_layers() const { return p_->is_bound ? p_->layers : p_->file_layers; }
int DflyDrafter::max_drafts() const { return p_->max_drafts; }
int DflyDrafter::mask_id() const { return p_->mask_id; }
int DflyDrafter::vocab() const { return p_->vocab; }
std::size_t DflyDrafter::weight_bytes() const { return p_->arena_bytes; }
std::size_t DflyDrafter::scratch_bytes() const { return p_->scratch_bytes; }
const DflyDrafter::Pending& DflyDrafter::pending() const { return p_->pending; }
void DflyDrafter::drop_pending() { p_->pending = Pending{}; }
bool DflyDrafter::consume_pending(int a, int verify_w, uint64_t generation, std::string& err) {
    const Pending& p = p_->pending;
    if (!p.active) { err = "no proposal is pending"; return false; }
    if (p.a != a || p.generation != generation) {
        err = "the pending proposal is at " + std::to_string(p.a) + " (generation " + std::to_string(p.generation) +
              "), not at " + std::to_string(a) + " (generation " + std::to_string(generation) + ")";
        return false;
    }
    if (verify_w < 1 || verify_w > p.w) {
        err = "a verify of " + std::to_string(verify_w) + " rows is not a prefix of the " + std::to_string(p.w) +
              " the proposal wrote";
        return false;
    }
    p_->pending = Pending{};
    return true;
}

bool DflyDrafter::load(const std::string& path, const Geometry& g, std::string& err) {
    Impl& m = *p_;
    if (m.is_loaded) { err = "dfly load: already loaded"; return false; }
    const std::string P = "dfly load: " + path + ": ";
    try {
        const strata::GgufFile f(path);
        const auto key = [&](const std::string& k) { return f.get(k); };
        const std::string A = "hy_v4_next_dfly.";
        std::vector<std::string> bad;
        const auto u = [&](const std::string& k, MetaType want = MetaType::U32) -> uint64_t {
            const strata::MetaValue* v = key(k);
            if (v == nullptr) { bad.push_back("missing key " + k); return 0; }
            if (v->type != want) { bad.push_back("key " + k + " has the wrong type"); return 0; }
            return v->u;
        };
        const auto fl = [&](const std::string& k) -> float {
            const strata::MetaValue* v = key(k);
            if (v == nullptr || v->type != MetaType::F32) { bad.push_back("missing or non-f32 key " + k); return 0.f; }
            return (float) v->f;
        };
        const auto str = [&](const std::string& k) -> std::string {
            const strata::MetaValue* v = key(k);
            if (v == nullptr || v->type != MetaType::STRING) { bad.push_back("missing or non-string key " + k); return ""; }
            return v->s;
        };
        const auto arr = [&](const std::string& k) -> std::vector<uint64_t> {
            const strata::MetaValue* v = key(k);
            std::vector<uint64_t> r;
            if (v == nullptr || v->type != MetaType::ARRAY || v->elem != MetaType::U32 || v->count != v->items.size()) {
                bad.push_back("missing or non-u32-array key " + k);
                return r;
            }
            for (const auto& it : v->items) r.push_back(it.u);
            return r;
        };
        {
            const strata::MetaValue* arch = key("general.architecture");
            if (arch == nullptr || arch->s != "hy_v4_next_dfly") {
                err = P + "general.architecture is not hy_v4_next_dfly";
                return false;
            }
        }
        const uint64_t schema = u(A + "schema_version"), block_size = u(A + "block_size"),
                       n_layer = u(A + "block_count"), n_embd = u(A + "embedding_length"),
                       n_ff = u(A + "feed_forward_length"), n_head = u(A + "attention.head_count"),
                       n_head_kv = u(A + "attention.head_count_kv"), q_lora = u(A + "attention.q_lora_rank"),
                       kv_lora = u(A + "attention.kv_lora_rank"), key_len = u(A + "attention.key_length"),
                       val_len = u(A + "attention.value_length"), k_mla = u(A + "attention.key_length_mla"),
                       v_mla = u(A + "attention.value_length_mla"), n_rot = u(A + "rope.dimension_count"),
                       top_k = u(A + "target_index_top_k"), n_corr = u(A + (schema == 2 ? "logit_correction_length" : "hidden_correction_length")),
                       mask = u("tokenizer.ggml.mask_token_id");
        const bool causal = u(A + "attention.causal", MetaType::BOOL) != 0;
        const bool has_conf = u(A + "has_confidence_head", MetaType::BOOL) != 0;
        const float rope_base = fl(A + "rope.freq_base"), eps = fl(A + "attention.layer_norm_rms_epsilon");
        const std::string fusion = str(A + "mtp_fusion"), rope_layout = str(A + "rope_layout");
        const std::vector<uint64_t> kv_layers = arr(A + "target_kv_layers"),
                                    ix_layers = arr(A + "target_index_layers");
        const strata::MetaValue* toks = key("tokenizer.ggml.tokens");
        if (!bad.empty()) { err = P + bad.front(); return false; }

        // ---- schema semantics, then this build's limits, then agreement with the target
        const auto need = [&](bool ok, const std::string& what) { if (!ok) bad.push_back(what); };
        need(schema == 1 || schema == 2, "unsupported schema_version " + std::to_string(schema));
        m.v21 = schema == 2;
        if (m.v21) {
            need(str(A + "dfly_version") == "2.1" && block_size == 8 && u(A + "max_draft_tokens") == 7,
                 "expected DFly2.1 with seven proposals");
            need(u(A + "sample_from_anchor", MetaType::BOOL) && u(A + "has_logit_correction", MetaType::BOOL) &&
                 !u(A + "has_hidden_correction", MetaType::BOOL) && u(A + "confidence_head_with_lc", MetaType::BOOL) &&
                 u(A + "logit_correction_rank") == kRank && u(A + "logit_correction_num_slots") == 7 &&
                 n_corr == 3072 && n_ff == 9216 && q_lora == 1024 && k_mla == 256 && v_mla == 256,
                 "unsupported DFly2.1 projection or correction geometry");
        }
        need(block_size >= 2, "block_size " + std::to_string(block_size) + " must be >= 2");
        if (block_size >= 2) m.max_drafts = (int) std::min<uint64_t>(block_size - 1, kMaxK);
        need(causal, "attention.causal is false; only the causal schema is supported");
        need(has_conf, "has_confidence_head is false");
        need(fusion == (m.v21 ? "fuse012" : "slot0"), "unsupported mtp_fusion " + fusion);
        need(rope_layout == "norm_adjacent", "rope_layout '" + rope_layout + "', expected 'norm_adjacent'");
        need(n_layer == 5, "block_count " + std::to_string(n_layer) + ", expected 5");
        need(n_head_kv == 1, "head_count_kv must be 1");
        need(key_len == kv_lora + n_rot, "key_length must be kv_lora_rank + rope.dimension_count");
        need(val_len == kv_lora, "value_length must be kv_lora_rank");
        need(k_mla > n_rot, "key_length_mla must exceed rope.dimension_count");
        need(std::isfinite(eps) && eps > 0.f, "layer_norm_rms_epsilon must be finite and > 0");
        need(std::isfinite(rope_base) && rope_base > 0.f, "rope.freq_base must be finite and > 0");
        need(kv_layers.size() == 5 && kv_layers == ix_layers, "target_kv_layers must be 5 entries equal to target_index_layers");
        const std::vector<uint64_t> prod = {25, 29, 33, 37, 41};
        need(kv_layers == prod, "target_kv_layers differ from [25,29,33,37,41], the only pairing this build supports");
        // the target
        const int n_trunk = (int) g.layers.size() - g.n_mtp_blocks;
        need((int) n_embd == g.hidden_dim, "embedding_length differs from the target's");
        need((int) kv_lora == g.kv_lora_rank, "kv_lora_rank differs from the target's");
        need((int) n_rot == g.rope_dim, "rope.dimension_count differs from the target's");
        need((int) top_k == g.idx_top_k, "target_index_top_k differs from the target's indexer top_k");
        need(g.idx_kpool == 4 && g.idx_select_tail, "the target's indexer must have kpool 4 and the forced tail");
        need(rope_base == g.rope_theta_sparse, "rope.freq_base differs from the target's sparse layers");
        need(mask < (uint64_t) g.vocab_size, "mask_token_id outside the target vocab");
        need(toks != nullptr && toks->type == MetaType::ARRAY && toks->count == (uint64_t) g.vocab_size,
             "tokenizer.ggml.tokens count differs from the target vocab");
        for (uint64_t l : kv_layers) {
            if ((int) l >= n_trunk) { need(false, "target layer " + std::to_string(l) + " is not a trunk block"); continue; }
            const LayerSpec& ls = g.layers[(std::size_t) l];
            need(ls.attention == Attention::Sparse && ls.has_indexer,
                 "target layer " + std::to_string(l) + " is not a full-attention layer with an indexer");
            need(ls.n_heads == (int) n_head, "target layer " + std::to_string(l) + " has another head count");
        }
        // unknown keys of this architecture
        for (const auto& kv : f.metadata()) {
            if (kv.first.rfind(A, 0) != 0) continue;
            static const char* known[] = {
                "schema_version", "block_size", "attention.causal", "block_count", "context_length",
                "embedding_length", "feed_forward_length", "attention.head_count", "attention.head_count_kv",
                "attention.q_lora_rank", "attention.kv_lora_rank", "attention.key_length", "attention.value_length",
                "attention.key_length_mla", "attention.value_length_mla", "rope.dimension_count", "rope.freq_base",
                "attention.layer_norm_rms_epsilon", "target_kv_layers", "target_index_layers", "target_index_top_k",
                "has_confidence_head", "mtp_fusion", "rope_layout",
                "source_mrope_sections"};
            bool ok = !m.v21 && kv.first == A + "hidden_correction_length";
            if (m.v21) {
                for (const char* k : {"dfly_version", "max_draft_tokens", "has_hidden_correction",
                                      "has_logit_correction", "logit_correction_length", "logit_correction_rank",
                                      "logit_correction_num_slots", "confidence_head_with_lc", "sample_from_anchor"})
                    ok = ok || kv.first == A + k;
            }
            for (const char* k : known) ok = ok || kv.first == A + k;
            need(ok, "unknown key " + kv.first);
        }
        if (!bad.empty()) { err = P + bad.front() + (bad.size() > 1 ? " (+" + std::to_string(bad.size() - 1) + " more)" : ""); return false; }

        m.n_embd = (int) n_embd; m.n_ff = (int) n_ff; m.n_head = (int) n_head; m.q_lora = (int) q_lora;
        m.kv_lora = (int) kv_lora; m.n_rot = (int) n_rot; m.qk = (int) k_mla; m.nope = (int) (k_mla - n_rot);
        m.v_head = (int) v_mla; m.n_corr = (int) n_corr; m.top_k = (int) top_k; m.mask_id = (int) mask;
        m.eps = eps; m.rope_base = rope_base; m.vocab = g.vocab_size; m.t_kpool = g.idx_kpool;
        for (int i = 0; i < 5; ++i) m.file_layers[(std::size_t) i] = (int) kv_layers[(std::size_t) i];

        // ---- the 92 (v1) or 96 (v2) tensors: names, types, shapes, and nothing else
        const uint64_t E = n_embd, H = n_head;
        std::vector<Expect> want;
        for (int i = 0; i < 5; ++i) {
            const std::string b = "blk." + std::to_string(i) + ".";
            const std::vector<Expect> l = {
                {b + "attn_norm.weight", kF32, {E}},
                {b + "attn_q_a.weight", kQ8_0, {E, q_lora}},
                {b + "attn_q_a_norm.weight", kF32, {q_lora}},
                {b + "attn_q_b.weight", kQ8_0, {q_lora, H * k_mla}},
                {b + "attn_kv_a_mqa.weight", kQ8_0, {E, kv_lora + n_rot}},
                {b + "attn_kv_a_norm.weight", kF32, {kv_lora}},
                {b + "attn_k_b.weight", kQ8_0, {k_mla - n_rot, kv_lora, H}},
                {b + "attn_v_b.weight", kQ8_0, {kv_lora, v_mla, H}},
                {b + "attn_sinks.weight", kF32, {H}},
                {b + "attn_gate.weight", kQ8_0, {E, H * v_mla}},
                {b + "attn_output.weight", kQ8_0, {H * v_mla, E}},
                {b + "post_attention_norm.weight", kF32, {E}},
                {b + "ffn_norm.weight", kF32, {E}},
                {b + "ffn_gate.weight", kQ8_0, {E, n_ff}},
                {b + "ffn_up.weight", kQ8_0, {E, n_ff}},
                {b + "ffn_down.weight", kQ8_0, {n_ff, E}},
            };
            want.insert(want.end(), l.begin(), l.end());
        }
        const auto names = m.v21 ? kGlobalNames21 : kGlobalNames;
        std::vector<Expect> gl = {
            {names[G_OUT_NORM], kF32, {E}},
            {names[G_F_ENORM], kF32, {E}},
            {names[G_F_HNORM], kF32, {E}},
            {names[G_F_EH], kQ8_0, {2 * E, E}},
            {names[G_F_GATE], kF32, {E}},
            {names[G_C_HNORM], kF32, {E}},
            {names[G_C_ENORM], kF32, {E}},
            {names[G_C_GATE], kQ8_0, {2 * E, n_corr}},
            {names[G_C_UP], kQ8_0, {2 * E, n_corr}},
            {names[G_C_DOWN], kQ8_0, {n_corr, m.v21 ? kRank : E}},
            {names[G_CONF_W], kF32, {E + (m.v21 ? kRank : 0)}},
            {names[G_CONF_B], kF32, {1}},
        };
        if (m.v21) {
            gl.push_back({names[G_GATE1], kF32, {E}});
            gl.push_back({names[G_GATE2], kF32, {E}});
            gl.push_back({names[G_LC_OUT], kQ8_0, {kRank, (uint64_t) g.vocab_size}});
            gl.push_back({names[G_LC_SCALE], kF32, {7}});
        }
        want.insert(want.end(), gl.begin(), gl.end());
        if (f.tensors().size() != want.size()) {
            err = P + std::to_string(f.tensors().size()) + " tensors, expected " + std::to_string(want.size());
            return false;
        }
        std::map<std::string, std::size_t> offset;
#ifdef STRATA_HY41_SM86_MOE
        const char* enable = std::getenv("STRATA_HY41_DFLY_Q8");
        const char* low = std::getenv("STRATA_HY41_DFLY_Q4");
        const bool supported = m.v21 && n_embd == 3072 && n_head == 32;
        m.q4 = supported && low && std::atoi(low) != 0 && kv_lora == 512 && n_rot == 64;
        m.packed = m.q4 || (supported && enable && std::atoi(enable) != 0);
        std::size_t saved = 0;
        const auto compress = [&](const Expect& x) {
            return m.q4 && x.type == kQ8_0 && x.shape.size() == 2 && x.name != names[G_LC_OUT];
        };
#endif
        std::size_t total = 0;
        for (const Expect& x : want) {
            const strata::TensorInfo* t = f.find(x.name);
            if (t == nullptr) { err = P + "missing tensor " + x.name; return false; }
            std::vector<uint64_t> shape = t->shape;
            if (x.name == kGlobalNames[G_CONF_W] && shape.size() == 2 && shape[1] == 1) shape.pop_back();
            if ((int) t->type != x.type) {
                err = P + x.name + " has type " + t->type_name() + ", expected " + (x.type == kF32 ? "F32" : "Q8_0");
                return false;
            }
            if (shape != x.shape) {
                err = P + x.name + " has shape " + shape_str(t->shape) + ", expected " + shape_str(x.shape);
                return false;
            }
            const uint64_t bytes = tensor_payload_bytes(*t);
            const uint64_t payload = f.file_size() - f.data_start();
            if (bytes == 0 || t->offset > payload || bytes > payload - t->offset) {
                err = P + x.name + " lies outside the file";
                return false;
            }
            offset[x.name] = total;
            std::size_t stored = bytes;
#ifdef STRATA_HY41_SM86_MOE
            if (compress(x)) {
                stored = (bytes / 34) * 18;
                saved += bytes - stored;
            }
#endif
            total += (stored + 255) & ~(std::size_t) 255;
        }
        if (cudaMalloc(&m.arena, total) != cudaSuccess) {
            cudaGetLastError();
            m.arena = nullptr;
            err = P + "cannot allocate " + std::to_string(total >> 20) + " MiB for the weights";
            return false;
        }
        m.arena_bytes = total;
#ifdef STRATA_HY41_SM86_MOE
        Q4Upload upload;
        std::vector<char> packed;
#endif
        for (const Expect& x : want) {
            const strata::TensorInfo* t = f.find(x.name);
            char* dst = (char*) m.arena + offset[x.name];
            const void* src = f.tensor_data(*t);
#ifdef STRATA_HY41_SM86_MOE
            // Head-local K/V are 3-D, consumed by the regular grouped kernel.
            if (compress(x)) {
                upload.upload(dst, src, tensor_payload_bytes(*t));
                continue;
            }
            if (m.packed && t->type == kQ8_0 && t->shape.size() == 2) {
                sm86::draft::pack(packed, src, tensor_payload_bytes(*t));
                src = packed.data();
            }
#endif
            if (cudaMemcpy(dst, src, (std::size_t) tensor_payload_bytes(*t), cudaMemcpyHostToDevice) !=
                cudaSuccess) {
                cudaGetLastError();
                err = P + "upload of " + x.name + " failed";
                return false;
            }
        }
#ifdef STRATA_HY41_SM86_MOE
        if (m.q4) std::fprintf(stderr, "DFLY_Q4 group=32 arena_bytes=%zu saved_bytes=%zu\n", total, saved);
#endif
        for (int i = 0; i < 5; ++i)
            for (int l = 0; l < L_COUNT; ++l) {
                const std::string n = "blk." + std::to_string(i) + "." + kLayerNames[l] + ".weight";
                m.layer[i][l] = {(char*) m.arena + offset[n], (int) f.find(n)->type};
            }
        for (int gi = 0; gi < (int) gl.size(); ++gi)
            m.glob[gi] = {(char*) m.arena + offset[names[gi]], (int) f.find(names[gi])->type};
    } catch (const std::exception& e) {
        err = P + e.what();
        return false;
    }
    m.is_loaded = true;
    return true;
}

bool DflyDrafter::bind(const DenseResidency& res, KvCache& cache, std::string& err) {
    return bind(res, cache, err, BindOptions{});
}

bool DflyDrafter::bind(const DenseResidency& res, KvCache& cache, std::string& err, const BindOptions& o) {
    Impl& m = *p_;
    if (!m.is_loaded) { err = "dfly bind: load first"; return false; }
    m.release_binding();
    DflyTargetWeights tw;
    if (!dfly_target_weights(res, tw, err)) return false;
    const std::vector<int64_t> eo = {m.n_embd, m.vocab};
    if (tw.token_embd_shape != eo || tw.output_shape != eo) {
        err = "dfly bind: the target's token_embd/output are not [n_embd, vocab]";
        return false;
    }
    if (tw.output_type != 30 && !own::mmvq_supported(tw.output_type)) {
        err = "dfly bind: the target's output type " + std::to_string(tw.output_type) + " has no matvec";
        return false;
    }
    if (kv_format(cache) == kKvF32 || cache.kv_lora != m.kv_lora || cache.n_rot != m.n_rot) {
        err = "dfly bind: the KV cache must be F16 or Q8_0 with the drafter's latent and rope widths";
        return false;
    }
    std::array<int, 5> layers = m.file_layers;
    if (o.reverse_layers) std::reverse(layers.begin(), layers.end());
    for (int i = 0; i < 5; ++i) {
        const int b = layers[(std::size_t) i];
        if (b < 0 || b >= cache.n_blocks || cache.kv_cmpr[(std::size_t) b] == nullptr ||
            cache.k_pe[(std::size_t) b] == nullptr) {
            err = "dfly bind: the KV cache has no block " + std::to_string(b);
            return false;
        }
        m.kv_ptr[(std::size_t) i] = cache.kv_cmpr[(std::size_t) b];
        m.pe_ptr[(std::size_t) i] = cache.k_pe[(std::size_t) b];
    }
    m.layers = layers;
    m.max_tokens = cache.max_tokens;
    m.pq_ok = true;
    for (int i = 0; i < 5; ++i)
        m.pq_ok = m.pq_ok && mla_per_query_supported(m.kv_lora, m.n_rot, m.n_head, cache.fp16,
                                                     m.layer[i][L_K_B].type, m.layer[i][L_V_B].type);
    {
        int elems = 0, bytes = 0;
        if (!strata::block_geometry((uint32_t) tw.token_embd_type, elems, bytes) || elems <= 0 ||
            m.n_embd % elems != 0) {
            err = "dfly bind: no row size for the target's token_embd type " + std::to_string(tw.token_embd_type);
            return false;
        }
        m.emb_row_bytes = (std::size_t) (m.n_embd / elems) * bytes;
    }
    // The context is at most the target's per-query cell count (top_k plus the tail), and the block adds w.
    m.max_sel = m.top_k + m.t_kpool + kRows;

    // ---- scratch, one allocation
    const int n = m.n_embd, W = kRows;
    const int attn_stride = std::max(m.max_tokens, cache.dsa_gather_max_rows);
    std::vector<std::pair<void**, std::size_t>> plan;
    const auto f4 = [](long long c) { return (std::size_t) c * 4; };
    plan = {
        {(void**) &m.tree_scratch, sizeof(TreeScratch)},
        {(void**) &m.d_pos, f4(W)},
        {(void**) &m.source_hidden, f4(n)},
        {(void**) &m.source_sel, f4(5LL * m.max_sel)},
        {(void**) &m.d_pq, f4(W + (long long) W * m.n_head)}, {(void**) &m.d_ids, f4(DflyDrafter::kMaxK)},
        {(void**) &m.d_flags, f4((long long) DflyDrafter::kMaxK * kernels::kNonfiniteBlocks)},
        {&m.arg_sc, (std::size_t) kernels::argmax_rows_scratch_bytes(1)},
        {(void**) &m.emb_row, m.emb_row_bytes},
        {(void**) &m.d_kv_pos, f4(m.max_tokens)},
        {(void**) &m.d_sel, f4((long long) W * m.max_sel)},
        {(void**) &m.emask, f4(n)}, {(void**) &m.e0, f4(n)}, {(void**) &m.eprev, f4(n)},
        {(void**) &m.x, f4((long long) W * n)}, {(void**) &m.u, f4((long long) W * n)},
        {(void**) &m.attn_out, f4((long long) W * n)}, {(void**) &m.t, f4((long long) W * n)},
        {(void**) &m.ffn_out, f4((long long) W * n)}, {(void**) &m.hs, f4((long long) W * n)},
        {&m.u_q8, own::act_size(n, W)}, {&m.t_q8, own::act_size(n, W)},
        {(void**) &m.f_in, f4(2 * n)}, {&m.f_q8, own::act_size(2 * n, 1)},
        {(void**) &m.f_delta, f4(n)},
        {&m.proj_sc, mla_project_scratch_bytes(n, m.q_lora, m.kv_lora, m.qk, m.n_rot, m.n_head, W)},
        {&m.abs_sc, mla_absorb_scratch_bytes(m.nope, W, m.n_head)},
        {(void**) &m.absorbed, f4((long long) W * m.kv_lora * m.n_head)},
        {&m.att_sc, std::max(mla_attention_scratch_bytes(m.kv_lora, m.v_head, m.n_head, 1, attn_stride, m.max_sel),
                             mla_attention_scratch_bytes(m.kv_lora, m.v_head, m.n_head, W, attn_stride, m.max_sel,
                                                         /*per_query=*/true))},
        {(void**) &m.kqv, f4((long long) W * m.v_head * m.n_head)},
        {&m.out_sc, mla_output_scratch_bytes(n, m.v_head * m.n_head, W)},
        {(void**) &m.gate, f4((long long) W * m.n_ff)}, {(void**) &m.up, f4((long long) W * m.n_ff)},
        {&m.ff_q8, own::act_size(m.n_ff, W)},
        {(void**) &m.c_in, f4(2 * n)}, {&m.c_q8, own::act_size(2 * n, 1)},
        {(void**) &m.cg, f4(m.n_corr)}, {(void**) &m.cu, f4(m.n_corr)},
        {&m.cff_q8, own::act_size(m.n_corr, 1)},
        {(void**) &m.c_delta, f4(n)}, {(void**) &m.h_corr, f4(n + kRank)}, {&m.h_q8, own::act_size(n, W)},
        {(void**) &m.logits, f4((long long) m.vocab * (m.v21 ? W : 1))},
        {(void**) &m.lc_logits, f4(m.v21 ? m.vocab : 0)}, {(void**) &m.conf, f4(DflyDrafter::kMaxK)},
    };
#ifdef STRATA_HY41_SM86_MOE
    const char* fast = std::getenv("STRATA_HY41_DFLY_FAST_HEAD");
    const char* audit = std::getenv("STRATA_HY41_DFLY_FAST_HEAD_AUDIT");
    if (m.v21 && n == sm86::head::D && m.vocab == sm86::head::V && fast && std::atoi(fast))
        m.head.reserve(plan, tw.output_type, W, audit && std::atoi(audit));
    auto build_start = std::chrono::steady_clock::time_point{};
#endif
    std::size_t total = 0;
    for (auto& e : plan) total += (e.second + 255) & ~(std::size_t) 255;
    if (cudaMalloc(&m.scratch, total) != cudaSuccess) {
        cudaGetLastError();
        m.scratch = nullptr;
        err = "dfly bind: cannot allocate " + std::to_string(total >> 20) + " MiB of scratch";
        return false;
    }
    m.scratch_bytes = total;
    std::size_t at = 0;
    for (auto& e : plan) {
        *e.first = (char*) m.scratch + at;
        at += (e.second + 255) & ~(std::size_t) 255;
    }
    if (cudaStreamCreateWithFlags(&m.stream, cudaStreamNonBlocking) != cudaSuccess) {
        cudaGetLastError();
        m.stream = nullptr;
        m.release_binding();
        err = "dfly bind: cannot create a stream";
        return false;
    }
    try {
        if (m.v21 && (cudaMallocHost(&m.host, sizeof(DraftHost)) != cudaSuccess ||
                      cudaEventCreateWithFlags(&m.committed, cudaEventDisableTiming) != cudaSuccess))
            throw std::runtime_error("cannot allocate the DFly mailbox");
        iota_k<<<blocks_for(m.max_tokens), kThreads, 0, m.stream>>>(m.d_kv_pos, m.max_tokens);
        if (cudaMemsetAsync(m.arg_sc, 0, (std::size_t) kernels::argmax_rows_scratch_bytes(1), m.stream) != cudaSuccess)
            throw std::runtime_error("the argmax scratch did not clear");
        own::dequant_f32(tw.token_embd_type, tw.token_embd, m.mask_id, 1, n, m.emask, m.stream);
#ifdef STRATA_HY41_SM86_MOE
        if (m.head.q) {
            build_start = std::chrono::steady_clock::now();
            m.head.build(tw.output_type, tw.output, m.logits, m.stream);
        }
#endif
    } catch (const std::exception& e) {
        cudaStreamSynchronize(m.stream);
        m.release_binding();
        err = std::string("dfly bind: ") + e.what();
        return false;
    }
    if (cudaStreamSynchronize(m.stream) != cudaSuccess || cudaGetLastError() != cudaSuccess) {
        m.release_binding();
        err = "dfly bind: the setup kernels failed";
        return false;
    }
#ifdef STRATA_HY41_SM86_MOE
    if (m.head.q) {
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now()-build_start).count();
        std::fprintf(stderr, "HY41_DFLY_FAST_HEAD type=%d candidates=%d build_ms=%.3f audit=%d\n",
                     tw.output_type, sm86::head::N, ms, int(m.head.shadow != nullptr));
    }
#endif
    m.res = &res;
    m.cache = &cache;
    m.tw = tw;
    m.host_pq.assign((std::size_t) W + (std::size_t) W * m.n_head, 0);
    m.is_bound = true;
    return true;
}

bool DflyDrafter::enable_tree(bool enabled) {
    p_->tree_on = enabled && p_->v21;
    return !enabled || p_->tree_on;
}

const DflyAlternative* DflyDrafter::alternatives() const { return p_->host_alt.data(); }
DflyTree* DflyDrafter::device_tree() const { return &p_->tree_scratch->tree; }

bool DflyDrafter::commit_tree(const float* logits, int excluded, const std::vector<int32_t>* stop,
                              KvCache& cache, IndexerCache& idx, DflyCapture& cap, TreeCommit& verdict,
                              std::string& err) {
    const int n = cap.n_rows, base = cap.pos_begin;
    const int n_stop = stop ? (int)stop->size() : 0;
    if (!p_->tree_on || !p_->is_bound || !cap.valid || !cap.has_window || !logits ||
        cache.len != base + n || idx.valid_pos != cache.len || n < 1 || n > 8 || n_stop > 32 ||
        idx.kpool <= 0 || !idx.counters || cap.win_rows != base % idx.kpool + n ||
        idx.n_layers > 64 || int(cap.vg.size()) != idx.n_layers || cache.n_blocks > 64 || cap.sel.size() > 64) {
        err = "dfly tree: inconsistent verify state";
        return false;
    }
    TreeScratch* s = p_->tree_scratch;
    cudaStream_t stream = p_->stream;
    TreeKvPlan kv{};
    kv.lat_words = kv_cache_lat_row_bytes(cache.kv_lora, kv_format(cache)) / 4;
    kv.pe_words = kv_cache_pe_row_bytes(cache.n_rot, kv_format(cache)) / 4;
    kv.prefix = cache.dsa_prefix_slots;
    for (int i = 0; i < cache.n_blocks; ++i) {
        auto& b = kv.b[i];
        b.lat = (uint32_t*)cache.kv_cmpr[i];
        b.pe = (uint32_t*)cache.k_pe[i];
        b.mask = cache.ring_mask_of(i);
        if (cache.is_dsa_tiered(i)) {
            b.mask = cache.dsa_recent_slots - 1;
            b.host_lat = (uint32_t*)cache.dev_host_kv_cmpr[i];
            b.host_pe = (uint32_t*)cache.dev_host_k_pe[i];
            b.prefix_lat = (uint32_t*)cache.dsa_prefix_cmpr[i];
            b.prefix_pe = (uint32_t*)cache.dsa_prefix_pe[i];
        }
    }
    TreeIndexPlan ip{};
    ip.counters = (int32_t*)idx.counters;
    ip.kp = idx.kpool;
    ip.words = indexer_pool_row_bytes(idx.key_dim, idx.format) / 4;
    ip.vg_width = 2 * idx.key_dim;
    ip.layers = idx.n_layers;
    ip.hidden = (float*)cap.hidden;
    ip.hidden_width = cap.n_embd;
    ip.n_sel = cap.n_sel;
    for (int i = 0; i < idx.n_layers; ++i)
        ip.layer[i] = {(uint32_t*)idx.pooled[i], (float*)cap.vg[i], (float*)idx.vg[i],
                       idx.verify_capacity >= n ? (float*)idx.verify_vg[i] : nullptr};
    const int selected = cap.engaged ? int(cap.sel.size()) : 0;
    for (int i = 0; i < selected; ++i) ip.sel[i] = (int32_t*)cap.sel[i];

    if (n_stop) std::copy_n(stop->data(), n_stop, p_->host->stop);
    if (n_stop && cudaMemcpyAsync(s->stop, p_->host->stop, n_stop * sizeof(int32_t),
                                  cudaMemcpyHostToDevice, stream) != cudaSuccess) {
        err = "dfly tree: stop upload failed";
        return false;
    }
    device_pick_rows(logits, p_->vocab, n, s->parts, s->pred, stream, excluded);
    tree_walk_k<<<1, 1, 0, stream>>>(s, n_stop);
    tree_kv_k<<<cache.n_blocks, 256, 0, stream>>>(s, kv);
    tree_index_k<<<idx.n_layers + 1 + selected, 256, 0, stream>>>(s, ip);
    // The host needs the verdict to emit tokens and handle cancellation.
    // Keep all mutable KV/index writes before the fence. Only immutable E
    // and private draft scratch are touched by the overlapped work after it.
    const auto copy = cudaMemcpyAsync(&p_->host->verdict, &s->verdict, sizeof(verdict), cudaMemcpyDeviceToHost, stream);
    const auto fence = cudaEventRecord(p_->committed, stream);
    row_by_id_k<<<blocks_for(p_->emb_row_bytes), kThreads, 0, stream>>>(
        (const uint8_t*)p_->tw.token_embd, p_->emb_row_bytes, &s->verdict.bonus, p_->vocab, p_->emb_row);
    own::dequant_f32(p_->tw.token_embd_type, p_->emb_row, 0, 1, p_->n_embd, p_->e0, stream);
    p_->prepared_anchor = -1;
    if (copy != cudaSuccess || fence != cudaSuccess || cudaEventSynchronize(p_->committed) != cudaSuccess ||
        cudaGetLastError() != cudaSuccess) {
        cudaStreamSynchronize(stream);
        err = "dfly tree: device commit failed";
        return false;
    }
    verdict = p_->host->verdict;
    if (verdict.stop < 0 || verdict.accepted < 0 || verdict.accepted >= n || !(verdict.path & 1)) {
        err = "dfly tree: device commit failed or nonfinite target row";
        return false;
    }
    p_->prepared_anchor = verdict.bonus;
    cap.n_rows = verdict.accepted + 1;
    cap.win_rows = base % idx.kpool + cap.n_rows;
    cache.len = idx.valid_pos = base + cap.n_rows;
    idx.carry = cache.len % idx.kpool;
    idx.n_pool = cache.len / idx.kpool;
    if (idx.verify_base == base) idx.verify_tokens = cap.n_rows;
    return true;
}

void DflyDrafter::unbind() { p_->release_binding(); }

DflyResult DflyDrafter::propose(int32_t anchor, int a, const DflyContext& ctx, int k, int32_t* draft,
                                float* confidence, std::string& err) {
    Impl& m = *p_;
    err.clear();
    const auto refuse = [&](const std::string& why) { err = "dfly propose: " + why; return DflyResult::abort_request; };
    if (!m.is_bound) return refuse("not bound");
    if (k < 0 || k > m.max_drafts) return refuse("k " + std::to_string(k) + " outside 0.." + std::to_string(m.max_drafts));
    if (k == 0) return DflyResult::ok;
    if (draft == nullptr || confidence == nullptr) return refuse("null output buffers");
    if (m.pending.active) return refuse("a previous proposal is still pending");
    if (anchor < 0 || anchor >= m.vocab) return refuse("anchor " + std::to_string(anchor) + " outside the vocab");
    const int w = k + 1;
    if (a != m.cache->len) return refuse("a = " + std::to_string(a) + " but cache.len = " + std::to_string(m.cache->len));
    if (a < 1 || a + w > m.max_tokens) return refuse("the block [a, a+w) does not fit the KV reservation");
    if (ctx.owner == nullptr || !ctx.owner->valid || ctx.owner->generation != ctx.generation)
        return refuse("the context's capture is no longer valid");
    if (ctx.source_pos != a - 1)
        return refuse("context from position " + std::to_string(ctx.source_pos) + ", expected " + std::to_string(a - 1));
    if (ctx.hidden == nullptr) return refuse("the context has no hidden row");
    if (ctx.engaged) {
        if (ctx.n_sel <= 0 || ctx.n_sel + w > m.max_sel) return refuse("the context's selection width is out of range");
        for (const int32_t* s : ctx.sel) if (s == nullptr) return refuse("the context lacks a layer's selection");
    }
    // The borrowed pointers are the ones bound; a residency or cache rebuilt since is refused, not followed.
    {
        DflyTargetWeights now;
        std::string e2;
        if (!dfly_target_weights(*m.res, now, e2) || now.token_embd != m.tw.token_embd || now.output != m.tw.output)
            return refuse("the target's E/O moved since bind");
        for (int i = 0; i < 5; ++i) {
            const int b = m.layers[(std::size_t) i];
            if (m.cache->kv_cmpr[(std::size_t) b] != m.kv_ptr[(std::size_t) i] ||
                m.cache->k_pe[(std::size_t) b] != m.pe_ptr[(std::size_t) i] || m.cache->max_tokens != m.max_tokens)
                return refuse("the KV cache moved since bind");
        }
    }
    try {
        const DflyResult r = m.run(anchor, a, ctx, k, draft, confidence, err);
        if (r == DflyResult::ok) m.pending = Pending{true, a, w, ctx.generation};
        return r;
    } catch (const std::exception& e) {
        err = std::string("dfly propose: ") + e.what();
        if (cudaStreamSynchronize(m.stream) != cudaSuccess) {
            cudaGetLastError();
            return DflyResult::restart_worker;
        }
        return DflyResult::abort_request;
    }
}

DflyResult DflyDrafter::Impl::run(int32_t anchor, int a, const DflyContext& ctx, int k, int32_t* draft,
                                  float* confidence, std::string& err) {
    // Schema 2 predicts the first proposal from the anchor row itself.
    // The target still verifies k+1 inputs including the anchor.
    const int n = n_embd, w = v21 ? k : k + 1;
    cudaStream_t s = stream;
    std::string e;
    const auto check = [&](cudaError_t c, const char* what) {
        if (c != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(c));
    };
#ifdef STRATA_HY41_SM86_MOE
    const bool fused = packed && own::fused_glue_enabled();
#else
    constexpr bool fused = false;
#endif
    const auto pair = [&](const float* a, const float* wa, const float* b, const float* wb,
                          float* tmp, void* q) {
#ifdef STRATA_HY41_SM86_MOE
        if (fused) return sm86::draft::pair(a,wa,b,wb,q,eps,s);
#endif
        own::rms_norm_block(a,wa,tmp,1,n,eps,s);
        own::rms_norm_block(b,wb,tmp+n,1,n,eps,s);
        own::quantize_act(tmp,q,2*n,1,s);
    };
    // rms + Q8_1, out of place
    const auto norm_q8 = [&](const float* in, const float* wt, float* out, void* q8, int rows, int cols) {
        own::rms_norm_block(in, wt, out, rows, cols, eps, s);
        own::quantize_act(out, q8, cols, rows, s);
    };
    const auto F = [&](int gi) { return (const float*) glob[gi].p; };

    // A non-sticky error left by an earlier, unrelated call must not be read as this round's failure below.
    (void) cudaGetLastError();
    const char* option = std::getenv("STRATA_HY4_FLASH_DFLY_PROPOSAL_GRAPH");
    const bool graph = v21 && option && std::atoi(option) != 0;
    if (graph && !pq_ok) throw std::runtime_error("DFly proposal graph needs per-query attention");
    const int selections = ctx.engaged ? ctx.n_sel : 0;
    const bool recent = !ctx.engaged && a + w <= cache->dsa_recent_slots;
    MlaPerQuery pq{};
    if (pq_ok) {
        pq.n_kv = d_pq;
        pq.head_of = d_pq + w;
    }
    if (graph) {
        host->source.base = a;
        host->source.hidden = ctx.hidden;
        std::copy_n(ctx.sel.data(), 5, host->source.sel);
    } else {
        for (int j = 0; j < w; ++j) host_pos[j] = a + j;
        check(cudaMemcpyAsync(d_pos, host_pos.data(), w * 4, cudaMemcpyHostToDevice, s), "positions");
        if (pq_ok) {
            for (int j = 0; j < w; ++j) host_pq[j] = a + j + 1;
            for (int x = 0; x < n_head * w; ++x) host_pq[w + x] = x / w;
            check(cudaMemcpyAsync(d_pq, host_pq.data(), (w + n_head * w) * 4, cudaMemcpyHostToDevice, s),
                  "per-query counts");
        }
    }
    if (prepared_anchor != anchor)
        own::dequant_f32(tw.token_embd_type, tw.token_embd, anchor, 1, n, e0, s);
    prepared_anchor = -1;
    auto enqueue = [&] {
        if (graph) {
            check(cudaMemcpyAsync(&tree_scratch->source, &host->source, sizeof(DraftSource),
                                  cudaMemcpyHostToDevice, s), "proposal source");
            const int extent = std::max({n, w * n_head, 5 * selections});
            prepare_draft_k<<<blocks_for(extent), kThreads, 0, s>>>(
                &tree_scratch->source, d_pos, d_pq, n_head, w, source_hidden, n, source_sel, selections, max_sel);
        }
        // ---- x = E([anchor, MASK ...]); fuse the same projection through each trained gate
        pair(e0, F(G_F_ENORM), graph ? source_hidden : ctx.hidden, F(G_F_HNORM), f_in, f_q8);
#ifdef STRATA_HY41_SM86_MOE
        if (q4) project_q4(1, 2 * n, glob[G_F_EH].p, f_q8, f_delta, n, s);
        else if (packed) sm86::draft::apply<6144>(glob[G_F_EH].p, f_q8, f_delta, n, s);
        else
#endif
        own::mmvq(glob[G_F_EH].type, glob[G_F_EH].p, f_q8, f_delta, 2 * n, n, 1, s);
        if (v21) {
            init_slots_k<<<dim3(blocks_for(n), w), kThreads, 0, s>>>(
                x, e0, emask, f_delta, F(G_F_GATE), F(G_GATE1), F(G_GATE2), n);
        } else {
            check(cudaMemcpyAsync(x, e0, (std::size_t) n * 4, cudaMemcpyDeviceToDevice, s), "embedding");
            for (int j = 1; j < w; ++j)
                check(cudaMemcpyAsync(x + (std::size_t) j * n, emask, (std::size_t) n * 4,
                                      cudaMemcpyDeviceToDevice, s), "mask embedding");
            gate_add_k<<<blocks_for(n), kThreads, 0, s>>>(x, f_delta, F(G_F_GATE), n);
        }

        // ---- five layers
        const float kq_scale = 1.0f / std::sqrt((float) qk);
        for (int i = 0; i < 5; ++i) {
            const Wt* L = layer[i];
            const int blk = layers[(std::size_t) i];
#ifdef STRATA_HY41_SM86_MOE
            if (fused) {
                // Fold the previous FFN residual into this layer's norm.
                sm86::draft::residual(x, i ? ffn_out : nullptr, (const float*) L[L_ATTN_NORM].p,
                                      u, u_q8, w, eps, s);
            } else
#endif
                norm_q8(x, (const float*) L[L_ATTN_NORM].p, u, u_q8, w, n);
            MatIn u_in = mat_q8_only(u_q8, n);
#ifdef STRATA_HY41_SM86_MOE
            u_in.packed_draft = packed;
#endif
            MlaProjected pj{};
#ifdef STRATA_HY41_SM86_MOE
            if (q4) {
                // The validated schema has 16-byte aligned slices. Reuse
                // the regular MLA workspace, RoPE and latent normalization.
                pj.q_resid = static_cast<float*>(proj_sc);
                pj.q = pj.q_resid + w * q_lora;
                pj.q_pe = pj.q + w * qk * n_head;
                float* kv = pj.q_pe + w * n_rot * n_head;
                pj.kv_cmpr = kv + w * (kv_lora + n_rot);
                pj.k_pe = pj.kv_cmpr + w * kv_lora;
                void* qr = pj.k_pe + w * n_rot;
                project_q4(w, n, L[L_Q_A].p, u_q8, pj.q_resid, q_lora, s);
                own::rms_norm_quantize_act(pj.q_resid, (const float*) L[L_Q_A_NORM].p, pj.q_resid,
                                           qr, w, q_lora, eps, s);
                project_q4(w, q_lora, L[L_Q_B].p, qr, pj.q, qk * n_head, s);
                rope_norm(pj.q, pj.q_pe, n_rot, n_rot, n_head, w, d_pos, rope_base, s, qk, nope);
                project_q4(w, n, L[L_KV_A].p, u_q8, kv, kv_lora + n_rot, s);
                gather_slice(kv, pj.kv_cmpr, kv_lora + n_rot, 0, kv_lora, 1, w, s);
                own::rms_norm_weighted_wide(pj.kv_cmpr, (const float*) L[L_KV_NORM].p, w, kv_lora, eps, s);
                rope_norm(kv, pj.k_pe, n_rot, n_rot, 1, w, d_pos, rope_base, s, kv_lora + n_rot, kv_lora);
            } else
#endif
            mla_project(u, L[L_Q_A].p, L[L_Q_A].type, (const float*) L[L_Q_A_NORM].p, L[L_Q_B].p, L[L_Q_B].type,
                        L[L_KV_A].p, L[L_KV_A].type, (const float*) L[L_KV_NORM].p, n, q_lora, kv_lora, qk, n_rot,
                        n_head, w, d_pos, eps, rope_base, proj_sc, pj, u_in, s);
            // The block's latents go to the target's rows [a, a+w) of this layer: past cache.len, so dead tail
            // that the same-window verify overwrites before anything reads it.
            if (!kv_cache_append_dev(*cache, blk, d_pos, pj.kv_cmpr, pj.k_pe, w, e, s)) throw std::runtime_error(e);
            if (ctx.engaged)
                sel_rows_k<<<w, kThreads, 0, s>>>(graph ? source_sel + i * max_sel : ctx.sel[i], selections, d_pos, w, d_sel);
            const int width = ctx.engaged ? ctx.n_sel + w : 0;
            KvAttnView kv_view{};
            // A captured graph must not freeze the first request's context length.
            // d_pq holds absolute end positions, refreshed on every replay.
            const int end = graph ? (recent ? std::min(max_tokens, cache->dsa_recent_slots) : max_tokens)
                                  : a + w;
            const int32_t* live_end = graph ? d_pq + w - 1 : nullptr;
            if (!kv_cache_prepare_attn(*cache, blk, w, end, live_end,
                                       ctx.engaged ? d_sel : nullptr, width, kv_view, e, s))
                throw std::runtime_error(e);
            // Every query as a decode step at its position would run it: in one call a stage (MlaPerQuery), the
            // same arithmetic as the call-a-query loop below, which is kept for a geometry that has no such call.
            if (pq_ok) {
                mla_absorb(pj.q, L[L_K_B].p, L[L_K_B].type, qk, nope, kv_lora, n_head, w, absorbed, abs_sc, s, &pq);
                mla_attention(absorbed, pj.q_pe, kv_view.kv_cmpr, kv_view.k_pe, kv_format(*cache),
                              (const float*) L[L_SINKS].p, L[L_V_B].p, L[L_V_B].type, kv_lora, n_rot, v_head,
                              n_head, w, kv_view.n_kv, d_pos, kv_view.gathered ? nullptr : d_kv_pos,
                              /*causal_window=*/0, kq_scale, kqv, att_sc, s,
                              kv_view.gathered ? kv_view.kv_stride : max_tokens, nullptr, kv_view.sel, width,
                              max_sel, &pq, 0, false, kv_view.gathered);
            } else
            for (int j = 0; j < w; ++j) {
                float* abs_j = absorbed + (std::size_t) j * kv_lora * n_head;
                mla_absorb(pj.q + (std::size_t) j * qk * n_head, L[L_K_B].p, L[L_K_B].type, qk, nope, kv_lora, n_head,
                           1, abs_j, abs_sc, s);
                mla_attention(abs_j, pj.q_pe + (std::size_t) j * n_rot * n_head, kv_view.kv_cmpr, kv_view.k_pe,
                              kv_format(*cache), (const float*) L[L_SINKS].p, L[L_V_B].p, L[L_V_B].type, kv_lora,
                              n_rot, v_head, n_head, 1, kv_view.gathered ? kv_view.n_kv : (a + j + 1), d_pos + j,
                              kv_view.gathered ? nullptr : d_kv_pos, /*causal_window=*/0, kq_scale,
                              kqv + (std::size_t) j * v_head * n_head, att_sc, s,
                              kv_view.gathered ? kv_view.kv_stride : max_tokens, nullptr,
                              kv_view.sel != nullptr ? kv_view.sel + (std::size_t) j * width : nullptr, width,
                              max_sel, nullptr, 0, false, kv_view.gathered);
            }
            // gate(u) on the head-wide value, wo, then the DRAFTER's post_attention_norm
#ifdef STRATA_HY41_SM86_MOE
            if (q4) {
                const int dim = v_head * n_head;
                float* attn_gate = static_cast<float*>(out_sc);
                void* gated = attn_gate + w * dim;
                project_q4(w, n, L[L_GATE].p, u_q8, attn_gate, dim, s);
                own::sigmoid_gate_quantize_act(kqv, attn_gate, gated, dim, w, s);
                project_q4(w, dim, L[L_WO].p, gated, attn_out, n, s);
                own::rms_norm_weighted_wide(attn_out, (const float*) L[L_POST_NORM].p, w, n, eps, s);
            } else
#endif
            mla_output(kqv, u, L[L_GATE].p, L[L_GATE].type, L[L_WO].p, L[L_WO].type, (const float*) L[L_POST_NORM].p, n,
                       v_head * n_head, w, eps, attn_out, out_sc, s, u_in);
#ifdef STRATA_HY41_SM86_MOE
            if (fused)
                sm86::draft::residual(x, attn_out, (const float*) L[L_FFN_NORM].p,
                                      nullptr, t_q8, w, eps, s);
            else
#endif
            {
                kernels::add_inplace(x, attn_out, (int64_t) w * n, s);
                norm_q8(x, (const float*) L[L_FFN_NORM].p, t, t_q8, w, n);
            }
#ifdef STRATA_HY41_SM86_MOE
            if (q4) project_q4(w, n, L[L_FFN_GATE].p, t_q8, gate, n_ff, s, L[L_FFN_UP].p, up);
            else if (packed) sm86::draft::window<3072>(w, L[L_FFN_GATE].p, t_q8, gate, n_ff, s, L[L_FFN_UP].p, up);
            else
#endif
            if (L[L_FFN_GATE].type != L[L_FFN_UP].type ||
                !own::mmvq_pair(L[L_FFN_GATE].type, L[L_FFN_GATE].p, L[L_FFN_UP].p, t_q8, gate, up, n, n_ff,
                                           w, s)) {
                own::mmvq(L[L_FFN_GATE].type, L[L_FFN_GATE].p, t_q8, gate, n, n_ff, w, s);
                own::mmvq(L[L_FFN_UP].type, L[L_FFN_UP].p, t_q8, up, n, n_ff, w, s);
            }
            own::swiglu_quantize_act(gate, up, ff_q8, n_ff, w, s);
#ifdef STRATA_HY41_SM86_MOE
            if (q4) project_q4(w, n_ff, L[L_FFN_DOWN].p, ff_q8, ffn_out, n, s);
            else if (packed) sm86::draft::window<9216>(w, L[L_FFN_DOWN].p, ff_q8, ffn_out, n, s);
            else
#endif
            own::mmvq(L[L_FFN_DOWN].type, L[L_FFN_DOWN].p, ff_q8, ffn_out, n_ff, n, w, s);
            if (!fused || i == 4) kernels::add_inplace(x, ffn_out, (int64_t) w * n, s);
        }
        own::rms_norm_block(x, F(G_OUT_NORM), hs, w, n, eps, s);

        // The uncorrected head is independent of previous picks in DFly2.1.
        // Read the large shared matrix once per column group.
        if (v21) {
            float* full = logits;
#ifdef STRATA_HY41_SM86_MOE
            if (head.q) {
                own::quantize_act(hs, h_q8, n, k, s);
                head.screen(k, h_q8, logits, s);
                full = head.shadow;
            }
#endif
            if (full && tw.output_type == 30) {
                // Pad to one column group so BF16 reads the shared weights once.
                const int cols = k <= 2 ? k : k <= 4 ? 4 : 8;
                if (cols > k)
                    check(cudaMemsetAsync(hs + k * n, 0, (cols - k) * n * sizeof(float), s), "head padding");
                own::bf16_gemv_cols(hs, static_cast<const uint16_t*>(tw.output), full, n, vocab, cols, s);
            } else if (full) {
                if (full == logits) own::quantize_act(hs, h_q8, n, k, s);
                own::mmvq(tw.output_type, tw.output, h_q8, full, n, vocab, k, s);
            }
        }

        // Keep correction-head picks on device. Break argmax ties by lowest ID.
        for (int j = 1; j <= k; ++j) {
            const float* hj = hs + (std::size_t) (v21 ? j - 1 : j) * n;
            float* scores = logits + (v21 ? (std::size_t) (j - 1) * vocab : 0);
            const float* prev = j == 1 ? e0 : eprev;
            pair(hj, F(G_C_HNORM), prev, F(G_C_ENORM), c_in, c_q8);
#ifdef STRATA_HY41_SM86_MOE
            if (q4) project_q4(1, 2 * n, glob[G_C_GATE].p, c_q8, cg, n_corr, s, glob[G_C_UP].p, cu);
            else if (packed) sm86::draft::apply<6144>(glob[G_C_GATE].p, c_q8, cg, n_corr, s, glob[G_C_UP].p, cu);
            else
#endif
            if (!v21 || !own::mmvq_pair(kQ8_0, glob[G_C_GATE].p, glob[G_C_UP].p, c_q8, cg, cu, 2 * n, n_corr, 1, s)) {
                own::mmvq(glob[G_C_GATE].type, glob[G_C_GATE].p, c_q8, cg, 2 * n, n_corr, 1, s);
                own::mmvq(glob[G_C_UP].type, glob[G_C_UP].p, c_q8, cu, 2 * n, n_corr, 1, s);
            }
            own::swiglu_quantize_act(cg, cu, cff_q8, n_corr, 1, s);
            if (v21) {
                // Confidence sees the concatenated hidden and slot-scaled residual.
                float* rank = h_corr + n;
                check(cudaMemcpyAsync(h_corr, hj, (std::size_t) n * 4, cudaMemcpyDeviceToDevice, s), "lc hidden");
#ifdef STRATA_HY41_SM86_MOE
                if (q4) project_q4(1, n_corr, glob[G_C_DOWN].p, cff_q8, rank, kRank, s);
                else if (packed) sm86::draft::apply<3072>(glob[G_C_DOWN].p, cff_q8, rank, kRank, s);
                else
#endif
                own::mmvq(kQ8_0, glob[G_C_DOWN].p, cff_q8, rank, n_corr, kRank, 1, s);
                scale_rank_k<<<1, kRank, 0, s>>>(rank, F(G_LC_SCALE), j - 1);
                own::quantize_act(rank, c_q8, kRank, 1, s);
#ifdef STRATA_HY41_SM86_MOE
                if (packed) sm86::draft::apply<128>(glob[G_LC_OUT].p, c_q8, lc_logits, vocab, s);
                else
#endif
                own::mmvq(kQ8_0, glob[G_LC_OUT].p, c_q8, lc_logits, kRank, vocab, 1, s);
                kernels::add_inplace(scores, lc_logits, vocab, s);
#ifdef STRATA_HY41_SM86_MOE
                if (head.q) {
                    if (head.shadow) {
                        float* ref = head.shadow + (j-1) * vocab;
                        kernels::add_inplace(ref, lc_logits, vocab, s);
                        kernels::argmax_rows(ref, 1, vocab, arg_sc, head.reference + j-1, s);
                    }
                    head.rescore(tw.output_type, tw.output, hj, static_cast<const char*>(h_q8) + (j-1) * own::act_size(n),
                                 lc_logits, scores, s);
                }
#endif
            } else {
                own::mmvq(glob[G_C_DOWN].type, glob[G_C_DOWN].p, cff_q8, c_delta, n_corr, n, 1, s);
                check(cudaMemcpyAsync(h_corr, hj, (std::size_t) n * 4, cudaMemcpyDeviceToDevice, s), "h copy");
                kernels::add_inplace(h_corr, c_delta, n, s);
                if (tw.output_type == 30) {
                    // The shared BF16 head consumes the original F32 activation, as in the target.
                    own::bf16_gemv_cols(h_corr, static_cast<const uint16_t*>(tw.output), logits,
                                                     n, vocab, 1, s);
                } else {
                    own::quantize_act(h_corr, h_q8, n, 1, s);
                    own::mmvq(tw.output_type, tw.output, h_q8, logits, n, vocab, 1, s);
                }
            }
            kernels::argmax_rows(scores, 1, vocab, arg_sc, d_ids + (j - 1), s);
            kernels::logits_nonfinite_rows(scores, 1, vocab, d_flags + (std::size_t) (j - 1) * kernels::kNonfiniteBlocks, s);
            confidence_k<<<1, kThreads, 0, s>>>(h_corr, F(G_CONF_W), F(G_CONF_B), conf + (j - 1), n + (v21 ? kRank : 0));
            if (j < k) {
                row_by_id_k<<<blocks_for((int) emb_row_bytes), kThreads, 0, s>>>(
                    (const uint8_t*) tw.token_embd, emb_row_bytes, d_ids + (j - 1), vocab, emb_row);
                own::dequant_f32(tw.token_embd_type, emb_row, 0, 1, n, eprev, s);
            }
        }
        if (tree_on)
            alternatives_k<<<k, 256, 0, s>>>(logits, d_ids, vocab, conf, d_flags, kernels::kNonfiniteBlocks,
                                              tree_scratch->proposal);
        else if (graph) {
            static_assert(kernels::kNonfiniteBlocks <= 32);
            linear_packet_k<<<k, 32, 0, s>>>(d_ids, conf, d_flags, kernels::kNonfiniteBlocks, tree_scratch->proposal);
        }
        if (tree_on || graph)
            check(cudaMemcpyAsync(host->proposal, tree_scratch->proposal, k * sizeof(TreeProposal),
                                  cudaMemcpyDeviceToHost, s), "proposal copy");
    };
    profile::Pass profile_pass(k);
    const char* proposal_mode = "eager";
    if (profile::active) profile::start("dfly_propose", s);
    if (!graph) {
        enqueue();
    } else {
        auto& entry = graphs[k][ctx.engaged ? 1 : recent ? 2 : 0][tree_on];
        proposal_mode = "replay";
        if (!entry.exec || entry.selections != selections) {
            proposal_mode = "capture_launch";
            if (entry.exec) {
                check(cudaGraphExecDestroy(entry.exec), "dispose previous shape");
                entry = {};
            }
            cudaGraph_t captured = nullptr;
            check(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal), "begin DFly capture");
            try {
                enqueue();
            } catch (...) {
                cudaStreamEndCapture(s, &captured);
                if (captured) cudaGraphDestroy(captured);
                throw;
            }
            check(cudaStreamEndCapture(s, &captured), "end DFly capture");
            const auto rc = cudaGraphInstantiate(&entry.exec, captured, nullptr, nullptr, 0);
            cudaGraphDestroy(captured);
            check(rc, "instantiate DFly graph");
            entry.selections = selections;
            std::fprintf(stderr, "HY4_FLASH_DFLY_PROPOSAL_GRAPH captured k=%d selections=%d\n", k, selections);
        }
        check(cudaGraphLaunch(entry.exec, s), "launch DFly graph");
    }
    if (profile::active) profile::stop(s, proposal_mode);
#ifdef STRATA_HY41_SM86_MOE
    if (head.shadow)
        check(cudaMemcpyAsync(exact_ids.data(), head.reference, k * sizeof(int), cudaMemcpyDeviceToHost, s), "audit copy");
#endif
    if (!tree_on && !graph) {
        check(cudaMemcpyAsync(host_ids.data(), d_ids, (std::size_t) k * 4, cudaMemcpyDeviceToHost, s), "draft copy");
        check(cudaMemcpyAsync(host_flags.data(), d_flags, (std::size_t) k * kernels::kNonfiniteBlocks * 4,
                              cudaMemcpyDeviceToHost, s), "flag copy");
        check(cudaMemcpyAsync(confidence, conf, (std::size_t) k * 4, cudaMemcpyDeviceToHost, s), "confidence copy");
    }
    if (cudaStreamSynchronize(s) != cudaSuccess || cudaGetLastError() != cudaSuccess) {
        err = "dfly propose: the device failed at the end of the round";
        return DflyResult::restart_worker;
    }
    if (tree_on || graph) {
        const auto* packet = host->proposal;
        for (int i = 0; i < k; ++i) {
            host_ids[i] = packet[i].id;
            host_alt[i] = packet[i].alt;
            confidence[i] = packet[i].confidence;
        }
    }
#ifdef STRATA_HY41_SM86_MOE
    if (head.shadow) {
        int same = 0;
        for (int j = 0; j < k; ++j) same += exact_ids[j] == host_ids[j];
        std::fprintf(stderr, "HY41_DFLY_FAST_HEAD_AUDIT matches=%d slots=%d\n", same, k);
    }
#endif
    for (int j = 1; j <= k; ++j) {
        bool bad = host_ids[(std::size_t) (j - 1)] < 0 || host_ids[(std::size_t) (j - 1)] >= vocab;
        for (int b = 0; !tree_on && !graph && b < kernels::kNonfiniteBlocks; ++b)
            bad = bad || host_flags[(std::size_t) (j - 1) * kernels::kNonfiniteBlocks + b] != 0;
        if (bad) {
            err = "dfly propose: slot " + std::to_string(j) + " has non-finite logits";
            return DflyResult::safe_fallback;   // drained above; nothing in flight, nothing pending
        }
        draft[j - 1] = host_ids[(std::size_t) (j - 1)];
    }
    return DflyResult::ok;
}

}  // namespace strata::hy4_flash
