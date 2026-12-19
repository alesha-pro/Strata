// engine/src/nemochonk/nc_engine.cu - Native Strata 1x/2x GPU Layer-Split + Shortcut MoE Overlap Engine
// Supports Mistral 5 NemoChonk-Nano-95B AND NemoChonk-Flash-422B (BF16 + FP8-E4M3 block-32 dense,
// MXFP4 + Strata S4_K/S3_K/S2_K routed experts, GDP, DSA MQA, Wide Residual, MTP).
#include "nc_engine.hpp"
#include "nc_split_policy.hpp"
#include "nc_live_cache.hpp"
#include "nc_dense_lowbit_sm86.cuh"
#include "nc_tp_transport.cuh"
#include "nc_tp_rsag.cuh"
#include "nc_butterfly_sm86.cuh"
#include <atomic>
#include <mutex>
#include <map>
#include <condition_variable>
#ifdef __linux__
#include <pthread.h>
#include <sched.h>
#endif
#include "nc_mqa_fast_sm86.cuh"
#include "nc_mxfp4_decode_sm86.cuh"
#include "nc_gdp_wy_sm86.cuh"
#include <cuda_fp8.h>
#include "nc_gguf.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cfloat>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <thread>
#include "nc_prefetch_sm86.cuh"

namespace strata::nemochonk {

#define NC_CUDA_CHECK(call)                                                     \
    do {                                                                        \
        cudaError_t _e = (call);                                                \
        if (_e != cudaSuccess) {                                                \
            err = std::string("CUDA error at ") + __FILE__ + ":" +              \
                  std::to_string(__LINE__) + ": " + cudaGetErrorString(_e);     \
            return false;                                                       \
        }                                                                       \
    } while (0)


// The max is already available from argmax. Return just the ID and probability
// in the existing 33-entry-per-row argmax workspace.
static __global__ void draft_sum(const float* logits, int n, float* val) {
    __shared__ float warp[8];
    float x = 0;
    for(int i=blockIdx.x*256+threadIdx.x;i<n;i+=gridDim.x*256)
        x += __expf(logits[i]-val[0]);
    for(int d=16;d;d>>=1)x+=__shfl_down_sync(0xffffffff,x,d);
    if(!(threadIdx.x&31))warp[threadIdx.x/32]=x;
    __syncthreads();
    if(threadIdx.x<32){
        x=threadIdx.x<8 ? warp[threadIdx.x] : 0;
        for(int d=16;d;d>>=1)x+=__shfl_down_sync(0xffffffff,x,d);
        if(threadIdx.x==0)val[blockIdx.x+1]=x;
    }
}
static __global__ void draft_probability(const float* val, int* ids) {
    float x=val[threadIdx.x+1];
    for(int d=16;d;d>>=1)x+=__shfl_down_sync(0xffffffff,x,d);
    if(threadIdx.x==0)ids[1]=__float_as_int(1.f/x);
}

__global__ void pack_dense(const __nv_bfloat16* in, int8_t* q, __half* scales,
                           uint8_t* fp, uint8_t* ue, const float* official, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return; // n multiple of 32
    float x = __bfloat162float(in[i]);
    int b = i / 32;
    if (fp) {
        float d = official[b];
        if (!(i & 31)) ue[b] = (__float_as_uint(d) >> 23) & 255;
        fp[i] = __nv_cvt_float_to_fp8(x / d, __NV_SATFINITE, __NV_E4M3);
    } else {
        float a = fabsf(x);
        for (int s=16; s; s>>=1) a=fmaxf(a,__shfl_xor_sync(0xffffffff,a,s));
        float d = a/127.f;
        if (!(i & 31)) scales[b] = __float2half(d);
        q[i] = d > 0 ? max(-127,min(127,__float2int_rn(x/d))) : 0;
    }
}


__global__ void prepare_tasks(const uint8_t* pool, size_t stride, size_t s1, size_t w2, size_t s2,
                              const int* ids, int K, int count, const uint8_t** a,const uint8_t** b,
                              const uint8_t** c, const uint8_t** d, int* tok) {
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i<count){
        const uint8_t* p=pool+stride*ids[i];
        a[i]=p; b[i]=p+s1; c[i]=p+w2; d[i]=p+s2; tok[i]=i/K;
    }
}
__global__ void ordered_sum(const float* partial, float* out, const int* tok,
                            int n,int L,int K) {
    int t=blockIdx.y,h=blockIdx.x*blockDim.x+threadIdx.x;
    if(h>=L)return;
    float sum=0;
    if(K){
        for(int i=t*K;i<(t+1)*K;i++)sum+=partial[i*L+h];
    }else{
        for(int i=0;i<n;i++)if(tok[i]==t)sum+=partial[i*L+h];
    }
    out[t*L+h]=sum;
}


__global__ void write_probe(volatile unsigned* out, unsigned salt) {
    for(int i=0;i<1536;i++)out[i]=i^salt;
    __threadfence_system();
}

static bool probe_direction(int src,int dst,unsigned* a,unsigned* b) {
    unsigned h[1536];
    if(cudaSetDevice(src)!=cudaSuccess)return false;
    for(unsigned i=0;i<1536;i++)h[i]=i^0x701513u;
    if(cudaMemcpy(a,h,sizeof(h),cudaMemcpyHostToDevice)!=cudaSuccess ||
       cudaMemcpyPeer(b,dst,a,src,sizeof(h))!=cudaSuccess)return false;
    for(int pass=0;pass<2;pass++){
        if(pass){
            if(cudaSetDevice(src)!=cudaSuccess)return false;
            write_probe<<<1,1>>>(b,0x175925u);
            if(cudaDeviceSynchronize()!=cudaSuccess)return false;
        }
        if(cudaSetDevice(dst)!=cudaSuccess ||
           cudaMemcpy(h,b,sizeof(h),cudaMemcpyDeviceToHost)!=cudaSuccess)return false;
        for(unsigned i=0;i<1536;i++) if(h[i]!=(i^(pass?0x175925u:0x701513u)))return false;
    }
    return true;
}


__global__ void gather_emb(const __nv_bfloat16* table,const int* ids,__nv_bfloat16* out,int H){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<H)out[blockIdx.y*H+i]=table[size_t(ids[blockIdx.y])*H+i];
}

struct ExpertBytes {
    size_t w1_packed = 0; // inter * (latent / 2)
    size_t w1_scale  = 0; // inter * (latent / 32)
    size_t w2_packed = 0; // latent * (inter / 2)
    size_t w2_scale  = 0; // latent * (inter / 32)
    size_t total() const { return w1_packed + w1_scale + w2_packed + w2_scale; }
};

struct WideConnWeights {
    float* d_read_logit = nullptr;
    float* d_write_logit = nullptr;
    float* d_ret_logit = nullptr;
};

struct GdpWeights {
    bool has_fused_in = false;
    NcLinearWeight w_fused_in; // Stacked [wq; wk; wv; wo_gate; w_decay; w_beta] (6->1 launch, 1x x_in read!)
    NcLinearWeight wq, wk, wv, wo_gate, w_decay, w_beta, wo;
    __nv_bfloat16* q_conv1d = nullptr;
    __nv_bfloat16* k_conv1d = nullptr;
    __nv_bfloat16* v_conv1d = nullptr;
    float*         A_log = nullptr;
    float*         dt_bias = nullptr;
    __nv_bfloat16* o_norm = nullptr;
};

struct DsaWeights {
    bool has_fused_in = false; // Stacked [wq; wk; wv; idx_wk; idx_w_proj] (5->1 launch!)
    NcLinearWeight w_fused_in;
    NcLinearWeight wq, wk, wv, wo;
    __nv_bfloat16* idx_q_norm_w = nullptr;
    __nv_bfloat16* idx_q_norm_b = nullptr;
    NcLinearWeight idx_wq_b, idx_wk, idx_w_proj;
    __nv_bfloat16* idx_k_norm_w = nullptr;
    __nv_bfloat16* idx_k_norm_b = nullptr;
};

struct DenseFfnWeights {
    NcLinearWeight w1, w2;
};

struct HostExpertSlice {
    ExpertFmt fmt = ExpertFmt::MXFP4;
    size_t w1_off = 0, s1_off = 0, w2_off = 0, s2_off = 0;
    size_t nbytes = 0;
};

struct MoeLayerWeights {
    float*         d_shortcut_read_logit = nullptr;
    __nv_bfloat16* shortcut_pre_norm = nullptr;
    NcLinearWeight gate;
    float*         router_biases = nullptr;
    NcLinearWeight down_proj, up_proj;
    __nv_bfloat16* latent_norm = nullptr;
    NcLinearWeight shared_w1, shared_w2;

    // Variable-size contiguous host RAM arena holding all 512 experts (MXFP4, S4_K, S3_K, or S2_K!)
    std::unique_ptr<uint8_t[]> host_arena;
    size_t host_arena_bytes = 0;
    bool registered = false;
    int* device_map = nullptr;
    int* decode_map = nullptr;
    uint8_t* borrowed = nullptr;
    std::vector<int> decode_slots, refill;
    std::string ckpt_prefix;
    std::vector<HostExpertSlice> slices; // size 512
    bool pinned_mxfp4_no_host = false;

    // GPU VRAM resident pool for MXFP4 experts (each slot = eb.total() bytes)
    uint8_t* d_expert_pool = nullptr;
    int vram_slots = 0;

    // Asymmetric Peer GPU VRAM resident pool (when --peer-device >= 0)
    uint8_t* d_peer_expert_pool = nullptr;
    int peer_vram_slots = 0;
    std::vector<int> peer_expert_to_slot;
    std::vector<int> peer_slot_to_expert;

    std::vector<int> expert_to_slot;
    std::vector<int> slot_to_expert;
    std::vector<uint64_t> slot_last_use;
    std::vector<uint32_t> expert_hits;
    uint64_t lru_clock = 0;
    std::unique_ptr<live::Policy> adaptive;

    // Async g.copy_stream LRU promotion state (zero g.stream stall!)
    bool promo_in_flight = false;
    int  promo_cand = -1;
    int  promo_slot = -1;
    cudaEvent_t promo_ev = nullptr;

    const uint8_t* host_w1_p(int e) const { return host_arena.get() + slices[(size_t)e].w1_off; }
    const uint8_t* host_w1_s(int e) const { return slices[(size_t)e].fmt == ExpertFmt::MXFP4 ? (host_arena.get() + slices[(size_t)e].s1_off) : nullptr; }
    const uint8_t* host_w2_p(int e) const { return host_arena.get() + slices[(size_t)e].w2_off; }
    const uint8_t* host_w2_s(int e) const { return slices[(size_t)e].fmt == ExpertFmt::MXFP4 ? (host_arena.get() + slices[(size_t)e].s2_off) : nullptr; }

    uint8_t* gpu_slot_base(int slot, const ExpertBytes& eb) const { return d_expert_pool + (size_t)slot * eb.total(); }
    const uint8_t* gpu_w1_p(int slot, const ExpertBytes& eb) const { return gpu_slot_base(slot, eb); }
    const uint8_t* gpu_w1_s(int slot, const ExpertBytes& eb) const { return gpu_w1_p(slot, eb) + eb.w1_packed; }
    const uint8_t* gpu_w2_p(int slot, const ExpertBytes& eb) const { return gpu_w1_s(slot, eb) + eb.w1_scale; }
    const uint8_t* gpu_w2_s(int slot, const ExpertBytes& eb) const { return gpu_w2_p(slot, eb) + eb.w2_packed; }

    uint8_t* peer_slot_base(int slot, const ExpertBytes& eb) const { return d_peer_expert_pool + (size_t)slot * eb.total(); }
    const uint8_t* peer_w1_p(int slot, const ExpertBytes& eb) const { return peer_slot_base(slot, eb); }
    const uint8_t* peer_w1_s(int slot, const ExpertBytes& eb) const { return peer_w1_p(slot, eb) + eb.w1_packed; }
    const uint8_t* peer_w2_p(int slot, const ExpertBytes& eb) const { return peer_w1_s(slot, eb) + eb.w1_scale; }
    const uint8_t* peer_w2_s(int slot, const ExpertBytes& eb) const { return peer_w2_p(slot, eb) + eb.w2_packed; }
};

struct BlockWeights {
    int gpu_slot = 0;
    BlockSpec spec;

    // Device-local NCV1 row: rank scales followed by rank basis vectors.
    const float* d_cvec = nullptr;
    int cvec_rank = 0;
    void project_streams(float* x, int n, int H, int R, cudaStream_t stream) const {
        if (cvec_rank)
            nc_cvec_project(x, d_cvec + cvec_rank, d_cvec, cvec_rank, n, H, R, stream);
    }

    __nv_bfloat16* attn_norm = nullptr;
    WideConnWeights attn_conn;
    GdpWeights gdp;
    DsaWeights dsa;

    __nv_bfloat16* ffn_norm = nullptr;
    WideConnWeights ffn_conn;
    DenseFfnWeights dense;
    MoeLayerWeights moe;
};

struct GdpState {
    __nv_bfloat16* q_conv = nullptr;
    __nv_bfloat16* k_conv = nullptr;
    __nv_bfloat16* v_conv = nullptr;
    float* ssm = nullptr;
    // Optional on-device history for zero-replay MTP verify rollback [4, ...]
    __nv_bfloat16* q_conv_hist = nullptr;
    __nv_bfloat16* k_conv_hist = nullptr;
    __nv_bfloat16* v_conv_hist = nullptr;
    float* ssm_hist = nullptr;
};

struct DsaCache {
    __nv_bfloat16* k_cache = nullptr;
    __nv_bfloat16* v_cache = nullptr;
    __nv_bfloat16* idx_k_cache = nullptr;
};

struct MtpWeights {
    bool loaded = false;
    int gpu_slot = 0;
    __nv_bfloat16* norm_e = nullptr;
    __nv_bfloat16* norm_h = nullptr;
    NcLinearWeight linear;
    __nv_bfloat16* attn_norm = nullptr;
    DsaWeights dsa;
    __nv_bfloat16* ffn_norm = nullptr;
    MoeLayerWeights moe;
    __nv_bfloat16* final_norm = nullptr;
    DsaCache cache;
    int pos = 0;
};

struct GpuCtx {
    int8_t* act=nullptr;
    // Do not alias the two readers of the wide residual. A draft catch-up
    // may also use the attention slot before the verification head runs.
    enum class Slot {Attn, Shortcut, Ffn, Latent, Gdp, Head, Relu, Count};
    static constexpr int stride=4*4096*9/8;
    int8_t* packed=nullptr;
    bool pack_relu=false;
    int8_t* slot(Slot id,int rows) const {
        if(!packed||rows>4||(id==Slot::Relu&&!pack_relu))return nullptr;
        return packed+int(id)*stride;
    }
    NcLinearWeight prepared(NcLinearWeight w,Slot id,int rows) const {
        if(auto* src=slot(id,rows);src&&w.act){
            w.act=src;
            w.prepacked=true;
        }
        return w;
    }
    static constexpr int PROMO_RING = 8;
    int dev_id = 0;
    __nv_bfloat16* table = nullptr;
    int* token_ids = nullptr;
    int slab_size = 48;
    uint8_t* slab[2]{};
    cudaEvent_t ready[2]{}, used[2]{};
    cudaEvent_t consumed = nullptr;
    int* live_pos = nullptr;
    cudaEvent_t handoff = nullptr;
    int sm_version = 80;
    bool has_bf16_tc = true;
    std::string dev_name;
    cudaStream_t stream = nullptr;
    cudaStream_t copy_stream = nullptr;
    sm86::ahead::Packet *route_host = nullptr, *route_device = nullptr;
    cublasHandle_t cublas = nullptr;
    cublasHandle_t wy_handle = nullptr;
    sm86::gdp::Block* wy_blocks = nullptr;
    size_t wy_bytes = 0, arena_bytes = 0, allocated = 0;
    size_t scratch = 0, block_bytes = 0, head_bytes = 0, draft_bytes = 0;
    cudaEvent_t hot_start = nullptr, hot_end = nullptr;
    cudaEvent_t route_ev = nullptr;
    int32_t* h_argmax_pin = nullptr;
    static constexpr int COPY_RING = 8;
    cudaEvent_t copy_slot_ev[COPY_RING] = {};
    int copy_slot_cur = 0;
    std::map<int,cudaGraphExec_t> segments;
    sm86::mx::Work mx_work{};
    std::vector<void*> allocs;

    // Reusable scratch for FP8->BF16 dequant (sm_80+) OR Turing sm_75 BF16->FP16 TC prefill fallback
    __nv_bfloat16* d_fp8_deq = nullptr;
    size_t max_fp8_elems = 0;
    size_t max_linear_elems = 0;
    size_t max_linear_io = 0;

    // Pinned host staging ring for truly non-blocking PCIe H2D LRU promotions on copy_stream
    uint8_t*    h_promo_ring[PROMO_RING] = {};
    cudaEvent_t promo_ring_ev[PROMO_RING] = {};
    int         promo_ring_cur = 0;

    float* d_streams = nullptr;
    __nv_bfloat16* d_emb_in = nullptr;
    __nv_bfloat16* d_normed = nullptr;
    __nv_bfloat16* d_shortcut = nullptr;
    __nv_bfloat16* d_mixer_out = nullptr;
    __nv_bfloat16* d_ffn_in = nullptr;
    __nv_bfloat16* d_ffn_out = nullptr;
    __nv_bfloat16* d_shared_out = nullptr;
    __nv_bfloat16* d_routed_out = nullptr;

    __nv_bfloat16* d_gdp_fused = nullptr;
    __nv_bfloat16* d_gdp_q = nullptr;
    __nv_bfloat16* d_gdp_k = nullptr;
    __nv_bfloat16* d_gdp_v = nullptr;
    __nv_bfloat16* d_gdp_q_c = nullptr;
    __nv_bfloat16* d_gdp_k_c = nullptr;
    __nv_bfloat16* d_gdp_v_c = nullptr;
    __nv_bfloat16* d_gdp_gate = nullptr;
    __nv_bfloat16* d_gdp_decay = nullptr;
    __nv_bfloat16* d_gdp_beta = nullptr;
    __nv_bfloat16* d_gdp_o = nullptr;
    __nv_bfloat16* d_gdp_onorm = nullptr;

    __nv_bfloat16* d_dsa_fused = nullptr;
    __nv_bfloat16* d_dsa_q = nullptr;
    __nv_bfloat16* d_dsa_k = nullptr;
    __nv_bfloat16* d_dsa_v = nullptr;
    __nv_bfloat16* d_dsa_o = nullptr;
    __nv_bfloat16* d_idx_qin = nullptr;
    __nv_bfloat16* d_idx_q = nullptr;
    __nv_bfloat16* d_idx_k = nullptr;
    __nv_bfloat16* d_idx_kn = nullptr;
    __nv_bfloat16* d_idx_w = nullptr;
    float*         d_idx_scores = nullptr;
    int32_t*       d_idx_topk = nullptr;
    float*         d_attn_split_o = nullptr;
    float*         d_attn_split_ml = nullptr;

    __nv_bfloat16* d_dense_inter = nullptr;
    __nv_bfloat16* d_shared_inter = nullptr;
    float*         d_router_logits = nullptr;
    int32_t*       d_topk_ids = nullptr;
    float*         d_topk_wts = nullptr;
    __nv_bfloat16* d_latent_in = nullptr;
    float*         d_latent_in_f32 = nullptr;
    float*         d_partial = nullptr;
    float*         d_latent_accum = nullptr;
    float*         d_latent_cpu_in = nullptr;
    __nv_bfloat16* d_latent_normed = nullptr;
    __nv_bfloat16* d_moe_inter = nullptr;

    const uint8_t** d_w1_ptrs = nullptr;
    const uint8_t** d_s1_ptrs = nullptr;
    const uint8_t** d_w2_ptrs = nullptr;
    const uint8_t** d_s2_ptrs = nullptr;
    int32_t*        d_task_tok = nullptr;
    float*          d_task_wt = nullptr;
    GpuExpertGroup* d_groups = nullptr;

    int32_t* h_topk_ids = nullptr;
    int* h_cache_map = nullptr;
    float*   h_topk_wts = nullptr;
    float*   h_latent_in = nullptr;
    float*   h_latent_cpu = nullptr;
    const uint8_t** h_w1_ptrs = nullptr;
    const uint8_t** h_s1_ptrs = nullptr;
    const uint8_t** h_w2_ptrs = nullptr;
    const uint8_t** h_s2_ptrs = nullptr;
    int32_t* h_task_tok = nullptr;
    float*   h_task_wt = nullptr;
    GpuExpertGroup* h_groups = nullptr;

    float*         d_readout_logit = nullptr;
    __nv_bfloat16* d_final_norm_w = nullptr;
    NcLinearWeight output_w;
    __nv_bfloat16* d_final_h = nullptr;
    __nv_bfloat16* d_saved_last_h = nullptr;
    __nv_bfloat16* d_mtp_concat = nullptr;
    __nv_bfloat16* d_mtp_x = nullptr;
    __nv_bfloat16* d_mtp_res = nullptr;
    float*         d_logits = nullptr;
    int32_t*       d_argmax_id = nullptr;
    float*         d_argmax_val = nullptr;

    template <typename T>
    T* dev_alloc(size_t count, std::string& err) {
        void* p = nullptr;
        cudaError_t e = cudaMalloc(&p, count * sizeof(T));
        if (e != cudaSuccess) {
            err = std::string("cudaMalloc(") + std::to_string(count * sizeof(T) / (1024 * 1024)) +
                  " MiB) failed on GPU " + std::to_string(dev_id) + ": " + cudaGetErrorString(e);
            return nullptr;
        }
        allocated += count*sizeof(T);
        allocs.push_back(p);
        return static_cast<T*>(p);
    }

    void free_all() {
        cudaSetDevice(dev_id);
        if (copy_stream) cudaStreamSynchronize(copy_stream);
        if (stream) cudaStreamSynchronize(stream);
        for (int i = 0; i < PROMO_RING; ++i) {
            if (promo_ring_ev[i]) { cudaEventDestroy(promo_ring_ev[i]); promo_ring_ev[i] = nullptr; }
            if (h_promo_ring[i])  { cudaFreeHost(h_promo_ring[i]); h_promo_ring[i] = nullptr; }
        }
        for(int i=0;i<2;i++){
            if(ready[i])cudaEventDestroy(ready[i]);
            if(used[i])cudaEventDestroy(used[i]);
        }
        if(consumed){cudaEventDestroy(consumed);consumed=nullptr;}
        if(handoff){cudaEventDestroy(handoff);handoff=nullptr;}
        if(hot_start)cudaEventDestroy(hot_start);
        if(hot_end)cudaEventDestroy(hot_end);
        if(route_ev){cudaEventDestroy(route_ev);route_ev=nullptr;}
        for(int i=0;i<COPY_RING;i++)if(copy_slot_ev[i]){cudaEventDestroy(copy_slot_ev[i]);copy_slot_ev[i]=nullptr;}
        for(auto& s:segments)if(s.second)cudaGraphExecDestroy(s.second);
        for (void* p : allocs) cudaFree(p);
        allocs.clear();
        auto free_host = [](auto*& p) { if (p) { cudaFreeHost(p); p = nullptr; } };
        free_host(h_topk_ids); free_host(h_topk_wts);
        free_host(h_cache_map);
        free_host(route_host);
        free_host(h_latent_in); free_host(h_latent_cpu);
        free_host(h_w1_ptrs); free_host(h_s1_ptrs);
        free_host(h_w2_ptrs); free_host(h_s2_ptrs);
        free_host(h_task_tok); free_host(h_task_wt);
        free_host(h_groups);
        free_host(h_argmax_pin);
        if (wy_handle) { cublasDestroy(wy_handle); wy_handle=nullptr; }
        if (cublas) { cublasDestroy(cublas); cublas = nullptr; }
        if (copy_stream) { cudaStreamDestroy(copy_stream); copy_stream = nullptr; }
        if (stream) { cudaStreamDestroy(stream); stream = nullptr; }
    }
};

struct PeerCtx {
    int dev_id = -1;
    int sm_version = 80;
    std::string dev_name;
    cudaStream_t stream = nullptr;
    cudaEvent_t done_ev = nullptr;
    std::vector<void*> allocs;

    __nv_bfloat16* d_latent_in = nullptr;
    __nv_bfloat16* d_moe_inter = nullptr;
    float* d_latent_accum = nullptr;
    const uint8_t** d_w1_ptrs = nullptr;
    const uint8_t** d_s1_ptrs = nullptr;
    const uint8_t** d_w2_ptrs = nullptr;
    const uint8_t** d_s2_ptrs = nullptr;
    int32_t* d_task_tok = nullptr;
    float* d_task_wt = nullptr;
    GpuExpertGroup* d_groups = nullptr;
    int* d_blocks_finished = nullptr;

    // Pinned staging for peer inputs
    __nv_bfloat16* h_latent_in_bf16 = nullptr;
    const uint8_t** h_w1_ptrs = nullptr;
    const uint8_t** h_s1_ptrs = nullptr;
    const uint8_t** h_w2_ptrs = nullptr;
    const uint8_t** h_s2_ptrs = nullptr;
    int32_t* h_task_tok = nullptr;
    float* h_task_wt = nullptr;
    GpuExpertGroup* h_groups = nullptr;

    // Portable mapped host memory for zero-P2P direct hardware signaling (PR #7310)
    float* h_latent_out = nullptr;
    float* d_latent_out_peer = nullptr;
    float* d_latent_out_main = nullptr;
    volatile uint32_t* h_done_flag = nullptr;
    uint32_t* d_done_flag_peer = nullptr;
    uint32_t* d_done_flag_main = nullptr;
    uint32_t seq = 0;

    bool active() const { return dev_id >= 0; }

    template <typename T>
    T* dev_alloc(size_t count, std::string& err) {
        void* p = nullptr;
        cudaError_t e = cudaMalloc(&p, count * sizeof(T));
        if (e != cudaSuccess) {
            err = std::string("Peer cudaMalloc(") + std::to_string(count * sizeof(T) / (1024 * 1024)) +
                  " MiB) failed on GPU " + std::to_string(dev_id) + ": " + cudaGetErrorString(e);
            return nullptr;
        }
        allocs.push_back(p);
        return static_cast<T*>(p);
    }

    void free_all() {
        if (dev_id >= 0) {
            cudaSetDevice(dev_id);
            if (stream) cudaStreamSynchronize(stream);
            for (void* p : allocs) cudaFree(p);
            allocs.clear();
            if (done_ev) { cudaEventDestroy(done_ev); done_ev = nullptr; }
            if (stream) { cudaStreamDestroy(stream); stream = nullptr; }
        }
        auto free_host = [](auto*& p) { if (p) { cudaFreeHost((void*)p); p = nullptr; } };
        free_host(h_latent_in_bf16);
        free_host(h_w1_ptrs); free_host(h_s1_ptrs);
        free_host(h_w2_ptrs); free_host(h_s2_ptrs);
        free_host(h_task_tok); free_host(h_task_wt);
        free_host(h_groups);
        free_host(h_latent_out);
        free_host(h_done_flag);
        d_latent_out_peer = d_latent_out_main = nullptr;
        d_done_flag_peer = d_done_flag_main = nullptr;
        seq = 0;
        dev_id = -1;
    }
};

struct NcEngine::Impl {
    SafetensorsDir st;
    GgufDir gguf;
    bool is_gguf = false;
    ExpertBytes eb;
    std::vector<GpuCtx> gpus;
    PeerCtx peer;
    bool peer_direct_signal = false;
    std::vector<BlockWeights> blocks;
    std::vector<GdpState> gdp_states;
    std::vector<DsaCache> dsa_caches;
    MtpWeights mtp;

    std::unique_ptr<uint16_t[]> tok_embeddings;
    uint16_t* h_emb_stage = nullptr;       // pinned
    uint16_t* h_mtp_emb_stage = nullptr;   // pinned (isolated from forward_tokens)
    float*    h_streams_bridge = nullptr;  // pinned
    bool p2p_ok = false;
    std::vector<bool> p2p_pair; // p2p_pair[gi] = true if GPU gi-1 <-> GPU gi supports peer access
    bool taps_dumped = false;
    bool record_gdp_hist = false;
    bool early_cpu = false, profile_split = false, reclaim = false;
    SplitArena arena;
    bool phase(int rows, NcStats& stats, std::string& err) {
        if(!reclaim)return true;
        bool leaving=arena.decoding && rows>4;
        bool reload=arena.enter(rows);
        if(leaving && stage_min)for(auto& g:gpus){
            NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
            for(auto e:g.used)NC_CUDA_CHECK(cudaEventRecord(e,g.stream));
        }
        if(!reload)return true;
        // Staging's DMA -> ready -> main-stream dependency also protects WY
        // reuse. On return to prefill, fence slab writers against decode reads.
        for(auto& b:blocks){
            auto& m=b.moe;
            if(!m.borrowed)continue;
            auto& g=gpus[b.gpu_slot];
            NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
            size_t off=0;
            for(int e:m.refill){
                NC_CUDA_CHECK(cudaMemcpyAsync(m.borrowed+off,m.host_w1_p(e),eb.total(),
                                              cudaMemcpyHostToDevice,g.stream));
                off+=eb.total();
            }
            stats.reload_bytes+=off;
        }
        return true;
    }
    bool mx_q8=false, pp_bf16=false, local_wide=false;
    int stripes=16;
    int fp8_linear_count = 0;
    int sk_expert_count = 0;

    // Reusable prefill expert buckets (zero per-layer heap allocs!)
    std::vector<std::vector<std::pair<int, float>>> gpu_buckets;
    std::vector<std::vector<std::pair<int, float>>> peer_buckets;
    std::vector<std::vector<std::pair<int, float>>> cpu_buckets;

    std::unique_ptr<CpuMxfp4Pool> cpu_pool;

    ~Impl() {
        if (h_emb_stage) cudaFreeHost(h_emb_stage);
        if (h_mtp_emb_stage) cudaFreeHost(h_mtp_emb_stage);
        if (h_streams_bridge) cudaFreeHost(h_streams_bridge);
    }

    void dump_f32_device(int gpu_slot, const float* d_ptr, size_t n, const std::string& path) {
        if (path.empty()) return;
        cudaSetDevice(gpus[gpu_slot].dev_id);
        cudaStreamSynchronize(gpus[gpu_slot].stream);
        std::vector<float> buf(n);
        cudaMemcpy(buf.data(), d_ptr, n * sizeof(float), cudaMemcpyDeviceToHost);
        std::ofstream ofs(path, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(buf.data()), (std::streamsize)(n * sizeof(float)));
    }

    void dump_bf16_as_f32_device(int gpu_slot, const __nv_bfloat16* d_ptr, size_t n, const std::string& path) {
        if (path.empty()) return;
        cudaSetDevice(gpus[gpu_slot].dev_id);
        cudaStreamSynchronize(gpus[gpu_slot].stream);
        std::vector<uint16_t> raw(n);
        cudaMemcpy(raw.data(), d_ptr, n * sizeof(uint16_t), cudaMemcpyDeviceToHost);
        std::vector<float> buf(n);
        for (size_t i = 0; i < n; ++i) {
            uint32_t u = (uint32_t)raw[i] << 16;
            std::memcpy(&buf[i], &u, sizeof(float));
        }
        std::ofstream ofs(path, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(buf.data()), (std::streamsize)(n * sizeof(float)));
    }

    bool upload_bf16(GpuCtx& g, const std::string& name, size_t elems, __nv_bfloat16*& dst, std::string& err) {
        dst = g.dev_alloc<__nv_bfloat16>(elems, err);
        if (!dst) return false;
        std::vector<uint16_t> tmp(elems);
        if (is_gguf) {
            if (!gguf.read_bf16(name, tmp.data(), elems, err)) return false;
        } else {
            if (!st.read_bf16(name, tmp.data(), elems, err)) return false;
        }
        NC_CUDA_CHECK(cudaMemcpy(dst, tmp.data(), elems * 2, cudaMemcpyHostToDevice));
        return true;
    }

    bool upload_f32(GpuCtx& g, const std::string& name, size_t elems, float*& dst, std::string& err) {
        dst = g.dev_alloc<float>(elems, err);
        if (!dst) return false;
        std::vector<float> tmp;
        if (is_gguf) {
            tmp.resize(elems);
            if (!gguf.read_f32(name, tmp.data(), elems, err)) return false;
        } else {
            if (!st.read_as_f32(name, tmp, elems, err)) return false;
        }
        NC_CUDA_CHECK(cudaMemcpy(dst, tmp.data(), elems * sizeof(float), cudaMemcpyHostToDevice));
        return true;
    }

    // Unified BF16 OR FP8-E4M3 block-32 linear loader!

    int capacity = 0;
    bool capturing_step = false;
    int* host_pos = nullptr;
    cudaGraphExec_t steps[6]={};
    uint64_t replays[6]={};
    bool verify_ready=false;
    bool stable = false, quant_a = false, quant_b = false, quant_c = false;
    int q8_count = 0, low_count = 0;
    int low_bits=0;
    bool low_trunk=false, low_head=false;
    size_t low_bytes_saved=0;
    bool q8all=false, replicated=false;
    int stage_min=0, stage_warm=0;
    int cache_warm=0, cache_budget=0;
    bool prefill=false;
    live::Round admissions;
    bool split_fast=false;
    bool specter=false;
    int specter_ahead=2, specter_inflight=2;
    int specter_step_h2d=0, specter_step_cap=28;
    int specter_pipe_mode=-1;
    int specter_defer_mode=1; // 1 = defer H2Ds to lm_head+draft window (zero trunk-verify USB4 contention!)
    int specter_draft_k_cold=4, specter_draft_k_warm=2;
    struct DeferredAdmit {
        MoeLayerWeights* moe;
        int expert;
        uint32_t priority;
        bool is_prefetch;
    };
    std::vector<DeferredAdmit> deferred_admits;

    void flush_specter_draft_admits(GpuCtx& g, NcStats& stats) {
        if (!specter || !cache_budget || deferred_admits.empty()) {
            deferred_admits.clear();
            return;
        }
        // Only submit if previous step copy_stream burst is already drained (zero multi-step USB4 backlog!)
        if (!can_submit_h2d(g, 1)) {
            stats.specter_usb4_throttled += deferred_admits.size();
            deferred_admits.clear();
            return;
        }
        // Measure average hit rate across queued layers to pick cold vs warm burst size
        int cold_cnt = 0;
        for (const auto& d : deferred_admits) {
            if (d.moe->adaptive && d.moe->adaptive->sp_is_cold_regime()) ++cold_cnt;
        }
        int limit = (cold_cnt * 2 >= (int)deferred_admits.size()) ? specter_draft_k_cold : specter_draft_k_warm;
        limit = std::min(limit, cache_budget);
        std::stable_sort(deferred_admits.begin(), deferred_admits.end(),
            [](const DeferredAdmit& a, const DeferredAdmit& b) { return a.priority > b.priority; });
        int sent = 0;
        for (const auto& d : deferred_admits) {
            if (sent >= limit) break;
            auto* pol = d.moe->adaptive.get();
            if (!pol || pol->pending >= 0 || d.moe->expert_to_slot[d.expert] >= 0) continue;
            pol->submit(d.expert, d.moe->gpu_slot_base(pol->spare, eb),
                        d.moe->host_w1_p(d.expert), eb.total(),
                        g.copy_stream, d.moe->promo_ev);
            pol->pending_prefetch = d.is_prefetch;
            ++sent;
            ++stats.cache_submits;
            if (d.is_prefetch) ++stats.specter_prefetches;
        }
        if (sent > 0) mark_h2d_submitted(g);
        if ((int)deferred_admits.size() > sent)
            stats.specter_usb4_throttled += (uint64_t)((int)deferred_admits.size() - sent);
        deferred_admits.clear();
    }

    static bool can_submit_h2d(const GpuCtx& g, int max_inflight) {
        if (max_inflight <= 0) return false;
        int cap = std::min(max_inflight, GpuCtx::COPY_RING);
        int check_idx = (g.copy_slot_cur - cap + GpuCtx::COPY_RING) & (GpuCtx::COPY_RING - 1);
        return cudaEventQuery(g.copy_slot_ev[check_idx]) == cudaSuccess;
    }
    static void mark_h2d_submitted(GpuCtx& g) {
        live::check(cudaEventRecord(g.copy_slot_ev[g.copy_slot_cur], g.copy_stream));
        g.copy_slot_cur = (g.copy_slot_cur + 1) & (GpuCtx::COPY_RING - 1);
    }
    std::map<std::string,std::vector<uint64_t>> profile;
    std::ofstream trace;
    int rank=-1;
    float* partial=nullptr;
    unsigned* gate_counts=nullptr;
    int packing(const std::string& name) const {
        if (q8all && (name=="mtp_linear.weight" || name.find("mtp_layers.")==0)) return 2;
        if (name == "output.weight") return low_head ? low_bits : quant_c ? 2 : 0;
        if (name.find("layers.")!=0 || name.size()<7) return 0;
        if (low_bits) {
            auto attn=name.find(".attention.w");
            // Select the whole stacked GDP projection by its gate. DSA
            // uses the same wq/wk/wv/wo suffixes but has no GDP gate.
            if(attn!=std::string::npos && st.find(name.substr(0,attn)+".attention.wo_gate.weight"))return low_bits;
            if(low_trunk && (name.find(".shared_experts.")!=std::string::npos ||
                             name.find(".ffn.ffn.")!=std::string::npos))return low_bits;
        }
        if (st.find(name.substr(0,name.size()-7)+".qscale_weight")) return q8all ? 2 : quant_a ? 1 : 0;
        if (quant_b && (name.find(".routed_expert_down_proj.")!=std::string::npos ||
                        name.find(".routed_expert_up_proj.")!=std::string::npos ||
                        name.find(".attention.w")!=std::string::npos)) return 2;
        return 0;
    }

    bool pack_linear(GpuCtx& g, const std::vector<std::pair<std::string,int>>& items,
                     NcLinearWeight& out, int mode, std::string& err) {
        int K=out.K, N=out.N;
        if (K%32 || N<=0 || K<=0 || int64_t(N)*K>INT32_MAX-256) {
            err="unsupported packed shape"; return false;
        }
        const int n=N*K;
        std::vector<uint16_t> buf(n);
        std::vector<float> scales;
        if (mode==1) scales.resize(n/32);
        size_t off=0;
        for (auto& it:items) {
            size_t cnt=size_t(it.second)*K;
            if (!st.read_bf16(it.first,buf.data()+off,cnt,err)) return false;
            if (mode==1) {
                auto loc=st.find(it.first.substr(0,it.first.size()-7)+".qscale_weight");
                if (!loc || loc->dtype!="F32" || loc->shape!=std::vector<int64_t>{it.second,K/32} ||
                    !st.read_into(*loc,scales.data()+off/32,cnt/8,err)) {
                    err="invalid qscale: "+it.first; return false;
                }
            }
            off+=cnt;
        }
        if (mode==1) {
            for (float v:scales) {
                uint32_t u; std::memcpy(&u,&v,4);
                if (u<0x00800000 || u>=0x7f800000 || (u&0x7fffff)) {
                    err="invalid UE8M0 value in "+items.front().first; return false;
                }
            }
            out.fp8=g.dev_alloc<uint8_t>(n,err);
            out.e8m0=g.dev_alloc<uint8_t>(n/32,err);
            if (!out.fp8 || !out.e8m0) return false;
            out.is_fp8=true; out.paired_fp8=true;
            fp8_linear_count+=items.size();
        } else {
            out.bits=mode==2?8:mode;
            const size_t bytes=size_t(n)/8*out.bits;
            out.q8=g.dev_alloc<int8_t>(bytes,err);
            out.scale=g.dev_alloc<__half>(n/32,err);
            if (!out.q8 || !out.scale) return false;
            if(q8all){
                if(K>12288){err="activation workspace exceeded";return false;}
                if(!g.act)g.act=g.dev_alloc<int8_t>(4*12288*9/8,err);
                if(!g.act)return false;
                out.act=g.act;
            }
            if(out.bits==8)q8_count+=items.size();
            else {low_count+=items.size();low_bytes_saved+=n-bytes;}
        }
        if (items.front().first!="output.weight")
            g.max_fp8_elems=std::max(g.max_fp8_elems,size_t(n));
        __nv_bfloat16* tmp=nullptr;
        float* ds=nullptr;
        struct Temp {
            __nv_bfloat16*& w; float*& s;
            ~Temp(){if(w)cudaFree(w);if(s)cudaFree(s);}
        } guard{tmp,ds};
        NC_CUDA_CHECK(cudaMalloc(&tmp,size_t(n)*2));
        NC_CUDA_CHECK(cudaMemcpyAsync(tmp,buf.data(),size_t(n)*2,cudaMemcpyHostToDevice,g.stream));
        if (mode==1) {
            NC_CUDA_CHECK(cudaMalloc(&ds,n/8));
            NC_CUDA_CHECK(cudaMemcpyAsync(ds,scales.data(),n/8,cudaMemcpyHostToDevice,g.stream));
        }
        if(mode==6)sm86::nc_dense_pack_sm86(tmp,sm86::Q6_B32::from(out.q8,out.scale,n),n,g.stream);
        else pack_dense<<<(n+255)/256,256,0,g.stream>>>(tmp,out.q8,out.scale,out.fp8,out.e8m0,ds,n);
        NC_CUDA_CHECK(cudaGetLastError());
        NC_CUDA_CHECK(cudaStreamSynchronize(g.stream));
        return true;
    }

    bool upload_linear(GpuCtx& g, const std::string& weight_name, int N, int K, NcLinearWeight& out, std::string& err) {
        out = NcLinearWeight{};
        out.tp=rank>=0;
        out.N = N;
        out.K = K;
        g.max_linear_elems = std::max(g.max_linear_elems, (size_t)N * (size_t)K);
        g.max_linear_io    = std::max(g.max_linear_io, (size_t)(N + K));
        if (is_gguf) {
            out.is_fp8 = false;
            return upload_bf16(g, weight_name, (size_t)N * K, out.bf16, err);
        }
        const TensorLoc* loc = st.find(weight_name);
        if (!loc) { err = "missing linear weight: " + weight_name; return false; }

        if (loc->dtype == "BF16") {
            if (int mode=packing(weight_name))
                return pack_linear(g,{{weight_name,N}},out,mode,err);
            out.is_fp8 = false;
            return upload_bf16(g, weight_name, (size_t)N * K, out.bf16, err);
        } else if (loc->dtype == "F8_E4M3" || loc->dtype == "U8") {
            out.is_fp8 = true;
            fp8_linear_count++;
            g.max_fp8_elems = std::max(g.max_fp8_elems, (size_t)N * K);
            const size_t wbytes = (size_t)N * K;
            const size_t sbytes = (size_t)N * (size_t)(K / 32);

            std::vector<uint8_t> wbuf(wbytes);
            if (!st.read_into(*loc, wbuf.data(), wbytes, err)) return false;
            out.fp8 = g.dev_alloc<uint8_t>(wbytes, err);
            if (!out.fp8) return false;
            NC_CUDA_CHECK(cudaMemcpy(out.fp8, wbuf.data(), wbytes, cudaMemcpyHostToDevice));

            // Find companion block-32 scale (.qscale_weight or .weight_scale in U8 UE8M0 or F32)
            std::string base = weight_name;
            if (base.size() >= 7 && base.compare(base.size() - 7, 7, ".weight") == 0) {
                base = base.substr(0, base.size() - 7);
            }
            const TensorLoc* sloc = st.find(base + ".qscale_weight");
            if (!sloc) sloc = st.find(base + ".weight_scale");
            if (!sloc) sloc = st.find(base + ".weight_scale_inv");
            if (!sloc) { err = "FP8 weight missing scale tensor: " + weight_name; return false; }

            std::vector<uint8_t> e8m0(sbytes);
            if (sloc->dtype == "U8" || sloc->dtype == "F8_E8M0") {
                if (!st.read_into(*sloc, e8m0.data(), sbytes, err)) return false;
            } else if (sloc->dtype == "F32") {
                std::vector<float> sf32(sbytes);
                if (!st.read_into(*sloc, sf32.data(), sbytes * 4, err)) return false;
                for (size_t i = 0; i < sbytes; ++i) {
                    uint32_t bits; std::memcpy(&bits, &sf32[i], 4);
                    e8m0[i] = (sf32[i] <= 0.0f) ? 0 : (uint8_t)((bits >> 23) & 0xFFu);
                }
            } else {
                err = "unsupported FP8 scale dtype: " + sloc->dtype;
                return false;
            }
            out.e8m0 = g.dev_alloc<uint8_t>(sbytes, err);
            if (!out.e8m0) return false;
            NC_CUDA_CHECK(cudaMemcpy(out.e8m0, e8m0.data(), sbytes, cudaMemcpyHostToDevice));
            return true;
        }
        err = weight_name + ": unsupported linear weight dtype " + loc->dtype;
        return false;
    }

    // Stack multiple same-K linear matrices vertically into ONE contiguous GPU matrix (reads x_in ONCE, 1 launch!)
    bool try_upload_linear_stacked(GpuCtx& g, const std::vector<std::pair<std::string, int>>& items,
                                   int K, NcLinearWeight& out, bool& stacked, std::string& err) {
        stacked = false;
        if (items.empty()) return true;
        if (is_gguf) {
            int total_N = 0;
            for (const auto& it : items) {
                if (!gguf.has_tensor(it.first)) { err = "missing GGUF linear weight: " + it.first; return false; }
                total_N += it.second;
            }
            out = NcLinearWeight{};
            out.N = total_N;
            out.K = K;
            out.is_fp8 = false;
            g.max_linear_elems = std::max(g.max_linear_elems, (size_t)total_N * (size_t)K);
            g.max_linear_io    = std::max(g.max_linear_io, (size_t)(total_N + K));
            std::vector<uint16_t> buf((size_t)total_N * (size_t)K);
            size_t row_off = 0;
            for (const auto& it : items) {
                size_t elems = (size_t)it.second * (size_t)K;
                if (!gguf.read_bf16(it.first, buf.data() + row_off * (size_t)K, elems, err)) return false;
                row_off += (size_t)it.second;
            }
            out.bf16 = g.dev_alloc<__nv_bfloat16>((size_t)total_N * (size_t)K, err);
            if (!out.bf16) return false;
            NC_CUDA_CHECK(cudaMemcpy(out.bf16, buf.data(), (size_t)total_N * (size_t)K * 2, cudaMemcpyHostToDevice));
            stacked = true;
            return true;
        }
        int mode=packing(items.front().first);
        for (auto& item:items) if (packing(item.first)!=mode) return true;
        const TensorLoc* loc0 = st.find(items[0].first);
        if (!loc0) { err = "missing linear weight: " + items[0].first; return false; }
        const bool is_bf16 = (loc0->dtype == "BF16");
        const bool is_fp8  = (loc0->dtype == "F8_E4M3" || loc0->dtype == "U8");
        if (!is_bf16 && !is_fp8) return true;

        int total_N = 0;
        for (const auto& it : items) {
            const TensorLoc* l = st.find(it.first);
            if (!l) { err = "missing linear weight: " + it.first; return false; }
            if (is_bf16 && l->dtype != "BF16") return true;
            if (is_fp8 && l->dtype != "F8_E4M3" && l->dtype != "U8") return true;
            total_N += it.second;
        }

        out = NcLinearWeight{};
        out.tp=rank>=0;
        out.N = total_N;
        out.K = K;
        out.is_fp8 = is_fp8;
        g.max_linear_elems = std::max(g.max_linear_elems, (size_t)total_N * (size_t)K);
        g.max_linear_io    = std::max(g.max_linear_io, (size_t)(total_N + K));

        if (is_bf16) {
            if (mode) {
                stacked=pack_linear(g,items,out,mode,err);
                return stacked;
            }
            std::vector<uint16_t> buf((size_t)total_N * (size_t)K);
            size_t row_off = 0;
            for (const auto& it : items) {
                size_t elems = (size_t)it.second * (size_t)K;
                if (!st.read_bf16(it.first, buf.data() + row_off * (size_t)K, elems, err)) return false;
                row_off += (size_t)it.second;
            }
            out.bf16 = g.dev_alloc<__nv_bfloat16>((size_t)total_N * (size_t)K, err);
            if (!out.bf16) return false;
            NC_CUDA_CHECK(cudaMemcpy(out.bf16, buf.data(), (size_t)total_N * (size_t)K * 2, cudaMemcpyHostToDevice));
            stacked = true;
            return true;
        } else {
            fp8_linear_count += (int)items.size();
            g.max_fp8_elems = std::max(g.max_fp8_elems, (size_t)total_N * (size_t)K);
            const size_t wbytes = (size_t)total_N * (size_t)K;
            const size_t sbytes = (size_t)total_N * (size_t)(K / 32);
            std::vector<uint8_t> wbuf(wbytes);
            std::vector<uint8_t> sbuf(sbytes);
            size_t row_off = 0;
            for (const auto& it : items) {
                const TensorLoc* l = st.find(it.first);
                size_t wb = (size_t)it.second * (size_t)K;
                size_t sb = (size_t)it.second * (size_t)(K / 32);
                if (!st.read_into(*l, wbuf.data() + row_off * (size_t)K, wb, err)) return false;
                std::string base = it.first;
                if (base.size() >= 7 && base.compare(base.size() - 7, 7, ".weight") == 0) {
                    base = base.substr(0, base.size() - 7);
                }
                const TensorLoc* sloc = st.find(base + ".qscale_weight");
                if (!sloc) sloc = st.find(base + ".weight_scale");
                if (!sloc) sloc = st.find(base + ".weight_scale_inv");
                if (!sloc) { err = "FP8 weight missing scale tensor: " + it.first; return false; }
                uint8_t* sdst = sbuf.data() + row_off * (size_t)(K / 32);
                if (sloc->dtype == "U8" || sloc->dtype == "F8_E8M0") {
                    if (!st.read_into(*sloc, sdst, sb, err)) return false;
                } else if (sloc->dtype == "F32") {
                    std::vector<float> sf32(sb);
                    if (!st.read_into(*sloc, sf32.data(), sb * 4, err)) return false;
                    for (size_t i = 0; i < sb; ++i) {
                        uint32_t bits; std::memcpy(&bits, &sf32[i], 4);
                        sdst[i] = (sf32[i] <= 0.0f) ? 0 : (uint8_t)((bits >> 23) & 0xFFu);
                    }
                } else {
                    err = "unsupported FP8 scale dtype: " + sloc->dtype;
                    return false;
                }
                row_off += (size_t)it.second;
            }
            out.fp8  = g.dev_alloc<uint8_t>(wbytes, err);
            out.e8m0 = g.dev_alloc<uint8_t>(sbytes, err);
            if (!out.fp8 || !out.e8m0) return false;
            NC_CUDA_CHECK(cudaMemcpy(out.fp8,  wbuf.data(), wbytes, cudaMemcpyHostToDevice));
            NC_CUDA_CHECK(cudaMemcpy(out.e8m0, sbuf.data(), sbytes, cudaMemcpyHostToDevice));
            stacked = true;
            return true;
        }
    }

    bool load_wide_conn(GpuCtx& g, const std::string& prefix, WideConnWeights& w, std::string& err) {
        if (!upload_f32(g, prefix + ".reader.read_logit", 3, w.d_read_logit, err)) return false;
        if (!upload_f32(g, prefix + ".writer.write_logit", 3, w.d_write_logit, err)) return false;
        if (!upload_f32(g, prefix + ".writer.discount.retention_logit", 3, w.d_ret_logit, err)) return false;
        return true;
    }

    bool upload_f32_inv_sigmoid(GpuCtx& g, const std::string& name, size_t elems, float*& dst, std::string& err, float pre_scale = 1.0f) {
        dst = g.dev_alloc<float>(elems, err);
        if (!dst) return false;
        std::vector<float> tmp(elems);
        if (!gguf.read_f32(name, tmp.data(), elems, err)) return false;
        for (size_t i = 0; i < elems; ++i) {
            float p = std::min(1.0f - 1e-7f, std::max(1e-7f, tmp[i] * pre_scale));
            tmp[i] = std::log(p / (1.0f - p));
        }
        NC_CUDA_CHECK(cudaMemcpy(dst, tmp.data(), elems * sizeof(float), cudaMemcpyHostToDevice));
        return true;
    }

    bool load_wide_conn_gguf(GpuCtx& g, const std::string& blk_prefix, const std::string& kind,
                             float max_forget, WideConnWeights& w, std::string& err) {
        if (!upload_f32_inv_sigmoid(g, blk_prefix + ".hc_" + kind + "_read.weight", 3, w.d_read_logit, err, 1.0f)) return false;
        if (!upload_f32_inv_sigmoid(g, blk_prefix + ".hc_" + kind + "_write.weight", 3, w.d_write_logit, err, 0.5f)) return false;
        std::vector<float> mix(9, 0.0f);
        if (!gguf.read_f32(blk_prefix + ".hc_" + kind + "_mix.weight", mix.data(), 9, err)) return false;
        float ret_logit[3];
        for (int i = 0; i < 3; ++i) {
            float d = mix[(size_t)(i * 3 + i)];
            float p = std::min(1.0f - 1e-6f, std::max(1e-6f, (d - (1.0f - max_forget)) / max_forget));
            ret_logit[i] = std::log(p / (1.0f - p));
        }
        w.d_ret_logit = g.dev_alloc<float>(3, err);
        if (!w.d_ret_logit) return false;
        NC_CUDA_CHECK(cudaMemcpy(w.d_ret_logit, ret_logit, 3 * sizeof(float), cudaMemcpyHostToDevice));
        return true;
    }

    bool load_dsa(GpuCtx& g, const std::string& prefix, const NcConfig& cfg, DsaWeights& d, std::string& err) {
        const int H = cfg.dim;
        const int q_dim = cfg.n_heads * cfg.head_dim;
        const int kv_dim = cfg.n_kv_heads * cfg.head_dim;
        const int idx_q_dim = cfg.dsa_n_heads * cfg.dsa_head_dim;
        const int idx_k_dim = cfg.dsa_head_dim;

        std::vector<std::pair<std::string, int>> fused_items = is_gguf ? std::vector<std::pair<std::string, int>>{
            {prefix + ".attn_q.weight", q_dim},
            {prefix + ".attn_k.weight", kv_dim},
            {prefix + ".attn_v.weight", kv_dim},
            {prefix + ".indexer.attn_k.weight", idx_k_dim},
            {prefix + ".indexer.proj.weight", cfg.dsa_n_heads},
        } : std::vector<std::pair<std::string, int>>{
            {prefix + ".wq.weight", q_dim},
            {prefix + ".wk.weight", kv_dim},
            {prefix + ".wv.weight", kv_dim},
            {prefix + ".indexer.wk.weight", idx_k_dim},
            {prefix + ".indexer.weights_proj.weight", cfg.dsa_n_heads},
        };
        if (!try_upload_linear_stacked(g, fused_items, H, d.w_fused_in, d.has_fused_in, err)) return false;
        if (!d.has_fused_in) {
            if (!upload_linear(g, is_gguf ? (prefix + ".attn_q.weight") : (prefix + ".wq.weight"), q_dim, H, d.wq, err)) return false;
            if (!upload_linear(g, is_gguf ? (prefix + ".attn_k.weight") : (prefix + ".wk.weight"), kv_dim, H, d.wk, err)) return false;
            if (!upload_linear(g, is_gguf ? (prefix + ".attn_v.weight") : (prefix + ".wv.weight"), kv_dim, H, d.wv, err)) return false;
            if (!upload_linear(g, is_gguf ? (prefix + ".indexer.attn_k.weight") : (prefix + ".indexer.wk.weight"), idx_k_dim, H, d.idx_wk, err)) return false;
            if (!upload_linear(g, is_gguf ? (prefix + ".indexer.proj.weight") : (prefix + ".indexer.weights_proj.weight"), cfg.dsa_n_heads, H, d.idx_w_proj, err)) return false;
        }
        if (!upload_linear(g, is_gguf ? (prefix + ".attn_output.weight") : (prefix + ".wo.weight"), H, q_dim, d.wo, err)) return false;
        if (!upload_bf16(g, is_gguf ? (prefix + ".indexer.q_norm.weight") : (prefix + ".indexer.q_input_norm.weight"), H, d.idx_q_norm_w, err)) return false;
        if (!upload_bf16(g, is_gguf ? (prefix + ".indexer.q_norm.bias") : (prefix + ".indexer.q_input_norm.bias"), H, d.idx_q_norm_b, err)) return false;
        if (!upload_linear(g, is_gguf ? (prefix + ".indexer.attn_q_b.weight") : (prefix + ".indexer.wq_b.weight"), idx_q_dim, H, d.idx_wq_b, err)) return false;
        if (!upload_bf16(g, prefix + ".indexer.k_norm.weight", idx_k_dim, d.idx_k_norm_w, err)) return false;
        if (!upload_bf16(g, prefix + ".indexer.k_norm.bias", idx_k_dim, d.idx_k_norm_b, err)) return false;
        return true;
    }

    bool load_moe_dense_only(GpuCtx& g, const std::string& prefix, const NcConfig& cfg,
                             bool has_wide_shortcut, MoeLayerWeights& m, std::string& err) {
        const int H = cfg.dim;
        const int L = cfg.expert_latent_dim;
        const int I = replicated ? 4096 : cfg.expert_hidden_dim;
        const int E = cfg.num_experts;
        m.ckpt_prefix = prefix;

        if (is_gguf) {
            if (has_wide_shortcut) {
                if (!upload_f32_inv_sigmoid(g, prefix + ".hc_moe_read.weight", 3, m.d_shortcut_read_logit, err)) return false;
            }
            if (gguf.has_tensor(prefix + ".ffn_pre_exp_norm.weight")) {
                if (!upload_bf16(g, prefix + ".ffn_pre_exp_norm.weight", H, m.shortcut_pre_norm, err)) return false;
            }
            if (!upload_linear(g, prefix + ".ffn_gate_inp.weight", E, H, m.gate, err)) return false;
            if (cfg.use_load_balancing_bias) {
                if (!upload_f32(g, prefix + ".exp_probs_b.bias", E, m.router_biases, err)) return false;
            }
            if (!upload_linear(g, prefix + ".ffn_latent_down.weight", L, H, m.down_proj, err)) return false;
            if (!upload_bf16(g, prefix + ".ffn_routed_norm.weight", L, m.latent_norm, err)) return false;
            if (!upload_linear(g, prefix + ".ffn_latent_up.weight", H, L, m.up_proj, err)) return false;
            if (!upload_linear(g, prefix + ".ffn_up_shexp.weight", I, H, m.shared_w1, err)) return false;
            if (!upload_linear(g, prefix + ".ffn_down_shexp.weight", H, I, m.shared_w2, err)) return false;
            m.slices.resize((size_t)E);
            for (int e = 0; e < E; ++e) {
                m.slices[(size_t)e].fmt = ExpertFmt::MXFP4;
                m.slices[(size_t)e].nbytes = eb.total();
            }
            m.expert_to_slot.assign((size_t)E, -1);
            m.expert_hits.assign((size_t)E, 0);
            return true;
        }

        if (has_wide_shortcut) {
            if (!upload_f32(g, prefix + ".shortcut_moe_reader.read_logit", 3, m.d_shortcut_read_logit, err)) return false;
        }
        if (st.find(prefix + ".shortcut_moe_pre_norm.weight")) {
            if (!upload_bf16(g, prefix + ".shortcut_moe_pre_norm.weight", H, m.shortcut_pre_norm, err)) return false;
        }
        if (!upload_linear(g, prefix + ".gate.weight", E, H, m.gate, err)) return false;
        if (cfg.use_load_balancing_bias) {
            if (!upload_f32(g, prefix + ".router_biases", E, m.router_biases, err)) return false;
        }
        if (!upload_linear(g, prefix + ".routed_expert_down_proj.weight", L, H, m.down_proj, err)) return false;
        if (!upload_bf16(g, prefix + ".routed_expert_norm.weight", L, m.latent_norm, err)) return false;
        if (!upload_linear(g, prefix + ".routed_expert_up_proj.weight", H, L, m.up_proj, err)) return false;
        if (!upload_linear(g, prefix + ".shared_experts.w1.weight", I, H, m.shared_w1, err)) return false;
        if (!upload_linear(g, prefix + ".shared_experts.w2.weight", H, I, m.shared_w2, err)) return false;

        m.slices.resize((size_t)E);
        for (int e = 0; e < E; ++e) {
            std::string ep = prefix + ".experts." + std::to_string(e);
            auto& sl = m.slices[(size_t)e];
            if (st.find(ep + ".w1.weight")) {
                sl.fmt = ExpertFmt::MXFP4;
                sl.nbytes = eb.total();
            } else {
                strata::quant::sk::SkCode sc = strata::quant::sk::SkCode::S3_K;
                if (st.find(ep + ".w1.s4k"))      { sl.fmt = ExpertFmt::S4_K; sc = strata::quant::sk::SkCode::S4_K; }
                else if (st.find(ep + ".w1.s3k")) { sl.fmt = ExpertFmt::S3_K; sc = strata::quant::sk::SkCode::S3_K; }
                else if (st.find(ep + ".w1.s2k")) { sl.fmt = ExpertFmt::S2_K; sc = strata::quant::sk::SkCode::S2_K; }
                else { err = "missing expert weights for " + ep; return false; }
                sk_expert_count++;
                size_t sb = strata::quant::sk::superblock_bytes(sc);
                size_t w1b = (size_t)I * (size_t)(L / strata::quant::sk::QK_S) * sb;
                size_t w2b = (size_t)L * (size_t)(I / strata::quant::sk::QK_S) * sb;
                sl.nbytes = w1b + w2b;
            }
        }
        m.expert_to_slot.assign((size_t)E, -1);
        m.expert_hits.assign((size_t)E, 0);
        return true;
    }

    // Zero-duplication placed expert loader:
    // - If ALL MXFP4 experts fit in VRAM (`slots >= mxfp4_count`) OR static mode (`promote_thresh == 0`),
    //   VRAM-pinned MXFP4 experts are streamed straight to VRAM with ZERO duplicate host RAM copy!
    //   (Saves 22+ GiB DDR4 RAM on Flash-422B Q148 and 35+ GiB on Nano-95B static!)
    // - Non-VRAM experts (and all MXFP4 experts when dynamic LRU eviction can occur) live in `m.host_arena`.
    bool load_moe_experts_placed(GpuCtx& g, MoeLayerWeights& m, const NcConfig& cfg,
                                 int slots, int promote_thresh, std::string& err,
                                 PeerCtx* peer = nullptr, int peer_slots = 0) {
        const int E = cfg.num_experts;
        const int L = cfg.expert_latent_dim;
        const int I = cfg.expert_hidden_dim;
        std::vector<int> mxfp4_ids;
        mxfp4_ids.reserve((size_t)E);
        for (int e = 0; e < E; ++e) {
            if (m.slices[(size_t)e].fmt == ExpertFmt::MXFP4) mxfp4_ids.push_back(e);
        }

        m.vram_slots = std::min(slots, (int)mxfp4_ids.size());
        if(split_fast && m.vram_slots<E) {
            auto it=profile.find(m.ckpt_prefix);
            if(it!=profile.end()){
                const auto& freq=it->second;
                std::stable_sort(mxfp4_ids.begin(),mxfp4_ids.end(),[&](int a,int b){return freq[a]>freq[b];});
            }
        }
        if(m.borrowed){
            int n=int(m.refill.size());
            std::copy_n(mxfp4_ids.begin()+m.vram_slots,n,m.refill.begin());
        }
        m.slot_to_expert.assign((size_t)m.vram_slots, -1);
        if ((cache_warm || cache_budget) && m.vram_slots>0 && m.vram_slots<E) {
            m.adaptive=std::make_unique<live::Policy>();
            if (cache_budget) {
                m.adaptive->spare=m.vram_slots;
                m.slot_to_expert.push_back(-1);
            }
        }
        m.slot_last_use.assign((size_t)m.vram_slots, 0);

        const int avail_for_peer = std::max(0, (int)mxfp4_ids.size() - m.vram_slots);
        m.peer_vram_slots = (peer && peer->active()) ? std::min(peer_slots, avail_for_peer) : 0;
        m.peer_expert_to_slot.assign((size_t)E, -1);
        m.peer_slot_to_expert.assign((size_t)m.peer_vram_slots, -1);

        // Permanently pinned if either ALL MXFP4 experts fit in GPU0+Peer VRAM or LRU promotion is disabled
        const bool skip_host_for_vram = (m.vram_slots + m.peer_vram_slots >= (int)mxfp4_ids.size()) ||
                                        (promote_thresh <= 0 && !stage_warm && !m.adaptive);
        m.pinned_mxfp4_no_host = skip_host_for_vram;

        std::vector<bool> in_vram((size_t)E, false);
        std::vector<bool> in_peer((size_t)E, false);
        for (int s = 0; s < m.vram_slots; ++s) {
            int e = mxfp4_ids[(size_t)s];
            in_vram[(size_t)e] = true;
            m.expert_to_slot[(size_t)e] = s;
            m.slot_to_expert[(size_t)s] = e;
            m.slot_last_use[(size_t)s] = 1;
        }
        for (int s = 0; s < m.peer_vram_slots; ++s) {
            int e = mxfp4_ids[(size_t)(m.vram_slots + s)];
            in_peer[(size_t)e] = true;
            m.peer_expert_to_slot[(size_t)e] = s;
            m.peer_slot_to_expert[(size_t)s] = e;
        }
        m.lru_clock = 1;

        // Allocate VRAM expert pool on Primary GPU
        if (m.vram_slots > 0) {
            cudaSetDevice(g.dev_id);
            m.d_expert_pool = g.dev_alloc<uint8_t>(m.slot_to_expert.size() * eb.total(), err);
            if (!m.d_expert_pool) return false;
        }
        // Allocate VRAM expert pool on Peer GPU (always pinned on peer, never needs host duplicate!)
        if (m.peer_vram_slots > 0 && peer && peer->active()) {
            cudaSetDevice(peer->dev_id);
            m.d_peer_expert_pool = peer->dev_alloc<uint8_t>((size_t)m.peer_vram_slots * eb.total(), err);
            if (!m.d_peer_expert_pool) return false;
        }

        // Size host RAM arena ONLY for experts that need a host copy!
        size_t cur_off = 0;
        for (int e = 0; e < E; ++e) {
            auto& sl = m.slices[(size_t)e];
            if (in_peer[(size_t)e] || (in_vram[(size_t)e] && skip_host_for_vram)) {
                sl.w1_off = sl.s1_off = sl.w2_off = sl.s2_off = 0;
                continue;
            }
            if (sl.fmt == ExpertFmt::MXFP4) {
                sl.w1_off = cur_off;
                sl.s1_off = sl.w1_off + eb.w1_packed;
                sl.w2_off = sl.s1_off + eb.w1_scale;
                sl.s2_off = sl.w2_off + eb.w2_packed;
            } else {
                auto sc = (sl.fmt == ExpertFmt::S4_K) ? strata::quant::sk::SkCode::S4_K
                        : (sl.fmt == ExpertFmt::S3_K ? strata::quant::sk::SkCode::S3_K : strata::quant::sk::SkCode::S2_K);
                size_t w1b = (size_t)I * (size_t)(L / strata::quant::sk::QK_S) * strata::quant::sk::superblock_bytes(sc);
                sl.w1_off = cur_off;
                sl.w2_off = cur_off + w1b;
            }
            cur_off = (cur_off + sl.nbytes + 63u) & ~size_t(63);
        }
        m.host_arena_bytes = cur_off;
        if (cur_off > 0) m.host_arena.reset(new uint8_t[cur_off]);

        // Load host-resident experts in parallel
        const int n_thr = std::min(16, std::max(1, (int)std::thread::hardware_concurrency()));
        std::vector<std::string> terrs((size_t)n_thr);
        std::vector<std::thread> threads;
        threads.reserve((size_t)n_thr);
        for (int t = 0; t < n_thr; ++t) {
            threads.emplace_back([&, t]() {
                for (int e = t; e < E; e += n_thr) {
                    if (in_peer[(size_t)e] || (in_vram[(size_t)e] && skip_host_for_vram)) continue;
                    std::string ep = m.ckpt_prefix + ".experts." + std::to_string(e);
                    const auto& sl = m.slices[(size_t)e];
                    std::string lerr;
                    if (is_gguf) {
                        if (!gguf.read_expert_mxfp4(m.ckpt_prefix + ".ffn_up_exps.weight", e, (int64_t)I * L,
                                                    m.host_arena.get() + sl.w1_off, m.host_arena.get() + sl.s1_off, lerr) ||
                            !gguf.read_expert_mxfp4(m.ckpt_prefix + ".ffn_down_exps.weight", e, (int64_t)L * I,
                                                    m.host_arena.get() + sl.w2_off, m.host_arena.get() + sl.s2_off, lerr)) {
                            terrs[(size_t)t] = lerr; return;
                        }
                    } else if (sl.fmt == ExpertFmt::MXFP4) {
                        if (!st.read_named_raw(ep + ".w1.weight",       m.host_arena.get() + sl.w1_off, eb.w1_packed, lerr) ||
                            !st.read_named_raw(ep + ".w1.weight_scale", m.host_arena.get() + sl.s1_off, eb.w1_scale,  lerr) ||
                            !st.read_named_raw(ep + ".w2.weight",       m.host_arena.get() + sl.w2_off, eb.w2_packed, lerr) ||
                            !st.read_named_raw(ep + ".w2.weight_scale", m.host_arena.get() + sl.s2_off, eb.w2_scale,  lerr)) {
                            terrs[(size_t)t] = lerr; return;
                        }
                    } else {
                        const char* suf = (sl.fmt == ExpertFmt::S4_K) ? ".s4k" : (sl.fmt == ExpertFmt::S3_K ? ".s3k" : ".s2k");
                        size_t w1b = sl.w2_off - sl.w1_off;
                        size_t w2b = sl.nbytes - w1b;
                        if (!st.read_named_raw(ep + ".w1" + suf, m.host_arena.get() + sl.w1_off, w1b, lerr) ||
                            !st.read_named_raw(ep + ".w2" + suf, m.host_arena.get() + sl.w2_off, w2b, lerr)) {
                            terrs[(size_t)t] = lerr; return;
                        }
                    }
                }
            });
        }
        for (auto& th : threads) th.join();
        for (const auto& te : terrs) if (!te.empty()) { err = te; return false; }

        if((stage_min || (cache_budget && m.adaptive)) && cur_off){
            NC_CUDA_CHECK(cudaHostRegister(m.host_arena.get(),cur_off,cudaHostRegisterPortable));
            m.registered=true;
        }
        // Upload VRAM-resident MXFP4 experts (either from host_arena or directly via tiny staging buffer!)
        if (m.vram_slots > 0) {
            cudaSetDevice(g.dev_id);
            if (!skip_host_for_vram) {
                for (int s = 0; s < m.vram_slots; ++s) {
                    int e = mxfp4_ids[(size_t)s];
                    NC_CUDA_CHECK(cudaMemcpy(m.gpu_slot_base(s, eb), m.host_w1_p(e), eb.total(), cudaMemcpyHostToDevice));
                }
            } else {
                // Parallel disk read in small 16-expert batches -> H2D -> drop staging buffer (0 permanent RAM!)
                constexpr int BATCH = 16;
                std::vector<uint8_t> stage((size_t)BATCH * eb.total());
                for (int s0 = 0; s0 < m.vram_slots; s0 += BATCH) {
                    int cnt = std::min(BATCH, m.vram_slots - s0);
                    std::vector<std::string> berrs((size_t)cnt);
                    std::vector<std::thread> bths;
                    bths.reserve((size_t)cnt);
                    for (int j = 0; j < cnt; ++j) {
                        bths.emplace_back([&, j]() {
                            int e = mxfp4_ids[(size_t)(s0 + j)];
                            uint8_t* dst = stage.data() + (size_t)j * eb.total();
                            std::string lerr;
                            if (is_gguf) {
                                if (!gguf.read_expert_mxfp4(m.ckpt_prefix + ".ffn_up_exps.weight", e, (int64_t)I * L,
                                                            dst, dst + eb.w1_packed, lerr) ||
                                    !gguf.read_expert_mxfp4(m.ckpt_prefix + ".ffn_down_exps.weight", e, (int64_t)L * I,
                                                            dst + eb.w1_packed + eb.w1_scale,
                                                            dst + eb.w1_packed + eb.w1_scale + eb.w2_packed, lerr)) {
                                    berrs[(size_t)j] = lerr;
                                }
                            } else {
                                std::string ep = m.ckpt_prefix + ".experts." + std::to_string(e);
                                if (!st.read_named_raw(ep + ".w1.weight",       dst,                                           eb.w1_packed, lerr) ||
                                    !st.read_named_raw(ep + ".w1.weight_scale", dst + eb.w1_packed,                            eb.w1_scale,  lerr) ||
                                    !st.read_named_raw(ep + ".w2.weight",       dst + eb.w1_packed + eb.w1_scale,              eb.w2_packed, lerr) ||
                                    !st.read_named_raw(ep + ".w2.weight_scale", dst + eb.w1_packed + eb.w1_scale + eb.w2_packed, eb.w2_scale, lerr)) {
                                    berrs[(size_t)j] = lerr;
                                }
                            }
                        });
                    }
                    for (auto& th : bths) th.join();
                    for (const auto& be : berrs) if (!be.empty()) { err = be; return false; }
                    NC_CUDA_CHECK(cudaMemcpy(m.gpu_slot_base(s0, eb), stage.data(),
                                             (size_t)cnt * eb.total(), cudaMemcpyHostToDevice));
                }
            }
        }

        // Stream Peer-resident MXFP4 experts straight to Peer GPU VRAM (0 duplicate host RAM!)
        if (m.peer_vram_slots > 0 && peer && peer->active()) {
            cudaSetDevice(peer->dev_id);
            constexpr int BATCH = 16;
            std::vector<uint8_t> stage((size_t)BATCH * eb.total());
            for (int s0 = 0; s0 < m.peer_vram_slots; s0 += BATCH) {
                int cnt = std::min(BATCH, m.peer_vram_slots - s0);
                std::vector<std::string> berrs((size_t)cnt);
                std::vector<std::thread> bths;
                bths.reserve((size_t)cnt);
                for (int j = 0; j < cnt; ++j) {
                    bths.emplace_back([&, j]() {
                        int e = mxfp4_ids[(size_t)(m.vram_slots + s0 + j)];
                        uint8_t* dst = stage.data() + (size_t)j * eb.total();
                        std::string lerr;
                        if (is_gguf) {
                            if (!gguf.read_expert_mxfp4(m.ckpt_prefix + ".ffn_up_exps.weight", e, (int64_t)I * L,
                                                        dst, dst + eb.w1_packed, lerr) ||
                                !gguf.read_expert_mxfp4(m.ckpt_prefix + ".ffn_down_exps.weight", e, (int64_t)L * I,
                                                        dst + eb.w1_packed + eb.w1_scale,
                                                        dst + eb.w1_packed + eb.w1_scale + eb.w2_packed, lerr)) {
                                berrs[(size_t)j] = lerr;
                            }
                        } else {
                            std::string ep = m.ckpt_prefix + ".experts." + std::to_string(e);
                            if (!st.read_named_raw(ep + ".w1.weight",       dst,                                           eb.w1_packed, lerr) ||
                                !st.read_named_raw(ep + ".w1.weight_scale", dst + eb.w1_packed,                            eb.w1_scale,  lerr) ||
                                !st.read_named_raw(ep + ".w2.weight",       dst + eb.w1_packed + eb.w1_scale,              eb.w2_packed, lerr) ||
                                !st.read_named_raw(ep + ".w2.weight_scale", dst + eb.w1_packed + eb.w1_scale + eb.w2_packed, eb.w2_scale, lerr)) {
                                berrs[(size_t)j] = lerr;
                            }
                        }
                    });
                }
                for (auto& th : bths) th.join();
                for (const auto& be : berrs) if (!be.empty()) { err = be; return false; }
                NC_CUDA_CHECK(cudaMemcpy(m.peer_slot_base(s0, eb), stage.data(),
                                         (size_t)cnt * eb.total(), cudaMemcpyHostToDevice));
            }
            cudaSetDevice(g.dev_id);
        }
        return true;
    }

    void run_dsa_mixer(GpuCtx& g, const DsaWeights& d, DsaCache& c, const NcConfig& cfg,
                       const __nv_bfloat16* x_in, __nv_bfloat16* x_out, int pos_start, int T,bool kv_only=false) {
        auto live=capturing_step ? g.live_pos : nullptr;
        const int q_dim     = cfg.n_heads * cfg.head_dim;
        const int kv_dim    = cfg.n_kv_heads * cfg.head_dim;
        const int idx_k_dim = cfg.dsa_head_dim;
        const int idx_w_dim = cfg.dsa_n_heads;

        const __nv_bfloat16* p_q  = g.d_dsa_q;
        const __nv_bfloat16* p_k  = g.d_dsa_k;
        const __nv_bfloat16* p_v  = g.d_dsa_v;
        const __nv_bfloat16* p_ik = g.d_idx_k;
        const __nv_bfloat16* p_iw = g.d_idx_w;

        if (d.has_fused_in) {
            nc_linear(g.cublas, x_in, g.prepared(d.w_fused_in,GpuCtx::Slot::Attn,T), g.d_dsa_fused, T, g.d_fp8_deq, g.stream);
            if (T == 1) {
                p_q  = g.d_dsa_fused;
                p_k  = p_q  + q_dim;
                p_v  = p_k  + kv_dim;
                p_ik = p_v  + kv_dim;
                p_iw = p_ik + idx_k_dim;
            } else {
                nc_split_5_bf16(g.d_dsa_fused,
                                g.d_dsa_q, q_dim, g.d_dsa_k, kv_dim, g.d_dsa_v, kv_dim,
                                g.d_idx_k, idx_k_dim, g.d_idx_w, idx_w_dim, T, g.stream);
            }
        } else {
            nc_linear(g.cublas, x_in, d.wq, g.d_dsa_q, T, g.d_fp8_deq, g.stream);
            nc_linear(g.cublas, x_in, d.wk, g.d_dsa_k, T, g.d_fp8_deq, g.stream);
            nc_linear(g.cublas, x_in, d.wv, g.d_dsa_v, T, g.d_fp8_deq, g.stream);
            nc_linear(g.cublas, x_in, d.idx_wk, g.d_idx_k, T, g.d_fp8_deq, g.stream);
        }

        nc_kv_cache_append(p_k, p_v, c.k_cache, c.v_cache, pos_start, T, cfg.head_dim, g.stream, live);
        nc_layernorm_bf16(p_ik, d.idx_k_norm_w, d.idx_k_norm_b, g.d_idx_kn, T, idx_k_dim, cfg.dsa_norm_eps, g.stream);
        nc_idx_k_cache_append(g.d_idx_kn, c.idx_k_cache, pos_start, T, idx_k_dim, g.stream, live);
        if(kv_only)return;

        const int32_t* sparse_ptr = nullptr;
        if (pos_start + T > cfg.dsa_topk) {
            nc_layernorm_bf16(x_in, d.idx_q_norm_w, d.idx_q_norm_b, g.d_idx_qin, T, cfg.dim, cfg.dsa_norm_eps, g.stream);
            nc_linear(g.cublas, g.d_idx_qin, d.idx_wq_b, g.d_idx_q, T, g.d_fp8_deq, g.stream);
            if (!d.has_fused_in) {
                nc_linear(g.cublas, x_in, d.idx_w_proj, g.d_idx_w, T, g.d_fp8_deq, g.stream);
            }
            nc_dsa_indexer_topk(g.d_idx_q, p_iw, c.idx_k_cache,
                                g.d_idx_scores, g.d_idx_topk,
                                pos_start, T, cfg.dsa_n_heads, cfg.dsa_head_dim, cfg.dsa_topk, g.stream, live, capacity, stable);
            sparse_ptr = g.d_idx_topk;
        }

        if(rank>=0 || split_fast) {
            sm86::nc_mqa_fast_sm86(p_q,c.k_cache,c.v_cache,sparse_ptr,cfg.dsa_topk,
                g.d_dsa_o,g.d_attn_split_o,g.d_attn_split_ml,pos_start,T,cfg.n_heads,
                cfg.head_dim,g.stream,live,rank>=0?32:8,nullptr,false);
        } else if(stable && T<=4 && pos_start+1<128 && pos_start+T>=128) {
            for(int i=0;i<T;i++)
                nc_mqa_attention(p_q+i*q_dim,c.k_cache,c.v_cache,nullptr,cfg.dsa_topk,
                    g.d_dsa_o+i*q_dim,g.d_attn_split_o,g.d_attn_split_ml,
                    pos_start+i,1,cfg.n_heads,cfg.head_dim,g.stream);
        } else nc_mqa_attention(p_q, c.k_cache, c.v_cache, sparse_ptr, cfg.dsa_topk,
                         g.d_dsa_o, g.d_attn_split_o, g.d_attn_split_ml,
                         pos_start, T, cfg.n_heads, cfg.head_dim, g.stream, live);
        if(partial)nc_linear_f32(g.cublas,g.d_dsa_o,d.wo,partial,T,g.d_fp8_deq,g.stream);
        else nc_linear(g.cublas, g.d_dsa_o, d.wo, x_out, T, g.d_fp8_deq, g.stream);
    }

    void run_gdp_mixer(GpuCtx& g, const GdpWeights& w, GdpState& st, const NcConfig& cfg,
                       const __nv_bfloat16* x_in, __nv_bfloat16* x_out, int T) {
        const int dq = cfg.gdp_q_dim();
        const int dk = cfg.gdp_k_dim();
        const int dv = cfg.gdp_v_dim();
        const int dg = cfg.gdp_o_dim();
        const int dd = cfg.gdp_n_v_heads;
        const int db = cfg.gdp_n_v_heads * cfg.gdp_num_householder;

        const __nv_bfloat16* p_q = g.d_gdp_q;
        const __nv_bfloat16* p_k = g.d_gdp_k;
        const __nv_bfloat16* p_v = g.d_gdp_v;
        const __nv_bfloat16* p_g = g.d_gdp_gate;
        const __nv_bfloat16* p_d = g.d_gdp_decay;
        const __nv_bfloat16* p_b = g.d_gdp_beta;

        if (w.has_fused_in) {
            nc_linear(g.cublas, x_in, g.prepared(w.w_fused_in,GpuCtx::Slot::Attn,T), g.d_gdp_fused, T, g.d_fp8_deq, g.stream);
            if (T == 1) {
                p_q = g.d_gdp_fused;
                p_k = p_q + dq;
                p_v = p_k + dk;
                p_g = p_v + dv;
                p_d = p_g + dg;
                p_b = p_d + dd;
            } else {
                nc_split_6_bf16(g.d_gdp_fused,
                                g.d_gdp_q, dq, g.d_gdp_k, dk, g.d_gdp_v, dv,
                                g.d_gdp_gate, dg, g.d_gdp_decay, dd, g.d_gdp_beta, db, T, g.stream);
            }
        } else {
            nc_linear(g.cublas, x_in, w.wq, g.d_gdp_q, T, g.d_fp8_deq, g.stream);
            nc_linear(g.cublas, x_in, w.wk, g.d_gdp_k, T, g.d_fp8_deq, g.stream);
            nc_linear(g.cublas, x_in, w.wv, g.d_gdp_v, T, g.d_fp8_deq, g.stream);
            nc_linear(g.cublas, x_in, w.wo_gate, g.d_gdp_gate, T, g.d_fp8_deq, g.stream);
            nc_linear(g.cublas, x_in, w.w_decay, g.d_gdp_decay, T, g.d_fp8_deq, g.stream);
            nc_linear(g.cublas, x_in, w.w_beta, g.d_gdp_beta, T, g.d_fp8_deq, g.stream);
        }

        const bool rec = record_gdp_hist && (T <= 6) && (st.ssm_hist != nullptr);
        if(rank>=0 || split_fast) {
            sm86::nc_gdp_conv_sm86(
                {p_q,g.d_gdp_q_c,st.q_conv,w.q_conv1d,rec?st.q_conv_hist:nullptr},
                {p_k,g.d_gdp_k_c,st.k_conv,w.k_conv1d,rec?st.k_conv_hist:nullptr},
                {p_v,g.d_gdp_v_c,st.v_conv,w.v_conv1d,rec?st.v_conv_hist:nullptr},T,dd,g.stream);
            sm86::gdp::Args args{g.d_gdp_q_c,g.d_gdp_k_c,g.d_gdp_v_c,p_d,p_b,w.A_log,w.dt_bias,
                st.ssm,g.d_gdp_o,T,dd,cfg.gdp_decay_lower_bound,rec?st.ssm_hist:nullptr,
                p_g,w.o_norm,g.d_gdp_onorm,cfg.norm_eps,g.slot(GpuCtx::Slot::Gdp,T)};
            if(T>=64 && g.wy_blocks && !rec){
                if(sm86::nc_gdp_wy_sm86(args,g.wy_blocks,g.wy_handle,g.stream)!=CUBLAS_STATUS_SUCCESS)
                    throw std::runtime_error("GDP WY GEMM failed");
            } else sm86::nc_gdp_decode_sm86(args,g.stream);
            if(split_fast) nc_linear(g.cublas,g.d_gdp_onorm,w.wo,x_out,T,g.d_fp8_deq,g.stream);
            else nc_linear_f32(g.cublas,g.d_gdp_onorm,g.prepared(w.wo,GpuCtx::Slot::Gdp,T),partial,T,g.d_fp8_deq,g.stream);
            return;
        }
        nc_gdp_conv1d_silu(p_q, g.d_gdp_q_c, st.q_conv, w.q_conv1d, T, dq, g.stream, rec ? st.q_conv_hist : nullptr);
        nc_gdp_conv1d_silu(p_k, g.d_gdp_k_c, st.k_conv, w.k_conv1d, T, dk, g.stream, rec ? st.k_conv_hist : nullptr);
        nc_gdp_conv1d_silu(p_v, g.d_gdp_v_c, st.v_conv, w.v_conv1d, T, dv, g.stream, rec ? st.v_conv_hist : nullptr);

        NcGdpGate gate{p_g,w.o_norm,g.d_gdp_onorm,rank>=0&&T<=6?gate_counts:nullptr,cfg.norm_eps};
        nc_gdp_recurrence(g.d_gdp_q_c, g.d_gdp_k_c, g.d_gdp_v_c,
                          p_d, p_b,
                          w.A_log, w.dt_bias, st.ssm, g.d_gdp_o,
                          T, cfg.gdp_n_v_heads, cfg.gdp_qk_head_dim, cfg.gdp_v_head_dim,
                          cfg.gdp_num_householder, cfg.gdp_decay_lower_bound, g.stream, rec ? st.ssm_hist : nullptr,gate);

        if(!gate.counters)nc_gdp_o_norm_gated(g.d_gdp_o, p_g, w.o_norm, g.d_gdp_onorm,
                            T, cfg.gdp_n_v_heads, cfg.gdp_v_head_dim, cfg.norm_eps, g.stream);

        if(partial)nc_linear_f32(g.cublas,g.d_gdp_onorm,w.wo,partial,T,g.d_fp8_deq,g.stream);
        else nc_linear(g.cublas, g.d_gdp_onorm, w.wo, x_out, T, g.d_fp8_deq, g.stream);
    }

    // The next router D2H sync on this GPU fences reuse of the pinned map.
    void publish(GpuCtx& g, MoeLayerWeights& m) {
        std::copy_n(m.expert_to_slot.data(),512,g.h_cache_map);
        live::check(cudaMemcpyAsync(m.device_map,g.h_cache_map,512*sizeof(int),
                                    cudaMemcpyHostToDevice,g.stream));
    }

    void staged(GpuCtx& g, MoeLayerWeights& m, const NcConfig& cfg, int T, NcStats& stats,
                bool changed){
        using namespace sm86::mx;
        int counts[512]={};
        std::vector<int> cold;
        for(int i=0;i<T*10;i++){
            int e=g.h_topk_ids[i];
            if(++counts[e]==1 && m.expert_to_slot[e]<0)cold.push_back(e);
            if(m.expert_to_slot[e]<0)--stats.vram_expert_hits;
        }
        // Queue hottest misses first. Only displace a less frequent expert.
        std::vector<int> victims;
        if(cache_warm && m.adaptive){
            victims=m.slot_to_expert;
            m.adaptive->rank(cold,victims);
        } else if(stage_warm){
            victims=m.slot_to_expert;
            std::stable_sort(cold.begin(),cold.end(),[&](int a,int b){return counts[a]>counts[b];});
            std::stable_sort(victims.begin(),victims.end(),[&](int a,int b){return counts[a]<counts[b];});
        }
        Pool pool{m.d_expert_pool,eb.total(),eb.w1_packed,
                  eb.w1_packed+eb.w1_scale,eb.w1_packed+eb.w1_scale+eb.w2_packed};
        auto launch=[&](const SlabMap& map){
            slab(g.d_latent_in,pool,g.d_topk_ids,g.d_topk_wts,g.mx_work,T,
                 cfg.expert_hidden_dim,g.stream,map,cfg.clamp_scale);
        };
        SlabMap resident;
        std::copy_n(m.expert_to_slot.data(),512,resident.slot);
        if(m.vram_slots)launch(resident);
        const int batch=g.slab_size;
        for(int i=0;i<int(cold.size());i+=batch){
            int b=i/batch%2, n=std::min(batch,int(cold.size())-i);
            cudaStreamWaitEvent(g.copy_stream,g.used[b],0);
            SlabMap map;
            std::fill_n(map.slot,512,short(-1));
            for(int j=0;j<n;j++){
                int e=cold[i+j];
                map.slot[e]=j;
                cudaMemcpyAsync(g.slab[b]+j*eb.total(),m.host_w1_p(e),eb.total(),
                                cudaMemcpyHostToDevice,g.copy_stream);
            }
            cudaEventRecord(g.ready[b],g.copy_stream);
            cudaStreamWaitEvent(g.stream,g.ready[b],0);
            pool.data=g.slab[b];
            launch(map);
            for(int j=0;j<n && i+j<(cache_warm?cache_warm:stage_warm) && i+j<int(victims.size());j++){
                int old=victims[i+j], e=cold[i+j];
                if(cache_warm ? m.adaptive->warm_score(e)<=m.adaptive->warm_score(old)+1
                              : counts[e]<=counts[old]) break;
                int slot=m.expert_to_slot[old];
                live::warm(m.gpu_slot_base(slot,eb),g.slab[b]+j*eb.total(),eb.total(),g.stream,
                           old,e,m.expert_to_slot,m.slot_to_expert);
                changed=true;
                stats.lru_promotions++;
                stats.cache_d2d++;
            }
            cudaEventRecord(g.used[b],g.stream);
        }
        if(changed)publish(g,m);
        // Every original slot has been written exactly once across all the slabs.
        reduce<<<dim3(6,T),128,0,g.stream>>>(g.mx_work.partial,g.d_latent_accum);
    }

    struct MoeDispatchPlan {
        int target = -1;
        int committed_pf_expert = -1;
        int layer_pipe_mode = 0;
        int n_gpu_tasks = 0;
        int n_gpu_groups = 0;
        int n_peer_tasks = 0;
        int n_peer_groups = 0;
        uint32_t peer_wait_seq = 0;
        bool use_grouped_gpu = false;
        bool cpu_async_started = false;
        std::vector<CpuExpertGroup> cpu_groups;
        std::vector<int> promote_candidates;
    };

    static inline uint16_t host_f32_to_bf16(float x) noexcept {
        uint32_t u;
        std::memcpy(&u, &x, sizeof(float));
        uint32_t lsb = (u >> 16) & 1u;
        u += 0x7FFFu + lsb;
        return static_cast<uint16_t>(u >> 16);
    }


    // ---- Specter Phase 1 (Pre-Sync GPU Enqueue): poll completed H2D, run router + publish + route_ev + split_hot ----
    // Zero cudaStreamSynchronize here! Caller immediately enqueues mixer + shared on g.stream before waiting on route_ev.
    void specter_enqueue_moe(GpuCtx& g, MoeLayerWeights& m, const NcConfig& cfg,
                             const __nv_bfloat16* shortcut_in, int T,
                             NcStats& stats, MoeDispatchPlan& plan) {
        const int E = cfg.num_experts;
        const int K = cfg.num_experts_per_tok;
        const bool use_extra = arena.decoding && m.borrowed;

        // Safe to poll & publish before router/split_hot: layer m has zero active GPU readers on entry.
        auto* policy = m.adaptive.get();
        if (policy) {
            int pf_e = -1;
            if (policy->sp_poll(m.promo_ev, m.expert_to_slot, m.slot_to_expert, pf_e)) {
                ++stats.lru_promotions;
                ++stats.cache_commits;
                plan.committed_pf_expert = pf_e;
                publish(g, m);
            }
        }

        nc_linear_f32(g.cublas, shortcut_in, m.gate, g.d_router_logits, T, g.d_fp8_deq, g.stream);
        nc_moe_router_topk(g.d_router_logits, m.router_biases, g.d_topk_ids, g.d_topk_wts,
                           T, E, K, cfg.routed_scale, cfg.router_bias_in_score_space, g.stream);
        nc_linear(g.cublas, shortcut_in, m.down_proj, g.d_latent_in, T, g.d_fp8_deq, g.stream);

        const int* active_map = use_extra ? m.decode_map : m.device_map;
        // Map is already finalized above before ahead::publish, so single all-hot rows can ALWAYS skip latent D2H!
        sm86::ahead::publish<<<T, 256, 0, g.stream>>>(
            g.route_device, g.d_topk_ids, g.d_topk_wts, g.d_latent_in,
            active_map, plan.target >= 0 ? g.d_task_tok : nullptr, g.d_task_wt);
        int lmode = (specter_pipe_mode >= 0) ? specter_pipe_mode
                  : (policy ? 2 : 0);
        plan.layer_pipe_mode = lmode;
        if (lmode == 0) {
            live::check(cudaStreamSynchronize(g.stream));
            return;
        }
        live::check(cudaEventRecord(g.route_ev, g.stream));
        specter_launch_hot(g, m, cfg, T);
    }

    void specter_launch_hot(GpuCtx& g, MoeLayerWeights& m, const NcConfig& cfg, int T) {
        const bool use_extra = arena.decoding && m.borrowed;
        const int* active_map = use_extra ? m.decode_map : m.device_map;
        sm86::mx::Pool pool{m.d_expert_pool, eb.total(), eb.w1_packed,
            eb.w1_packed + eb.w1_scale, eb.w1_packed + eb.w1_scale + eb.w2_packed};
        if (use_extra) pool.borrowed = m.borrowed;
        if (profile_split && T <= 4) cudaEventRecord(g.hot_start, g.stream);
        sm86::mx::split_hot(g.d_latent_in, pool, g.d_topk_ids, g.d_topk_wts, g.mx_work,
            g.d_latent_accum, T, cfg.expert_hidden_dim, g.stream, active_map, cfg.clamp_scale);
        if (profile_split && T <= 4) cudaEventRecord(g.hot_end, g.stream);
    }

    // ---- Specter Phase 2 (Event Wait + CPU Cold Dispatch + Lookahead JIT Prefetch): GPU is already running split_hot+mixer+shared! ----
    void specter_dispatch_cpu_and_prefetch(GpuCtx& g, MoeLayerWeights& m, const NcConfig& cfg,
                                           int T, NcStats& stats, MoeDispatchPlan& plan,
                                           MoeLayerWeights* future_moe) {
        const int L = cfg.expert_latent_dim;
        const int K = cfg.num_experts_per_tok;
        const bool use_extra = arena.decoding && m.borrowed;
        const auto& slots = use_extra ? m.decode_slots : m.expert_to_slot;

        // Wait ONLY for ahead::publish event (NOT g.stream, which is busy running split_hot + mixer + shared!)
        if (plan.layer_pipe_mode != 0) live::check(cudaEventSynchronize(g.route_ev));
        std::copy_n(g.route_host->id, T * K, g.h_topk_ids);
        std::copy_n(g.route_host->weight, T * K, g.h_topk_wts);

        stats.total_expert_lookups += T * K;
        stats.vram_expert_hits += T * K;

        auto* policy = m.adaptive.get();
        if (policy && cache_budget) {
            policy->sp_observe(g.h_topk_ids, T * K, T, m.expert_to_slot);
        }
        if (trace.is_open()) {
            trace << m.ckpt_prefix << " " << T;
            for (int i = 0; i < T * K; ++i) trace << " " << g.h_topk_ids[i];
            trace << "\n";
        }

        int active[512], active_rc[512], count = 0;
        bool jit_hit = false;
        for (int i = 0; i < T * K; ++i) {
            int e = g.h_topk_ids[i];
            if (plan.committed_pf_expert >= 0 && e == plan.committed_pf_expert) jit_hit = true;
            if (slots[e] < 0) {
                if (cpu_buckets[e].empty()) active[count++] = e;
                cpu_buckets[e].push_back({i / K, g.h_topk_wts[i]});
                --stats.vram_expert_hits;
                ++stats.cpu_expert_misses;
            }
        }
        if (jit_hit) ++stats.specter_jit_hits;

        if (count) {
            std::sort(active, active + count);
            plan.cpu_groups.reserve(count);
            for (int h = 0; h < count; ++h) {
                int e = active[h];
                auto& b = cpu_buckets[e];
                active_rc[h] = (int)b.size();
                for (size_t i = 0; i < b.size(); i += 8) {
                    CpuExpertGroup cg;
                    cg.w1_packed = m.host_w1_p(e); cg.w1_scale = m.host_w1_s(e);
                    cg.w2_packed = m.host_w2_p(e); cg.w2_scale = m.host_w2_s(e);
                    cg.count = (int)std::min<size_t>(8, b.size() - i);
                    for (int j = 0; j < cg.count; ++j) {
                        cg.token_idx[j] = b[i + j].first;
                        cg.weight[j] = b[i + j].second;
                    }
                    plan.cpu_groups.push_back(cg);
                }
                b.clear();
            }
            stats.cpu_groups += plan.cpu_groups.size();
            std::memset(g.h_latent_cpu, 0, (size_t)T * L * sizeof(float));
            cpu_pool->start_groups_async(plan.cpu_groups.data(), (int)plan.cpu_groups.size(),
                g.route_host->latent, g.h_latent_cpu, T, L, cfg.expert_hidden_dim, cfg.clamp_scale);
            plan.cpu_async_started = true;
        }

        if (specter_defer_mode) {
            // Zero-contention Draft-Phase Scheduler: collect highest-ROI cold expert per layer during trunk verify,
            // then flush top-K over USB4 during the idle lm_head + MTP draft window (zero collision with 28 MoE layers!).
            if (count > 0 && policy && cache_budget && policy->pending < 0) {
                int cand = policy->sp_choose_reactive(active, active_rc, count, m.slot_to_expert);
                if (cand >= 0) {
                    int rc = 1;
                    for (int h = 0; h < count; ++h) if (active[h] == cand) { rc = active_rc[h]; break; }
                    uint32_t cold_bonus = policy->sp_is_cold_regime() ? 1000u : 0u;
                    uint32_t pri = cold_bonus + uint32_t(rc) * 100u + policy->sp_score[cand];
                    deferred_admits.push_back({&m, cand, pri, false});
                }
            }
        } else {
            // Inline Specter Lookahead JIT Prefetch + Reactive fallback
            bool submitted_pf = false;
            if (future_moe && future_moe->adaptive && cache_budget && plan.target >= 0) {
                auto* fpol = future_moe->adaptive.get();
                fpol->sp_mark_elb(g.route_host->predicted, T * K);
                const bool cold = fpol->sp_is_cold_regime();
                int eff_cap = cache_budget;
                int eff_inflight = cold ? specter_inflight : 1;
                int vic = -1;
                int cand = fpol->sp_choose_prefetch(
                    g.route_host->predicted, g.route_host->score, T * K,
                    future_moe->expert_to_slot, future_moe->slot_to_expert, vic);
                if (cand >= 0 && vic >= 0) {
                    if (specter_step_h2d < eff_cap && can_submit_h2d(g, eff_inflight)) {
                        fpol->submit(cand, future_moe->gpu_slot_base(fpol->spare, eb),
                                     future_moe->host_w1_p(cand), eb.total(),
                                     g.copy_stream, future_moe->promo_ev);
                        fpol->pending_prefetch = true;
                        mark_h2d_submitted(g);
                        ++specter_step_h2d;
                        ++stats.cache_submits;
                        ++stats.specter_prefetches;
                        submitted_pf = true;
                    } else {
                        ++stats.specter_usb4_throttled;
                    }
                }
            }
            if (!submitted_pf && count > 0 && policy && cache_budget && policy->pending < 0) {
                const bool cold = policy->sp_is_cold_regime();
                int eff_cap = cache_budget;
                int eff_inflight = cold ? specter_inflight : 1;
                int cand = policy->sp_choose_reactive(active, active_rc, count, m.slot_to_expert);
                if (cand >= 0) {
                    if (specter_step_h2d < eff_cap && can_submit_h2d(g, eff_inflight)) {
                        policy->submit(cand, m.gpu_slot_base(policy->spare, eb),
                                       m.host_w1_p(cand), eb.total(),
                                       g.copy_stream, m.promo_ev);
                        policy->pending_prefetch = false;
                        mark_h2d_submitted(g);
                        ++specter_step_h2d;
                        ++stats.cache_submits;
                    } else {
                        ++stats.specter_usb4_throttled;
                    }
                }
            }
        }
        if (plan.layer_pipe_mode == 0) specter_launch_hot(g, m, cfg, T);
    }

    // ---- Specter Phase 3 (Join CPU + Finish Routed Output): shared_w1/w2 already enqueued! ----
    void specter_finish_moe(GpuCtx& g, MoeLayerWeights& m, const NcConfig& cfg,
                            __nv_bfloat16* routed_out, int T,
                            NcStats& stats, MoeDispatchPlan& plan) {
        const int L = cfg.expert_latent_dim;
        if (profile_split && T <= 4) {
            float ms = 0;
            cudaEventSynchronize(g.hot_end);
            cudaEventElapsedTime(&ms, g.hot_start, g.hot_end);
            stats.hot_ms += ms;
        }
        if (!plan.cpu_groups.empty()) {
            auto start = profile_split ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            if (plan.cpu_async_started) {
                cpu_pool->wait_groups_async();
                plan.cpu_async_started = false;
            }
            if (profile_split) {
                double dt = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
                stats.wait_ms += dt;
                if (&m == &mtp.moe) stats.draft_wait_ms += dt;
            }
            cudaMemcpyAsync(g.d_latent_cpu_in, g.h_latent_cpu, (size_t)T * L * sizeof(float),
                            cudaMemcpyHostToDevice, g.stream);
            nc_add_f32(g.d_latent_accum, g.d_latent_cpu_in, (int64_t)T * L, g.stream);
        }
        nc_rmsnorm_f32_to_bf16(g.d_latent_accum, m.latent_norm, g.d_latent_normed, T, L, cfg.norm_eps, g.stream);
        nc_linear(g.cublas, g.d_latent_normed, m.up_proj, routed_out, T, g.d_fp8_deq, g.stream);
    }

    void begin_moe_routed(GpuCtx& g, MoeLayerWeights& m, const NcConfig& cfg,
                          const __nv_bfloat16* shortcut_in, int T,
                          bool overlap_cpu, int promote_thresh, NcStats& stats,
                          MoeDispatchPlan& plan) {
        const int L = cfg.expert_latent_dim;
        const int E = cfg.num_experts;
        const int K = cfg.num_experts_per_tok;

        // Commit completed async copy_stream LRU promotion (non-blocking poll, zero g.stream stall!)
        if (m.promo_in_flight && m.promo_ev != nullptr && cudaEventQuery(m.promo_ev) == cudaSuccess) {
            m.expert_to_slot[(size_t)m.promo_cand] = m.promo_slot;
            m.slot_to_expert[(size_t)m.promo_slot] = m.promo_cand;
            m.slot_last_use[(size_t)m.promo_slot]  = ++m.lru_clock;
            m.promo_in_flight = false;
            m.promo_cand = -1;
            m.promo_slot = -1;
        }

        nc_linear_f32(g.cublas, shortcut_in, m.gate, g.d_router_logits, T, g.d_fp8_deq, g.stream);
        nc_moe_router_topk(g.d_router_logits, m.router_biases, g.d_topk_ids, g.d_topk_wts,
                           T, E, K, cfg.routed_scale, cfg.router_bias_in_score_space, g.stream);
        nc_linear(g.cublas, shortcut_in, m.down_proj, g.d_latent_in, T, g.d_fp8_deq, g.stream);
        if(split_fast){
            // Cold and hot rows reduce independently, both in fixed order.
            // An all-resident layer always keeps identity slot order.
            stats.total_expert_lookups+=T*K;
            stats.vram_expert_hits+=T*K;
            const bool use_extra=arena.decoding && m.borrowed;
            const auto& slots=use_extra ? m.decode_slots : m.expert_to_slot;
            const bool packed=g.route_device && T<=4;
            if(m.device_map){
                if(packed){
                    // An admission can evict a current hit at the fence.
                    // Never elide that row's latent while a swap is pending.
                    const int* active_map=use_extra?m.decode_map:m.device_map;
                    bool skip_hot=early_cpu && (!m.adaptive || m.adaptive->pending<0);
                    sm86::ahead::publish<<<T,256,0,g.stream>>>(g.route_device,g.d_topk_ids,
                        g.d_topk_wts,g.d_latent_in,skip_hot?active_map:nullptr,
                        plan.target>=0?g.d_task_tok:nullptr,g.d_task_wt);
                }else{
                    cudaMemcpyAsync(g.h_topk_ids,g.d_topk_ids,T*K*sizeof(int),cudaMemcpyDeviceToHost,g.stream);
                    cudaMemcpyAsync(g.h_topk_wts,g.d_topk_wts,T*K*sizeof(float),cudaMemcpyDeviceToHost,g.stream);
                }
                live::check(cudaStreamSynchronize(g.stream));
                if(packed){
                    std::copy_n(g.route_host->id,T*K,g.h_topk_ids);
                    std::copy_n(g.route_host->weight,T*K,g.h_topk_wts);
                }
                auto* policy=m.adaptive.get();
                bool changed=false;
                if(policy){
                    if(policy->poll(m.promo_ev,m.expert_to_slot,m.slot_to_expert)){
                        changed=true;
                        ++stats.lru_promotions;
                        ++stats.cache_commits;
                    }
                    if (specter && prefill && cache_budget && (!stage_min || T < stage_min)) {
                        int pre_cand = policy->sp_observe_prefill(g.h_topk_ids, T*K, m.expert_to_slot, m.slot_to_expert);
                        if (pre_cand >= 0 && can_submit_h2d(g, specter_inflight)) {
                            policy->submit(pre_cand, m.gpu_slot_base(policy->spare, eb),
                                           m.host_w1_p(pre_cand), eb.total(), g.copy_stream, m.promo_ev);
                            policy->pending_prefetch = true;
                            mark_h2d_submitted(g);
                            ++stats.cache_submits;
                            ++stats.specter_prefetches;
                        }
                    } else if(prefill ? cache_warm : cache_budget)
                        policy->observe(g.h_topk_ids,T*K,T,prefill);
                }
                if(trace.is_open()){
                    trace<<m.ckpt_prefix<<" "<<T;
                    for(int i=0;i<T*K;i++)trace<<" "<<g.h_topk_ids[i];
                    trace<<'\n';
                }
                if(stage_min && T>=stage_min){
                    // Slab kernels take their map by value. Coalesce any
                    // just-completed async admission and staged swaps into
                    // one pinned upload, never two writes per router fence.
                    staged(g,m,cfg,T,stats,changed);
                    return;
                }
                if(changed)publish(g,m);
                // Only touch the buckets actually needed by a small window.
                int active[512], count=0;
                for(int i=0;i<T*K;i++){
                    int e=g.h_topk_ids[i];
                    if(slots[e]<0){
                        if(cpu_buckets[e].empty())active[count++]=e;
                        cpu_buckets[e].push_back({i/K,g.h_topk_wts[i]});
                        --stats.vram_expert_hits;
                        ++stats.cpu_expert_misses;
                    }
                }
                bool admit=policy && !prefill && cache_budget && admissions.eligible();
                if(count){
                    if(!packed){
                        nc_bf16_to_f32(g.d_latent_in,g.d_latent_in_f32,T*L,g.stream);
                        cudaMemcpyAsync(g.h_latent_in,g.d_latent_in_f32,T*L*sizeof(float),cudaMemcpyDeviceToHost,g.stream);
                    }
                    std::sort(active,active+count);
                    plan.cpu_groups.reserve(count);
                    for(int h=0;h<count;h++){
                        int e=active[h];
                        auto& b=cpu_buckets[e];
                        for(size_t i=0;i<b.size();i+=8){
                            CpuExpertGroup cg;
                            cg.w1_packed=m.host_w1_p(e); cg.w1_scale=m.host_w1_s(e);
                            cg.w2_packed=m.host_w2_p(e); cg.w2_scale=m.host_w2_s(e);
                            cg.count=std::min<size_t>(8,b.size()-i);
                            for(int j=0;j<cg.count;j++){
                                cg.token_idx[j]=b[i+j].first;
                                cg.weight[j]=b[i+j].second;
                            }
                            plan.cpu_groups.push_back(cg);
                        }
                        b.clear();
                    }
                    stats.cpu_groups+=plan.cpu_groups.size();
                    if(!packed)live::check(cudaStreamSynchronize(g.stream));
                    std::memset(g.h_latent_cpu,0,T*L*sizeof(float));
                    if(overlap_cpu){
                        cpu_pool->start_groups_async(plan.cpu_groups.data(),plan.cpu_groups.size(),
                            packed?g.route_host->latent:g.h_latent_in,g.h_latent_cpu,T,L,
                            cfg.expert_hidden_dim,cfg.clamp_scale);
                        plan.cpu_async_started=true;
                    }else if(packed){
                        std::copy_n(g.route_host->latent,T*L,g.h_latent_in);
                    }
                    if(admit){
                        int e=policy->choose(active,count);
                        if(e>=0 && policy->victim(m.slot_to_expert,e)>=0){
                            policy->submit(e,m.gpu_slot_base(policy->spare,eb),m.host_w1_p(e),
                                           eb.total(),g.copy_stream,m.promo_ev);
                            --admissions.left;
                            ++stats.cache_submits;
                        }
                    }
                }
            }
            sm86::mx::Pool pool{m.d_expert_pool,eb.total(),eb.w1_packed,
                eb.w1_packed+eb.w1_scale,eb.w1_packed+eb.w1_scale+eb.w2_packed};
            if(use_extra)pool.borrowed=m.borrowed;
            if(profile_split && T<=4)cudaEventRecord(g.hot_start,g.stream);
            if(!m.device_map)
                sm86::nc_mxfp4_tc_sm86(g.d_latent_in,pool,g.d_topk_ids,g.d_topk_wts,g.mx_work,
                    g.d_latent_accum,T,cfg.expert_hidden_dim,g.stream,
                    mx_q8 && T<=4 ? sm86::mx::Path::Q8 : sm86::mx::Path::Fast,cfg.clamp_scale);
            else
                sm86::mx::split_hot(g.d_latent_in,pool,g.d_topk_ids,g.d_topk_wts,g.mx_work,
                    g.d_latent_accum,T,cfg.expert_hidden_dim,g.stream,use_extra?m.decode_map:m.device_map,cfg.clamp_scale);
            if(profile_split && T<=4)cudaEventRecord(g.hot_end,g.stream);
            return;
        }
        if (stable && m.vram_slots==E && T<=4) {
            // Official all-MXFP4 placement has slot == expert id. No host work list.
            prepare_tasks<<<(T*K+127)/128,128,0,g.stream>>>(m.d_expert_pool,eb.total(),
                eb.w1_packed,eb.w1_packed+eb.w1_scale,eb.w1_packed+eb.w1_scale+eb.w2_packed,
                g.d_topk_ids,K,T*K,g.d_w1_ptrs,g.d_s1_ptrs,g.d_w2_ptrs,g.d_s2_ptrs,g.d_task_tok);
            stats.total_expert_lookups+=T*K;
            stats.vram_expert_hits+=T*K;
            plan.n_gpu_tasks=T*K;
            return;
        }
        nc_bf16_to_f32(g.d_latent_in, g.d_latent_in_f32, (int64_t)T * L, g.stream);

        cudaMemcpyAsync(g.h_topk_ids, g.d_topk_ids, (size_t)T * K * sizeof(int32_t), cudaMemcpyDeviceToHost, g.stream);
        cudaMemcpyAsync(g.h_topk_wts, g.d_topk_wts, (size_t)T * K * sizeof(float), cudaMemcpyDeviceToHost, g.stream);
        cudaMemcpyAsync(g.h_latent_in, g.d_latent_in_f32, (size_t)T * L * sizeof(float), cudaMemcpyDeviceToHost, g.stream);
        cudaStreamSynchronize(g.stream);

        cudaMemsetAsync(g.d_latent_accum, 0, (size_t)T * L * sizeof(float), g.stream);

        plan.cpu_groups.clear();
        plan.promote_candidates.clear();
        plan.n_gpu_tasks = 0;
        plan.n_gpu_groups = 0;
        plan.n_peer_tasks = 0;
        plan.n_peer_groups = 0;
        plan.peer_wait_seq = 0;
        plan.use_grouped_gpu = (T > (stable ? 4 : 1));

        if (!plan.use_grouped_gpu) {
            int gcnt = 0;
            int pcnt = 0;
            for (int k = 0; k < T*K; ++k) {
                int e = g.h_topk_ids[k];
                float wt = g.h_topk_wts[k];
                stats.total_expert_lookups++;
                m.expert_hits[(size_t)e]++;
                int slot = m.expert_to_slot[(size_t)e];
                int pslot = (slot < 0 && peer.active() && !m.peer_expert_to_slot.empty()) ? m.peer_expert_to_slot[(size_t)e] : -1;
                if (slot >= 0) {
                    stats.vram_expert_hits++;
                    m.slot_last_use[(size_t)slot] = ++m.lru_clock;
                    g.h_w1_ptrs[gcnt] = m.gpu_w1_p(slot, eb);
                    g.h_s1_ptrs[gcnt] = m.gpu_w1_s(slot, eb);
                    g.h_w2_ptrs[gcnt] = m.gpu_w2_p(slot, eb);
                    g.h_s2_ptrs[gcnt] = m.gpu_w2_s(slot, eb);
                    g.h_task_tok[gcnt] = k/K;
                    g.h_task_wt[gcnt]  = wt;
                    ++gcnt;
                } else if (pslot >= 0) {
                    stats.peer_expert_hits++;
                    peer.h_w1_ptrs[pcnt] = m.peer_w1_p(pslot, eb);
                    peer.h_s1_ptrs[pcnt] = m.peer_w1_s(pslot, eb);
                    peer.h_w2_ptrs[pcnt] = m.peer_w2_p(pslot, eb);
                    peer.h_s2_ptrs[pcnt] = m.peer_w2_s(pslot, eb);
                    peer.h_task_tok[pcnt] = 0;
                    peer.h_task_wt[pcnt]  = wt;
                    ++pcnt;
                } else {
                    stats.cpu_expert_misses++;
                    CpuExpertGroup cg;
                    cg.fmt       = m.slices[(size_t)e].fmt;
                    cg.w1_packed = m.host_w1_p(e);
                    cg.w1_scale  = m.host_w1_s(e);
                    cg.w2_packed = m.host_w2_p(e);
                    cg.w2_scale  = m.host_w2_s(e);
                    cg.count     = 1;
                    cg.token_idx[0] = k/K;
                    cg.weight[0]    = wt;
                    plan.cpu_groups.push_back(cg);
                    if (promote_thresh > 0 && !m.pinned_mxfp4_no_host && m.vram_slots > 0 &&
                        m.slices[(size_t)e].fmt == ExpertFmt::MXFP4 &&
                        (int)m.expert_hits[(size_t)e] >= promote_thresh) {
                        plan.promote_candidates.push_back(e);
                    }
                }
            }
            plan.n_gpu_tasks = gcnt;
            plan.n_peer_tasks = pcnt;
            if (gcnt > 0) {
                cudaMemcpyAsync(g.d_w1_ptrs, g.h_w1_ptrs, (size_t)gcnt * sizeof(void*), cudaMemcpyHostToDevice, g.stream);
                cudaMemcpyAsync(g.d_s1_ptrs, g.h_s1_ptrs, (size_t)gcnt * sizeof(void*), cudaMemcpyHostToDevice, g.stream);
                cudaMemcpyAsync(g.d_w2_ptrs, g.h_w2_ptrs, (size_t)gcnt * sizeof(void*), cudaMemcpyHostToDevice, g.stream);
                cudaMemcpyAsync(g.d_s2_ptrs, g.h_s2_ptrs, (size_t)gcnt * sizeof(void*), cudaMemcpyHostToDevice, g.stream);
                cudaMemcpyAsync(g.d_task_tok, g.h_task_tok, (size_t)gcnt * sizeof(int32_t), cudaMemcpyHostToDevice, g.stream);
                cudaMemcpyAsync(g.d_task_wt, g.h_task_wt, (size_t)gcnt * sizeof(float), cudaMemcpyHostToDevice, g.stream);
            }
        } else {
            // Prefill T>1: bucket GPU0, Peer GPU, and CPU tokens by expert ID
            for (int e = 0; e < E; ++e) {
                gpu_buckets[(size_t)e].clear();
                if (peer.active()) peer_buckets[(size_t)e].clear();
                cpu_buckets[(size_t)e].clear();
            }
            for (int t = 0; t < T; ++t) {
                for (int k = 0; k < K; ++k) {
                    int e = g.h_topk_ids[t * K + k];
                    float wt = g.h_topk_wts[t * K + k];
                    stats.total_expert_lookups++;
                    int slot = m.expert_to_slot[(size_t)e];
                    int pslot = (slot < 0 && peer.active() && !m.peer_expert_to_slot.empty()) ? m.peer_expert_to_slot[(size_t)e] : -1;
                    if (slot >= 0) {
                        stats.vram_expert_hits++;
                        m.slot_last_use[(size_t)slot] = ++m.lru_clock;
                        gpu_buckets[(size_t)e].push_back({t, wt});
                    } else if (pslot >= 0) {
                        stats.peer_expert_hits++;
                        peer_buckets[(size_t)e].push_back({t, wt});
                    } else {
                        stats.cpu_expert_misses++;
                        cpu_buckets[(size_t)e].push_back({t, wt});
                        if (T <= 4 && promote_thresh > 0 && !m.pinned_mxfp4_no_host && m.vram_slots > 0 &&
                            m.slices[(size_t)e].fmt == ExpertFmt::MXFP4) {
                            m.expert_hits[(size_t)e]++;
                            if ((int)m.expert_hits[(size_t)e] >= promote_thresh) plan.promote_candidates.push_back(e);
                        }
                    }
                }
            }
            const size_t max_gpu_g = (cfg.expert_latent_dim > 1024) ? 4 : 8;
            int tok_off = 0, grp_cnt = 0;
            int p_tok_off = 0, p_grp_cnt = 0;
            for (int e = 0; e < E; ++e) {
                const auto& gb = gpu_buckets[(size_t)e];
                if (!gb.empty()) {
                    int slot = m.expert_to_slot[(size_t)e];
                    for (size_t i = 0; i < gb.size(); i += max_gpu_g) {
                        int c = (int)std::min<size_t>(max_gpu_g, gb.size() - i);
                        GpuExpertGroup grp;
                        grp.w1_packed  = m.gpu_w1_p(slot, eb);
                        grp.w1_scale   = m.gpu_w1_s(slot, eb);
                        grp.w2_packed  = m.gpu_w2_p(slot, eb);
                        grp.w2_scale   = m.gpu_w2_s(slot, eb);
                        grp.tok_offset = tok_off;
                        grp.count      = c;
                        g.h_groups[grp_cnt++] = grp;
                        for (int j = 0; j < c; ++j) {
                            g.h_task_tok[tok_off + j] = gb[i + j].first;
                            g.h_task_wt[tok_off + j]  = gb[i + j].second;
                        }
                        tok_off += c;
                    }
                }
                if (peer.active()) {
                    const auto& pb = peer_buckets[(size_t)e];
                    if (!pb.empty()) {
                        int pslot = m.peer_expert_to_slot[(size_t)e];
                        for (size_t i = 0; i < pb.size(); i += max_gpu_g) {
                            int c = (int)std::min<size_t>(max_gpu_g, pb.size() - i);
                            GpuExpertGroup grp;
                            grp.w1_packed  = m.peer_w1_p(pslot, eb);
                            grp.w1_scale   = m.peer_w1_s(pslot, eb);
                            grp.w2_packed  = m.peer_w2_p(pslot, eb);
                            grp.w2_scale   = m.peer_w2_s(pslot, eb);
                            grp.tok_offset = p_tok_off;
                            grp.count      = c;
                            peer.h_groups[p_grp_cnt++] = grp;
                            for (int j = 0; j < c; ++j) {
                                peer.h_task_tok[p_tok_off + j] = pb[i + j].first;
                                peer.h_task_wt[p_tok_off + j]  = pb[i + j].second;
                            }
                            p_tok_off += c;
                        }
                    }
                }
                const auto& cb = cpu_buckets[(size_t)e];
                if (!cb.empty()) {
                    for (size_t i = 0; i < cb.size(); i += 8) {
                        int c = (int)std::min<size_t>(8, cb.size() - i);
                        CpuExpertGroup cg;
                        cg.fmt       = m.slices[(size_t)e].fmt;
                        cg.w1_packed = m.host_w1_p(e);
                        cg.w1_scale  = m.host_w1_s(e);
                        cg.w2_packed = m.host_w2_p(e);
                        cg.w2_scale  = m.host_w2_s(e);
                        cg.count     = c;
                        for (int j = 0; j < c; ++j) {
                            cg.token_idx[j] = cb[i + j].first;
                            cg.weight[j]    = cb[i + j].second;
                        }
                        plan.cpu_groups.push_back(cg);
                    }
                }
            }
            plan.n_gpu_tasks = tok_off;
            plan.n_gpu_groups = grp_cnt;
            plan.n_peer_tasks = p_tok_off;
            plan.n_peer_groups = p_grp_cnt;
            if (grp_cnt > 0) {
                cudaMemcpyAsync(g.d_groups, g.h_groups, (size_t)grp_cnt * sizeof(GpuExpertGroup), cudaMemcpyHostToDevice, g.stream);
                cudaMemcpyAsync(g.d_task_tok, g.h_task_tok, (size_t)tok_off * sizeof(int32_t), cudaMemcpyHostToDevice, g.stream);
                cudaMemcpyAsync(g.d_task_wt, g.h_task_wt, (size_t)tok_off * sizeof(float), cudaMemcpyHostToDevice, g.stream);
            }
        }

        // Launch Peer GPU experts asynchronously in parallel with GPU0 mixer + shared + hot experts + CPU pool!
        if (plan.n_peer_tasks > 0 && peer.active()) {
            const int n_lat = T * L;
            uint16_t* dst_bf16 = reinterpret_cast<uint16_t*>(peer.h_latent_in_bf16);
            for (int i = 0; i < n_lat; ++i) dst_bf16[i] = host_f32_to_bf16(g.h_latent_in[i]);

            cudaSetDevice(peer.dev_id);
            cudaMemsetAsync(peer.d_latent_accum, 0, (size_t)n_lat * sizeof(float), peer.stream);
            cudaMemcpyAsync(peer.d_latent_in, peer.h_latent_in_bf16, (size_t)n_lat * sizeof(__nv_bfloat16),
                            cudaMemcpyHostToDevice, peer.stream);
            if (!plan.use_grouped_gpu) {
                int pcnt = plan.n_peer_tasks;
                cudaMemcpyAsync(peer.d_w1_ptrs, peer.h_w1_ptrs, (size_t)pcnt * sizeof(void*), cudaMemcpyHostToDevice, peer.stream);
                cudaMemcpyAsync(peer.d_s1_ptrs, peer.h_s1_ptrs, (size_t)pcnt * sizeof(void*), cudaMemcpyHostToDevice, peer.stream);
                cudaMemcpyAsync(peer.d_w2_ptrs, peer.h_w2_ptrs, (size_t)pcnt * sizeof(void*), cudaMemcpyHostToDevice, peer.stream);
                cudaMemcpyAsync(peer.d_s2_ptrs, peer.h_s2_ptrs, (size_t)pcnt * sizeof(void*), cudaMemcpyHostToDevice, peer.stream);
                cudaMemcpyAsync(peer.d_task_tok, peer.h_task_tok, (size_t)pcnt * sizeof(int32_t), cudaMemcpyHostToDevice, peer.stream);
                cudaMemcpyAsync(peer.d_task_wt, peer.h_task_wt, (size_t)pcnt * sizeof(float), cudaMemcpyHostToDevice, peer.stream);
                nc_mxfp4_experts_gpu_batched(
                    peer.d_latent_in, peer.d_w1_ptrs, peer.d_s1_ptrs, peer.d_w2_ptrs, peer.d_s2_ptrs,
                    peer.d_task_tok, peer.d_task_wt, peer.d_moe_inter, peer.d_latent_accum,
                    pcnt, L, cfg.expert_hidden_dim, cfg.clamp_scale, peer.stream);
            } else {
                cudaMemcpyAsync(peer.d_groups, peer.h_groups, (size_t)plan.n_peer_groups * sizeof(GpuExpertGroup), cudaMemcpyHostToDevice, peer.stream);
                cudaMemcpyAsync(peer.d_task_tok, peer.h_task_tok, (size_t)plan.n_peer_tasks * sizeof(int32_t), cudaMemcpyHostToDevice, peer.stream);
                cudaMemcpyAsync(peer.d_task_wt, peer.h_task_wt, (size_t)plan.n_peer_tasks * sizeof(float), cudaMemcpyHostToDevice, peer.stream);
                nc_mxfp4_experts_gpu_grouped(
                    peer.d_latent_in, peer.d_groups, plan.n_peer_groups,
                    peer.d_task_tok, peer.d_task_wt, peer.d_moe_inter, peer.d_latent_accum,
                    L, cfg.expert_hidden_dim, cfg.clamp_scale, peer.stream);
            }
            if (peer_direct_signal) {
                plan.peer_wait_seq = ++peer.seq;
                nc_peer_copy_and_signal(peer.d_latent_accum, peer.d_latent_out_peer, n_lat,
                                        peer.d_blocks_finished, peer.d_done_flag_peer, plan.peer_wait_seq,
                                        peer.stream);
            } else {
                cudaMemcpyAsync(peer.h_latent_out, peer.d_latent_accum, (size_t)n_lat * sizeof(float),
                                cudaMemcpyDeviceToHost, peer.stream);
                cudaEventRecord(peer.done_ev, peer.stream);
            }
            cudaSetDevice(g.dev_id);
        }

        plan.cpu_async_started = false;
        if (plan.n_peer_tasks > 0 && peer.active()) {
            const int n_lat = T * L;
            if (peer_direct_signal) {
                nc_wait_flag_ge(peer.d_done_flag_main, plan.peer_wait_seq, g.stream);
                nc_add_f32(g.d_latent_accum, peer.d_latent_out_main, (int64_t)n_lat, g.stream);
            } else {
                cudaEventSynchronize(peer.done_ev);
                cudaMemcpyAsync(g.d_latent_cpu_in, peer.h_latent_out, (size_t)n_lat * sizeof(float),
                                cudaMemcpyHostToDevice, g.stream);
                nc_add_f32(g.d_latent_accum, g.d_latent_cpu_in, (int64_t)n_lat, g.stream);
            }
        }

        if (!plan.cpu_groups.empty()) {
            std::memset(g.h_latent_cpu, 0, (size_t)T * L * sizeof(float));
            if (overlap_cpu) {
                cpu_pool->start_groups_async(plan.cpu_groups.data(), (int)plan.cpu_groups.size(),
                                             g.h_latent_in, g.h_latent_cpu, T, L,
                                             cfg.expert_hidden_dim, cfg.clamp_scale);
                plan.cpu_async_started = true;
            }
        }
    }

    void finish_moe_routed(GpuCtx& g, MoeLayerWeights& m, const NcConfig& cfg,
                           const __nv_bfloat16* ffn_in, __nv_bfloat16* shared_out,
                           __nv_bfloat16* routed_out, int T, bool overlap_cpu,
                           NcStats& stats, MoeDispatchPlan& plan) {
        const int L = cfg.expert_latent_dim;
        const int I = cfg.expert_hidden_dim;

        nc_linear(g.cublas, ffn_in, m.shared_w1, g.d_shared_inter, T, g.d_fp8_deq, g.stream);
        nc_clamped_relu2_inplace(g.d_shared_inter, (int64_t)T * I, cfg.clamp_scale, g.stream);
        nc_linear(g.cublas, g.d_shared_inter, m.shared_w2, shared_out, T, g.d_fp8_deq, g.stream);

        if (plan.n_gpu_tasks > 0) {
            const bool direct=stable && T<=4 && m.vram_slots==cfg.num_experts;
            if (!plan.use_grouped_gpu) {
                nc_mxfp4_experts_gpu_batched(
                    g.d_latent_in, g.d_w1_ptrs, g.d_s1_ptrs, g.d_w2_ptrs, g.d_s2_ptrs,
                    g.d_task_tok, direct ? g.d_topk_wts : g.d_task_wt, g.d_moe_inter, g.d_latent_accum,
                    plan.n_gpu_tasks, L, I, cfg.clamp_scale, g.stream, g.d_partial);
            } else {
                nc_mxfp4_experts_gpu_grouped(
                    g.d_latent_in, g.d_groups, plan.n_gpu_groups,
                    g.d_task_tok, direct ? g.d_topk_wts : g.d_task_wt, g.d_moe_inter, g.d_latent_accum,
                    L, I, cfg.clamp_scale, g.stream, g.d_partial);
            }
            if (stable)
                ordered_sum<<<dim3((L+127)/128,T),128,0,g.stream>>>(g.d_partial,g.d_latent_accum,
                    g.d_task_tok,plan.n_gpu_tasks,L,direct?cfg.num_experts_per_tok:0);
        }
        if (plan.n_peer_tasks > 0 && peer.active()) {
            const int n_lat = T * L;
            if (peer_direct_signal) {
                nc_wait_flag_ge(peer.d_done_flag_main, plan.peer_wait_seq, g.stream);
                nc_add_f32(g.d_latent_accum, peer.d_latent_out_main, (int64_t)n_lat, g.stream);
            } else {
                cudaEventSynchronize(peer.done_ev);
                cudaMemcpyAsync(g.d_latent_cpu_in, peer.h_latent_out, (size_t)n_lat * sizeof(float),
                                cudaMemcpyHostToDevice, g.stream);
                nc_add_f32(g.d_latent_accum, g.d_latent_cpu_in, (int64_t)n_lat, g.stream);
            }
        }

        if(profile_split && T<=4){
            float ms=0;
            cudaEventSynchronize(g.hot_end);
            cudaEventElapsedTime(&ms,g.hot_start,g.hot_end);
            stats.hot_ms+=ms;
        }
        if (!plan.cpu_groups.empty()) {
            auto start=profile_split ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            if (plan.cpu_async_started) {
                cpu_pool->wait_groups_async();
                plan.cpu_async_started = false;
            } else {
                cpu_pool->run_groups(plan.cpu_groups.data(), (int)plan.cpu_groups.size(),
                                     g.h_latent_in, g.h_latent_cpu, T, L, I, cfg.clamp_scale);
            }
            if(profile_split){
                double dt=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
                stats.wait_ms+=dt;
                if(&m==&mtp.moe)stats.draft_wait_ms+=dt;
            }
            cudaMemcpyAsync(g.d_latent_cpu_in, g.h_latent_cpu, (size_t)T * L * sizeof(float),
                            cudaMemcpyHostToDevice, g.stream);
            nc_add_f32(g.d_latent_accum, g.d_latent_cpu_in, (int64_t)T * L, g.stream);
        }

        nc_rmsnorm_f32_to_bf16(g.d_latent_accum, m.latent_norm, g.d_latent_normed, T, L, cfg.norm_eps, g.stream);
        nc_linear(g.cublas, g.d_latent_normed, m.up_proj, routed_out, T, g.d_fp8_deq, g.stream);

        // Async non-blocking LRU promotion over pinned ring + g.copy_stream (zero g.stream compute stall!)
        if (!plan.promote_candidates.empty() && m.vram_slots > 0 && !m.promo_in_flight && m.promo_ev != nullptr) {
            int cand = plan.promote_candidates[0];
            if (m.expert_to_slot[(size_t)cand] < 0) {
                int ri = g.promo_ring_cur;
                if (g.h_promo_ring[ri] != nullptr && cudaEventQuery(g.promo_ring_ev[ri]) == cudaSuccess) {
                    int victim_slot = -1;
                    uint64_t best_ts = UINT64_MAX;
                    uint64_t cur_epoch_min = m.lru_clock > 40 ? (m.lru_clock - 40) : 0;
                    for (int sl = 0; sl < m.vram_slots; ++sl) {
                        if (m.slot_last_use[(size_t)sl] < best_ts && m.slot_last_use[(size_t)sl] < cur_epoch_min) {
                            best_ts = m.slot_last_use[(size_t)sl];
                            victim_slot = sl;
                        }
                    }
                    if (victim_slot >= 0) {
                        int old_e = m.slot_to_expert[(size_t)victim_slot];
                        if (old_e >= 0) m.expert_to_slot[(size_t)old_e] = -1;
                        m.slot_to_expert[(size_t)victim_slot] = -1;
                        std::memcpy(g.h_promo_ring[ri], m.host_w1_p(cand), eb.total());
                        cudaMemcpyAsync(m.gpu_slot_base(victim_slot, eb),
                                        g.h_promo_ring[ri], eb.total(),
                                        cudaMemcpyHostToDevice, g.copy_stream);
                        cudaEventRecord(g.promo_ring_ev[ri], g.copy_stream);
                        cudaEventRecord(m.promo_ev, g.copy_stream);
                        g.promo_ring_cur = (ri + 1) % GpuCtx::PROMO_RING;
                        m.promo_in_flight = true;
                        m.promo_cand = cand;
                        m.promo_slot = victim_slot;
                        m.expert_hits[(size_t)cand] = 0;
                        stats.lru_promotions++;
                    }
                }
            }
        }
    }

    // Batched MTP forward (T=1 for drafting/boundary, T=chunk-1 for fast prefill KV catchup)
    const int* pipe_ids=nullptr;
    void run_mtp_batch(GpuCtx& gl, const NcConfig& cfg, const int* tok_ids, const __nv_bfloat16* prev_h,
                       int T, __nv_bfloat16* out_h, bool overlap_cpu, int promote_thresh, NcStats& stats) {
        if (T <= 0) return;
        const int H = cfg.dim;
        auto& m = mtp;
        uint64_t before=stats.cpu_expert_misses;
        if(gl.table && pipe_ids) {
            cudaMemcpyAsync(gl.token_ids,pipe_ids,T*sizeof(int),cudaMemcpyHostToDevice,gl.stream);
            gather_emb<<<dim3((H+255)/256,T),256,0,gl.stream>>>(gl.table,gl.token_ids,gl.d_emb_in,H);
        } else if(gl.table) {
            std::vector<int> ids(T);
            for(int t=0;t<T;t++)ids[t]=tok_ids[t]>=0 && tok_ids[t]<cfg.vocab_size ? tok_ids[t]:0;
            cudaMemcpyAsync(gl.token_ids,ids.data(),T*sizeof(int),cudaMemcpyHostToDevice,gl.stream);
            gather_emb<<<dim3((H+255)/256,T),256,0,gl.stream>>>(gl.table,gl.token_ids,gl.d_emb_in,H);
        } else if (T == 1) {
            int tid = (tok_ids[0] >= 0 && tok_ids[0] < cfg.vocab_size) ? tok_ids[0] : 0;
            if (specter && h_mtp_emb_stage) {
                std::memcpy(h_mtp_emb_stage, tok_embeddings.get() + (size_t)tid * H, (size_t)H * 2);
                cudaMemcpyAsync(gl.d_emb_in, h_mtp_emb_stage, (size_t)H * 2, cudaMemcpyHostToDevice, gl.stream);
            } else {
                cudaMemcpyAsync(gl.d_emb_in, tok_embeddings.get() + (size_t)tid * H, (size_t)H * 2, cudaMemcpyHostToDevice, gl.stream);
            }
        } else {
            uint16_t* dst_stage = h_mtp_emb_stage ? h_mtp_emb_stage : h_emb_stage;
            for (int t = 0; t < T; ++t) {
                int tid = (tok_ids[t] >= 0 && tok_ids[t] < cfg.vocab_size) ? tok_ids[t] : 0;
                std::memcpy(dst_stage + (size_t)t * H, tok_embeddings.get() + (size_t)tid * H, (size_t)H * 2);
            }
            cudaMemcpyAsync(gl.d_emb_in, dst_stage, (size_t)T * H * 2, cudaMemcpyHostToDevice, gl.stream);
        }

        nc_rmsnorm_bf16(gl.d_emb_in, m.norm_e, gl.d_normed, T, H, cfg.norm_eps, gl.stream);
        nc_rmsnorm_bf16(prev_h, m.norm_h, gl.d_ffn_in, T, H, cfg.norm_eps, gl.stream);
        nc_concat_bf16(gl.d_normed, gl.d_ffn_in, gl.d_mtp_concat, T, H, gl.stream);
        nc_linear(gl.cublas, gl.d_mtp_concat, m.linear, gl.d_mtp_x, T, gl.d_fp8_deq, gl.stream);

        cudaMemcpyAsync(gl.d_mtp_res, gl.d_mtp_x, (size_t)T * H * 2, cudaMemcpyDeviceToDevice, gl.stream);
        nc_rmsnorm_bf16(gl.d_mtp_x, m.attn_norm, gl.d_normed, T, H, cfg.norm_eps, gl.stream);

        MoeDispatchPlan plan;
        const bool has_sc = (m.moe.shortcut_pre_norm != nullptr) && cfg.mtp_shortcut_moe;
        const bool sp_mtp = specter && split_fast && !prefill && T <= 4 &&
                            m.moe.device_map && gl.route_device && has_sc && overlap_cpu;
        if (sp_mtp) {
            nc_rmsnorm_bf16(gl.d_mtp_res, m.moe.shortcut_pre_norm, gl.d_shortcut, T, H, cfg.norm_eps, gl.stream);
            specter_enqueue_moe(gl, m.moe, cfg, gl.d_shortcut, T, stats, plan);
            if (plan.layer_pipe_mode != 2)
                specter_dispatch_cpu_and_prefetch(gl, m.moe, cfg, T, stats, plan, nullptr);
            run_dsa_mixer(gl, m.dsa, m.cache, cfg, gl.d_normed, gl.d_mixer_out, m.pos, T);
            m.pos += T;
            nc_add_bf16(gl.d_mtp_res, gl.d_mixer_out, gl.d_mtp_res, (int64_t)T * H, gl.stream);
            nc_rmsnorm_bf16(gl.d_mtp_res, m.ffn_norm, gl.d_ffn_in, T, H, cfg.norm_eps, gl.stream);
            nc_linear(gl.cublas, gl.d_ffn_in, m.moe.shared_w1, gl.d_shared_inter, T, gl.d_fp8_deq, gl.stream);
            nc_clamped_relu2_inplace(gl.d_shared_inter, (int64_t)T * cfg.expert_hidden_dim, cfg.clamp_scale, gl.stream);
            nc_linear(gl.cublas, gl.d_shared_inter, m.moe.shared_w2, gl.d_shared_out, T, gl.d_fp8_deq, gl.stream);
            if (plan.layer_pipe_mode == 2)
                specter_dispatch_cpu_and_prefetch(gl, m.moe, cfg, T, stats, plan, nullptr);
            specter_finish_moe(gl, m.moe, cfg, gl.d_routed_out, T, stats, plan);
        } else {
            if (has_sc) {
                nc_rmsnorm_bf16(gl.d_mtp_res, m.moe.shortcut_pre_norm, gl.d_shortcut, T, H, cfg.norm_eps, gl.stream);
                begin_moe_routed(gl, m.moe, cfg, gl.d_shortcut, T, overlap_cpu, promote_thresh, stats, plan);
            }

            run_dsa_mixer(gl, m.dsa, m.cache, cfg, gl.d_normed, gl.d_mixer_out, m.pos, T);
            m.pos += T;

            nc_add_bf16(gl.d_mtp_res, gl.d_mixer_out, gl.d_mtp_res, (int64_t)T * H, gl.stream);
            nc_rmsnorm_bf16(gl.d_mtp_res, m.ffn_norm, gl.d_ffn_in, T, H, cfg.norm_eps, gl.stream);
            if (!has_sc) {
                begin_moe_routed(gl, m.moe, cfg, gl.d_ffn_in, T, split_fast && overlap_cpu, promote_thresh, stats, plan);
            }
            finish_moe_routed(gl, m.moe, cfg, gl.d_ffn_in, gl.d_shared_out, gl.d_routed_out, T, has_sc && overlap_cpu, stats, plan);
        }
        stats.draft_misses+=stats.cpu_expert_misses-before;
        stats.draft_lookups+=T*cfg.num_experts_per_tok;
        ++stats.draft_calls;

        nc_add_bf16(gl.d_routed_out, gl.d_shared_out, gl.d_ffn_out, (int64_t)T * H, gl.stream);
        nc_add_bf16(gl.d_mtp_res, gl.d_ffn_out, gl.d_mtp_res, (int64_t)T * H, gl.stream);
        if (out_h != nullptr) {
            nc_rmsnorm_bf16(gl.d_mtp_res, m.final_norm, out_h, T, H, cfg.norm_eps, gl.stream);
        }
    }

    void run_mtp_step(GpuCtx& gl, const NcConfig& cfg, int tok_id, const __nv_bfloat16* prev_h,
                      __nv_bfloat16* out_h, bool overlap_cpu, int promote_thresh, NcStats& stats) {
        run_mtp_batch(gl, cfg, &tok_id, prev_h, 1, out_h, overlap_cpu, promote_thresh, stats);
    }
};

// One immutable snapshot for all devices, including concurrent TP rank loads.
// Resolve the inclusive range once; absent/disabled blocks allocate nothing.
struct NcEngine::Cvec {
    std::vector<std::vector<float>> rows;

    bool read(const NcEngineOpts& opts, const NcConfig& cfg, std::string& err) {
        if (opts.cvec_file.empty()) return true;
        if (!std::isfinite(opts.cvec_scale) || opts.cvec_first < 0 || opts.cvec_last < opts.cvec_first) {
            err = "invalid cvec scale or block range"; return false;
        }
        std::ifstream f(opts.cvec_file, std::ios::binary);
        if (!f) { err = "cannot open cvec file: " + opts.cvec_file; return false; }
        char magic[4];
        int32_t nb, dim, mr;
        f.read(magic, 4);
        f.read(reinterpret_cast<char*>(&nb), 4);
        f.read(reinterpret_cast<char*>(&dim), 4);
        f.read(reinterpret_cast<char*>(&mr), 4);
        if (!f || std::memcmp(magic, "NCV1", 4)) { err = "bad cvec header"; return false; }
        if (dim != cfg.dim || dim <= 0) { err = "cvec dim mismatch"; return false; }
        if (nb < 1 || nb > cfg.num_blocks() || mr < 1 || mr > NC_CVEC_MAX_RANK) {
            err = "bad cvec block count or maximum rank"; return false;
        }
        rows.resize(nb);
        int active = 0;
        for (int b = 0; b < nb; ++b) {
            int32_t rank;
            f.read(reinterpret_cast<char*>(&rank), 4);
            if (!f || rank < 0 || rank > mr) { err = "bad cvec block rank"; return false; }
            if (!rank) continue;
            auto& row = rows[b];
            row.resize(rank * (size_t(dim) + 1));
            f.read(reinterpret_cast<char*>(row.data()), row.size() * sizeof(float));
            if (!f) { err = "truncated cvec file"; return false; }
            for (int k = 0; k < rank; ++k) row[k] *= opts.cvec_scale;
            for (float x : row) if (!std::isfinite(x)) { err = "non-finite cvec value"; return false; }
            if (b < opts.cvec_first || b > opts.cvec_last || opts.cvec_scale == 0) row.clear();
            else ++active;
        }
        if (!opts.quiet)
            std::fprintf(stderr, "[nc] cvec: %d/%d active blocks, max rank %d, scale %.3f, layers %d..%d\n",
                         active, nb, mr, opts.cvec_scale, opts.cvec_first, std::min(nb - 1, opts.cvec_last));
        return true;
    }
};

#include "nc_tp4.cuh"

NcEngine::NcEngine() : impl_(std::make_unique<Impl>()) {}
NcEngine::~NcEngine() { unload(); }

void NcEngine::unload() {
    tp_.reset();
    if (!impl_) return;
    for (auto& bw : impl_->blocks) {
        if (bw.moe.promo_ev) {
            cudaSetDevice(impl_->gpus[(size_t)bw.gpu_slot].dev_id);
            cudaEventDestroy(bw.moe.promo_ev);
            bw.moe.promo_ev = nullptr;
        }
    }
    if (impl_->mtp.moe.promo_ev) {
        cudaSetDevice(impl_->gpus[(size_t)impl_->mtp.gpu_slot].dev_id);
        cudaEventDestroy(impl_->mtp.moe.promo_ev);
        impl_->mtp.moe.promo_ev = nullptr;
    }
    if (impl_->host_pos) {
        cudaSetDevice(impl_->gpus.front().dev_id);
        for(int i=0;i<6;++i) if(impl_->steps[i]) {
            std::fprintf(stderr,"[wave] graph slot %d launches %llu\n",i,
                (unsigned long long)impl_->replays[i]);
            cudaGraphExecDestroy(impl_->steps[i]);
            impl_->steps[i]=nullptr; impl_->replays[i]=0;
        }
        cudaFreeHost(impl_->host_pos); impl_->host_pos=nullptr;
    }
    impl_->peer.free_all();
    for (auto& g : impl_->gpus) g.free_all();
    for(auto& b:impl_->blocks)if(b.moe.registered)cudaHostUnregister(b.moe.host_arena.get());
    if(impl_->mtp.moe.registered)cudaHostUnregister(impl_->mtp.moe.host_arena.get());
    impl_->gpus.clear();
    impl_->blocks.clear();
    impl_->gdp_states.clear();
    impl_->dsa_caches.clear();
    impl_->mtp = MtpWeights{};
    impl_->tok_embeddings.reset();
    if (impl_->h_emb_stage) { cudaFreeHost(impl_->h_emb_stage); impl_->h_emb_stage = nullptr; }
    if (impl_->h_mtp_emb_stage) { cudaFreeHost(impl_->h_mtp_emb_stage); impl_->h_mtp_emb_stage = nullptr; }
    if (impl_->h_streams_bridge) { cudaFreeHost(impl_->h_streams_bridge); impl_->h_streams_bridge = nullptr; }
    impl_->cpu_pool.reset();
    impl_->st.close();
    cur_pos_ = 0;
}

bool NcEngine::load_local(const NcEngineOpts& opts,int rank,std::string& err,const Cvec* shared_cvec) {
    unload();
    opts_ = opts;
    opts_.resolve_freeze();
    const auto& q=opts.dense_quant;
    impl_->low_bits=(q=="q6gdp"||q=="q6trunk"||q=="q6all")?6:0;
    impl_->low_trunk=q=="q6trunk"||q=="q6all";
    impl_->low_head=q=="q6all";
    impl_->low_count=0;
    impl_->low_bytes_saved=0;
    impl_->stage_min=opts.stage_min;
    impl_->stage_warm=opts_.stage_warm;
    impl_->cache_warm=opts_.cache_warm;
    impl_->cache_budget=opts_.cache_budget;
    impl_->admissions={};
    impl_->prefill=false;
    impl_->split_fast = rank<0 && opts.split_fast;
    if((opts.mtp_floor!=0 || opts.reclaim_prefill || opts.route_packet || opts.split_profile ||
        opts.split_segments || opts.draft_slots!=-1 || opts.last_slots!=-1) && !impl_->split_fast){
        err="split tuning requires --split-fast on split placement";return false;
    }
    if(!(opts.mtp_floor>=0 && opts.mtp_floor<=1) || opts.draft_slots < -1 || opts.draft_slots>512 ||
       opts.last_slots < -1 || opts.last_slots>512 ||
       ((opts.draft_slots>=0 || opts.mtp_floor>0) && !opts.load_mtp)){
        err="invalid MTP floor or split slot count (draft controls require MTP)";return false;
    }
    if(opts.reclaim_prefill && (!opts.tp_wy || opts.max_chunk<64 || opts_.stage_warm ||
        opts_.cache_budget || opts_.cache_warm ||
        (opts.stage_min && opts.stage_min<=4) || opts.vram_experts_cap_gib>=0)){
        err="reclaim needs WY, chunk >=64, static placement, no expert cap, staging off or >4";return false;
    }
    if((opts.split_segments || opts.split_profile || opts.reclaim_prefill) && opts.graphs){
        err="split profiling, segments and reclamation require full graphs off";return false;
    }
    impl_->early_cpu=opts.split_early_cpu;
    impl_->specter=opts.specter;
    impl_->specter_ahead=std::clamp(opts.specter_ahead, 0, 2);
    impl_->specter_inflight=std::clamp(opts.specter_inflight, 1, GpuCtx::COPY_RING);
    impl_->specter_draft_k_cold=std::clamp(opts.specter_burst_cold, 0, 28);
    impl_->specter_draft_k_warm=std::clamp(opts.specter_burst_warm, 0, 28);
    impl_->specter_pipe_mode=-1;
    if (const char* pm = std::getenv("SPECTER_PIPE_MODE")) impl_->specter_pipe_mode = std::atoi(pm);
    if (const char* dm = std::getenv("SPECTER_DEFER")) impl_->specter_defer_mode = std::atoi(dm);
    if (const char* kc = std::getenv("SPECTER_K_COLD")) impl_->specter_draft_k_cold = std::atoi(kc);
    if (const char* kw = std::getenv("SPECTER_K_WARM")) impl_->specter_draft_k_warm = std::atoi(kw);
    impl_->profile_split=opts.split_profile;
    impl_->reclaim=opts.reclaim_prefill;
    impl_->arena={};
    if (opts.stage_batch<1 || opts.stage_batch>48){
        err="stage batch must be in 1..48";return false;
    }
    if (opts.cache_warm<0 || opts.cache_warm>512 || opts.cache_budget<0 || opts.cache_budget>28 ||
        (opts_.cache_warm && !opts.stage_min) ||
        ((opts_.cache_warm || opts_.cache_budget) &&
         (!impl_->split_fast || opts.placement!="split" || opts.peer_device>=0 || opts_.stage_warm))) {
        err="live cache requires --placement split --split-fast, no peer or --stage-warm, "
            "--cache-budget 0..28 and --cache-warm 0..512 with --stage-min";
        return false;
    }
    if ((opts.split_early_cpu && (!impl_->split_fast || !opts.shortcut_overlap)) ||
        (opts.hint_sink && (!opts.split_early_cpu || opts.hint_ahead < 1 || opts.hint_ahead > 2))) {
        err="early CPU dispatch requires split-fast and shortcut overlap; hints require early CPU and horizon 1 or 2";
        return false;
    }
    if(impl_->low_bits && rank<0 && !impl_->split_fast){err="Q6 split requires --split-fast";return false;}
    impl_->profile.clear();
    if(impl_->trace.is_open()) impl_->trace.close();
    if(!opts.route_trace.empty()){
        impl_->trace.open(opts.route_trace);
        if(!impl_->trace){err="cannot open route trace";return false;}
    }
    if(!opts.expert_profile.empty()){
        std::ifstream f(opts.expert_profile);
        std::string key;
        while(f>>key){
            auto& counts=impl_->profile[key];
            if(!counts.empty()){err="duplicate expert profile layer";return false;}
            counts.resize(512);
            for(auto& x:counts)if(!(f>>x)){err="invalid expert profile";return false;}
        }
        if(!f.eof() || impl_->profile.empty()){err="missing expert profile";return false;}
    }
    if (!impl_->low_bits && q!="bf16" && q!="fp8" && q!="q8" && q!="head" && q!="fp8+q8" &&
        q!="fp8+head" && q!="q8+head" && q!="all" && q!="q8all") {
        err="unknown dense quant mode"; return false;
    }
    impl_->quant_a=q=="all" || q.find("fp8")!=std::string::npos;
    impl_->quant_b=impl_->low_bits || q=="all" || q.find("q8")!=std::string::npos;
    impl_->q8all=impl_->low_bits || q=="q8all";
    impl_->quant_c=impl_->q8all || q=="all" || q.find("head")!=std::string::npos;
    impl_->stable=opts.stable || opts.graphs || impl_->split_fast;
    impl_->capturing_step=false; impl_->verify_ready=false;
    impl_->q8_count=0; impl_->capacity=opts.max_ctx;
    auto t0 = std::chrono::steady_clock::now();

    impl_->is_gguf = GgufDir::is_gguf_path(opts.model_dir);
    if (impl_->is_gguf) {
        if (!impl_->gguf.open(opts.model_dir, err)) return false;
        cfg_ = impl_->gguf.cfg;
    } else {
        if (!parse_nc_config(opts.model_dir + "/params.json", cfg_, err)) return false;
        if (!impl_->st.open(opts.model_dir, err)) return false;
    }

    if ((impl_->stable || q!="bf16") && (impl_->is_gguf || cfg_.dim!=3072 || cfg_.num_blocks()!=40 ||
        cfg_.num_experts!=512 || opts.peer_device>=0 || opts.max_chunk<4 || opts.max_chunk>4096)) {
        err="Wave 1 requires official Nano, no asymmetric peer and chunk 4..4096"; return false;
    }
    if(impl_->split_fast && (cfg_.expert_hidden_dim!=4096 || cfg_.expert_latent_dim!=768 ||
        cfg_.num_experts_per_tok!=10 || cfg_.n_heads!=16 || cfg_.head_dim!=256 ||
        cfg_.gdp_n_qk_heads!=24 || cfg_.gdp_n_v_heads!=24 || cfg_.gdp_num_householder!=3 ||
        cfg_.gdp_qk_head_dim!=128 || cfg_.gdp_v_head_dim!=64 || cfg_.n_kv_heads!=1 ||
        cfg_.vocab_size!=262144 || cfg_.hidden_dim!=12288 || cfg_.dsa_topk!=2048)){
        err="split-fast requires official Nano shapes";return false;
    }
    Cvec local_cvec;
    if (!shared_cvec && !local_cvec.read(opts, cfg_, err)) return false;
    const auto& cvec = shared_cvec ? *shared_cvec : local_cvec;
    impl_->rank=rank;
    impl_->replicated=rank>=0 && opts.tp_replicate_shared;
    impl_->partial=nullptr;
    if(rank>=0){
        if(!impl_->st.select_rank(rank,impl_->replicated,err))return false;
        cfg_.n_heads/=4;cfg_.gdp_n_qk_heads/=4;cfg_.gdp_n_v_heads/=4;
        cfg_.hidden_dim/=4;cfg_.expert_hidden_dim/=4;
    }
    if (impl_->stable) opts_.promote_thresh=0;
    impl_->eb.w1_packed = (size_t)cfg_.expert_hidden_dim * (size_t)(cfg_.expert_latent_dim / 2);
    impl_->eb.w1_scale  = (size_t)cfg_.expert_hidden_dim * (size_t)(cfg_.expert_latent_dim / 32);
    impl_->eb.w2_packed = (size_t)cfg_.expert_latent_dim * (size_t)(cfg_.expert_hidden_dim / 2);
    impl_->eb.w2_scale  = (size_t)cfg_.expert_latent_dim * (size_t)(cfg_.expert_hidden_dim / 32);
    impl_->gpu_buckets.resize((size_t)cfg_.num_experts);
    impl_->peer_buckets.resize((size_t)cfg_.num_experts);
    impl_->cpu_buckets.assign((size_t)cfg_.num_experts,{});
    if (opts.peer_direct_signal >= 0) {
        impl_->peer_direct_signal = (opts.peer_direct_signal != 0);
    } else {
        const char* env_ds = std::getenv("STRATA_PEER_DIRECT_SIGNAL");
        impl_->peer_direct_signal = (env_ds != nullptr && std::atoi(env_ds) != 0);
    }
    impl_->taps_dumped = false;
    impl_->fp8_linear_count = 0;
    impl_->sk_expert_count = 0;

    int dev_cnt = 0;
    NC_CUDA_CHECK(cudaGetDeviceCount(&dev_cnt));
    if (opts.gpu_ids.empty() || (int)opts.gpu_ids.size() > 8) {
        err = "gpu_ids must specify 1 to 8 GPUs";
        return false;
    }
    for (int id : opts.gpu_ids) {
        if (id < 0 || id >= dev_cnt) {
            err = "invalid GPU id " + std::to_string(id);
            return false;
        }
    }

    const int n_gpus = (int)opts.gpu_ids.size();
    impl_->gpus.resize((size_t)n_gpus);
    std::vector<size_t> free_vram((size_t)n_gpus, 0);
    for (int i = 0; i < n_gpus; ++i) {
        auto& g = impl_->gpus[(size_t)i];
        g.dev_id = opts.gpu_ids[(size_t)i];
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        cudaDeviceProp prop{};
        NC_CUDA_CHECK(cudaGetDeviceProperties(&prop, g.dev_id));
        g.dev_name = prop.name;
        g.sm_version = nc_device_sm_version(g.dev_id);
        g.slab_size=opts.stage_batch;
        if(impl_->split_fast && g.sm_version<80){err="split-fast requires Ampere+";return false;}
        g.has_bf16_tc = nc_device_has_bf16_tc(g.dev_id);
        size_t fb = 0, tb = 0;
        cudaMemGetInfo(&fb, &tb);
        free_vram[(size_t)i] = fb;
        NC_CUDA_CHECK(cudaStreamCreateWithFlags(&g.stream,(rank>=0 || opts.specter)?cudaStreamNonBlocking:cudaStreamDefault));
        NC_CUDA_CHECK(cudaHostAlloc(&g.h_argmax_pin, 8 * sizeof(int32_t), cudaHostAllocDefault));
        NC_CUDA_CHECK(cudaStreamCreateWithFlags(&g.copy_stream, cudaStreamNonBlocking));
        NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.route_ev, cudaEventDisableTiming));
        for (int ci = 0; ci < GpuCtx::COPY_RING; ++ci) {
            NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.copy_slot_ev[ci], cudaEventDisableTiming));
            NC_CUDA_CHECK(cudaEventRecord(g.copy_slot_ev[ci], g.copy_stream));
        }
        if (cublasCreate(&g.cublas) != CUBLAS_STATUS_SUCCESS) { err = "cublasCreate failed"; return false; }
        cublasSetMathMode(g.cublas, CUBLAS_DEFAULT_MATH);
        if (opts_.promote_thresh > 0) {
            for (int ri = 0; ri < GpuCtx::PROMO_RING; ++ri) {
                NC_CUDA_CHECK(cudaMallocHost(&g.h_promo_ring[ri], impl_->eb.total()));
                NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.promo_ring_ev[ri], cudaEventDisableTiming));
                NC_CUDA_CHECK(cudaEventRecord(g.promo_ring_ev[ri], g.copy_stream));
            }
        }
    }

    impl_->p2p_pair.assign((size_t)n_gpus, false);
    int p2p_links = 0;
    for (int i = 1; i < n_gpus; ++i) {
        int can_ab = 0, can_ba = 0;
        cudaDeviceCanAccessPeer(&can_ab, impl_->gpus[(size_t)(i - 1)].dev_id, impl_->gpus[(size_t)i].dev_id);
        cudaDeviceCanAccessPeer(&can_ba, impl_->gpus[(size_t)i].dev_id, impl_->gpus[(size_t)(i - 1)].dev_id);
        if (can_ab && can_ba) {
            cudaSetDevice(impl_->gpus[(size_t)(i - 1)].dev_id);
            cudaError_t e0 = cudaDeviceEnablePeerAccess(impl_->gpus[(size_t)i].dev_id, 0);
            cudaSetDevice(impl_->gpus[(size_t)i].dev_id);
            cudaError_t e1 = cudaDeviceEnablePeerAccess(impl_->gpus[(size_t)(i - 1)].dev_id, 0);
            if ((e0 == cudaSuccess || e0 == cudaErrorPeerAccessAlreadyEnabled) &&
                (e1 == cudaSuccess || e1 == cudaErrorPeerAccessAlreadyEnabled)) {
                impl_->p2p_pair[(size_t)i] = true;
                p2p_links++;
            }
            cudaGetLastError();
        }
    }
    impl_->p2p_ok = (n_gpus > 1 && p2p_links == n_gpus - 1);

    const int n_blocks = cfg_.num_blocks();
    placement_ = NcPlacementSummary{};
    placement_.num_gpus = n_gpus;
    placement_.gpu_ids = opts.gpu_ids;
    placement_.block_start.resize((size_t)n_gpus);
    placement_.block_end.resize((size_t)n_gpus);
    placement_.dense_gib.assign((size_t)n_gpus, 0.0);
    placement_.kv_state_gib.assign((size_t)n_gpus, 0.0);
    placement_.expert_vram_gib.assign((size_t)n_gpus, 0.0);
    placement_.vram_slots_per_moe.assign((size_t)n_gpus, 0);

    if(impl_->split_fast && n_gpus==3){
        // 9/10/9 trunk layers. Leave room for the optional tenth on the last device.
        placement_.block_start={0,14,27};
        placement_.block_end={14,27,n_blocks};
    } else if (n_gpus == 1) {
        placement_.block_start[0] = 0;
        placement_.block_end[0]   = n_blocks;
    } else if (n_gpus == 2 && opts.split_block > 0 && opts.split_block < n_blocks) {
        placement_.block_start[0] = 0;
        placement_.block_end[0]   = opts.split_block;
        placement_.block_start[1] = opts.split_block;
        placement_.block_end[1]   = n_blocks;
    } else if (n_gpus == 2 && n_blocks == 40 &&
               std::abs((double)free_vram[0] - (double)free_vram[1]) < 0.15 * (double)std::max(free_vram[0], free_vram[1])) {
        placement_.block_start[0] = 0;
        placement_.block_end[0]   = 21;
        placement_.block_start[1] = 21;
        placement_.block_end[1]   = n_blocks;
    } else {
        std::vector<double> w((size_t)n_gpus, 1.0);
        double lm_head_reserve = (double)cfg_.vocab_size * (double)cfg_.dim * 2.0 + (opts.load_mtp ? 1.8e9 : 0.0);
        double wsum = 0.0;
        for (int i = 0; i < n_gpus; ++i) {
            double avail = (double)free_vram[(size_t)i] - (i == n_gpus - 1 ? lm_head_reserve : 0.0);
            w[(size_t)i] = std::max(1.0e9, avail);
            wsum += w[(size_t)i];
        }
        int cur = 0;
        for (int i = 0; i < n_gpus; ++i) {
            placement_.block_start[(size_t)i] = cur;
            int cnt = (i == n_gpus - 1) ? (n_blocks - cur) : std::max(1, (int)std::llround((double)n_blocks * w[(size_t)i] / wsum));
            cnt = std::min(cnt, n_blocks - cur - (n_gpus - 1 - i));
            cur += cnt;
            placement_.block_end[(size_t)i] = cur;
        }
    }

    auto gpu_of_block = [&](int b) -> int {
        for (int i = 0; i < n_gpus; ++i) {
            if (b >= placement_.block_start[(size_t)i] && b < placement_.block_end[(size_t)i]) return i;
        }
        return n_gpus - 1;
    };

    if (!opts.quiet) {
        std::fprintf(stderr, "[nc] Loading Mistral 5 NemoChonk (%d blocks: %d GDP, %d DSA, %d MoE, %d Dense, H=%d) on %d GPU(s)...\n",
                     n_blocks, cfg_.num_gdp_layers, cfg_.num_dsa_layers, cfg_.num_moe_layers, cfg_.num_dense_layers, cfg_.dim, n_gpus);
    }

    const size_t emb_elems = (size_t)cfg_.vocab_size * (size_t)cfg_.dim;
    impl_->tok_embeddings.reset(new uint16_t[emb_elems]);
    if (impl_->is_gguf) {
        if (!impl_->gguf.read_bf16("token_embd.weight", impl_->tok_embeddings.get(), emb_elems, err)) return false;
    } else {
        if (!impl_->st.read_bf16("tok_embeddings.weight", impl_->tok_embeddings.get(), emb_elems, err)) return false;
    }

    const int Tmax = opts.max_chunk;
    const int H = cfg_.dim;
    const int R = cfg_.num_residuals;
    const int L = cfg_.expert_latent_dim;
    const int I = cfg_.expert_hidden_dim;
    const int K = cfg_.num_experts_per_tok;

    NC_CUDA_CHECK(cudaMallocHost(&impl_->h_emb_stage, std::max((size_t)Tmax * H * sizeof(uint16_t), size_t(opts.max_ctx)*sizeof(int))));
    NC_CUDA_CHECK(cudaMallocHost(&impl_->h_mtp_emb_stage, (size_t)Tmax * H * sizeof(uint16_t)));
    NC_CUDA_CHECK(cudaMallocHost(&impl_->h_streams_bridge, (size_t)Tmax * R * H * sizeof(float)));

    for (int gi = 0; gi < n_gpus; ++gi) {
        auto& g = impl_->gpus[(size_t)gi];
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        size_t fb0 = 0, tb = 0;
        cudaMemGetInfo(&fb0, &tb);

        if (!(g.d_streams       = g.dev_alloc<float>((size_t)Tmax * R * H, err))) return false;
        if (!(g.d_emb_in        = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
        if (!(g.d_normed        = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
        if (!(g.d_shortcut      = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
        if (!(g.d_mixer_out     = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
        if (!(g.d_ffn_in        = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
        if (!(g.d_ffn_out       = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
        if (!(g.d_shared_out    = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
        if (!(g.d_routed_out    = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;

        const int gdp_fused_dim = cfg_.gdp_q_dim() + cfg_.gdp_k_dim() + cfg_.gdp_v_dim() + cfg_.gdp_o_dim()
                                + cfg_.gdp_n_v_heads + cfg_.gdp_n_v_heads * cfg_.gdp_num_householder;
        const int dsa_fused_dim = cfg_.n_heads * cfg_.head_dim + 2 * cfg_.n_kv_heads * cfg_.head_dim
                                + cfg_.dsa_head_dim + cfg_.dsa_n_heads;
        if (!(g.d_gdp_fused     = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * gdp_fused_dim, err))) return false;
        if (!(g.d_dsa_fused     = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * dsa_fused_dim, err))) return false;
        if (!(g.d_gdp_q         = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.gdp_q_dim(), err))) return false;
        if (!(g.d_gdp_k         = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.gdp_k_dim(), err))) return false;
        if (!(g.d_gdp_v         = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.gdp_v_dim(), err))) return false;
        if (!(g.d_gdp_q_c       = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.gdp_q_dim(), err))) return false;
        if (!(g.d_gdp_k_c       = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.gdp_k_dim(), err))) return false;
        if (!(g.d_gdp_v_c       = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.gdp_v_dim(), err))) return false;
        if (!(g.d_gdp_gate      = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.gdp_o_dim(), err))) return false;
        if (!(g.d_gdp_decay     = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.gdp_n_v_heads, err))) return false;
        if (!(g.d_gdp_beta      = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.gdp_n_v_heads * cfg_.gdp_num_householder, err))) return false;
        if (!(g.d_gdp_o         = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.gdp_o_dim(), err))) return false;
        if (!(g.d_gdp_onorm     = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.gdp_o_dim(), err))) return false;

        if (!(g.d_dsa_q         = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.n_heads * cfg_.head_dim, err))) return false;
        if (!(g.d_dsa_k         = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.head_dim, err))) return false;
        if (!(g.d_dsa_v         = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.head_dim, err))) return false;
        if (!(g.d_dsa_o         = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.n_heads * cfg_.head_dim, err))) return false;
        if (!(g.d_idx_qin       = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
        if (!(g.d_idx_q         = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.dsa_n_heads * cfg_.dsa_head_dim, err))) return false;
        if (!(g.d_idx_k         = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.dsa_head_dim, err))) return false;
        if (!(g.d_idx_kn        = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.dsa_head_dim, err))) return false;
        if (!(g.d_idx_w         = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.dsa_n_heads, err))) return false;
        if (!(g.d_idx_scores    = g.dev_alloc<float>((size_t)Tmax * (size_t)opts.max_ctx, err))) return false;
        if (!(g.d_idx_topk      = g.dev_alloc<int32_t>((size_t)Tmax * cfg_.dsa_topk, err))) return false;
        if (!(g.d_attn_split_o  = g.dev_alloc<float>((size_t)(rank>=0?24:impl_->split_fast?6:Tmax) * cfg_.n_heads * 8 * cfg_.head_dim, err))) return false;
        if (!(g.d_attn_split_ml = g.dev_alloc<float>((size_t)(rank>=0?24:impl_->split_fast?6:Tmax) * cfg_.n_heads * 8 * 2, err))) return false;

        if (!(g.d_dense_inter   = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.hidden_dim, err))) return false;
        if (!(g.d_shared_inter  = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * (impl_->replicated?4096:I), err))) return false;
        if (!(g.d_router_logits = g.dev_alloc<float>((size_t)Tmax * cfg_.num_experts, err))) return false;
        if (!(g.d_topk_ids      = g.dev_alloc<int32_t>((size_t)Tmax * K, err))) return false;
        if (!(g.d_topk_wts      = g.dev_alloc<float>((size_t)Tmax * K, err))) return false;
        if (!(g.d_latent_in     = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * L, err))) return false;
        size_t latent_words=size_t(Tmax)*L;
        if (!(g.d_latent_in_f32 = g.dev_alloc<float>(latent_words, err))) return false;
        if (impl_->stable && !(g.d_partial=g.dev_alloc<float>(size_t(Tmax)*K*L,err))) return false;
        if (!(g.d_latent_accum  = g.dev_alloc<float>((size_t)Tmax * L, err))) return false;
        if (!(g.d_latent_cpu_in = g.dev_alloc<float>((size_t)Tmax * L, err))) return false;
        if (!(g.d_latent_normed = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * L, err))) return false;
        if (!(g.d_moe_inter     = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * K * I, err))) return false;
        if(rank>=0 || impl_->split_fast){
            if(rank>=0 && opts.tp_pack && impl_->q8all){
                g.packed=g.dev_alloc<int8_t>(GpuCtx::stride*int(GpuCtx::Slot::Count),err);
                if(!g.packed)return false;
                g.pack_relu=opts.tp_pack_relu&&!impl_->low_bits;
            }
            impl_->mx_q8=opts.tp_mx_q8<0 ? (rank>=0 && impl_->q8all) : opts.tp_mx_q8==1;
            impl_->local_wide=opts.tp_local;
            impl_->pp_bf16=opts.tp_pp_bf16; impl_->stripes=opts.tp_stripes;
            auto& mx=g.mx_work;
            mx.tiles=g.dev_alloc<sm86::mx::Tile>((Tmax*K+15)/16+511,err);
            mx.inter=g.d_moe_inter; mx.partial=g.d_partial;
            if(!mx.tiles)return false;
            if(impl_->mx_q8){
                int blocks=6*(L+K*I)/32;
                mx.q=g.dev_alloc<sm86::mx::Q8>(blocks,err);
                mx.scales=g.dev_alloc<float>(blocks,err);
                if(!mx.q||!mx.scales)return false;
            }
            if(opts.tp_wy && Tmax>=64){
                g.wy_bytes=size_t((Tmax+31)/32)*cfg_.gdp_n_v_heads*sizeof(sm86::gdp::Block);
                g.arena_bytes=g.wy_bytes;
                if(opts.reclaim_prefill && opts.stage_min)g.arena_bytes+=2*g.slab_size*impl_->eb.total();
                g.wy_blocks=reinterpret_cast<sm86::gdp::Block*>(g.dev_alloc<uint8_t>(g.arena_bytes,err));
                if(!g.wy_blocks)return false;
                if(cublasCreate(&g.wy_handle)!=CUBLAS_STATUS_SUCCESS ||
                   cublasSetStream(g.wy_handle,g.stream)!=CUBLAS_STATUS_SUCCESS ||
                   cublasSetMathMode(g.wy_handle,CUBLAS_PEDANTIC_MATH)!=CUBLAS_STATUS_SUCCESS){
                    err="GDP WY handle setup failed";return false;
                }
            }
        }

        if (!(g.d_w1_ptrs  = g.dev_alloc<const uint8_t*>((size_t)Tmax * K, err))) return false;
        if (!(g.d_s1_ptrs  = g.dev_alloc<const uint8_t*>((size_t)Tmax * K, err))) return false;
        if (!(g.d_w2_ptrs  = g.dev_alloc<const uint8_t*>((size_t)Tmax * K, err))) return false;
        if (!(g.d_s2_ptrs  = g.dev_alloc<const uint8_t*>((size_t)Tmax * K, err))) return false;
        if (!(g.d_task_tok = g.dev_alloc<int32_t>((size_t)Tmax * K, err))) return false;
        if (!(g.d_task_wt  = g.dev_alloc<float>((size_t)Tmax * K, err))) return false;
        if (!(g.d_groups   = g.dev_alloc<GpuExpertGroup>((size_t)Tmax * K, err))) return false;

        NC_CUDA_CHECK(cudaMallocHost(&g.h_topk_ids, (size_t)Tmax * K * sizeof(int32_t)));
        if(impl_->stage_warm || impl_->cache_warm || impl_->cache_budget)
            NC_CUDA_CHECK(cudaMallocHost(&g.h_cache_map,512*sizeof(int)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_topk_wts, (size_t)Tmax * K * sizeof(float)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_latent_in, latent_words * sizeof(float)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_latent_cpu, (size_t)Tmax * L * sizeof(float)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_w1_ptrs, (size_t)Tmax * K * sizeof(void*)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_s1_ptrs, (size_t)Tmax * K * sizeof(void*)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_w2_ptrs, (size_t)Tmax * K * sizeof(void*)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_s2_ptrs, (size_t)Tmax * K * sizeof(void*)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_task_tok, (size_t)Tmax * K * sizeof(int32_t)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_task_wt, (size_t)Tmax * K * sizeof(float)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_groups, (size_t)Tmax * K * sizeof(GpuExpertGroup)));
        g.scratch=g.allocated;
        if(opts.split_profile){
            NC_CUDA_CHECK(cudaEventCreate(&g.hot_start));
            NC_CUDA_CHECK(cudaEventCreate(&g.hot_end));
        }

        size_t fb1 = 0;
        cudaMemGetInfo(&fb1, &tb);
        placement_.kv_state_gib[(size_t)gi] += (double)(fb0 - fb1) / (1024.0 * 1024.0 * 1024.0);
    }

    impl_->blocks.resize((size_t)n_blocks);
    impl_->gdp_states.resize((size_t)cfg_.num_gdp_layers);
    impl_->dsa_caches.resize((size_t)cfg_.num_dsa_layers);
    size_t total_ram_bytes = 0;

    for (int b = 0; b < n_blocks; ++b) {
        const auto& spec = cfg_.blocks[(size_t)b];
        int gi = gpu_of_block(b);
        auto& g = impl_->gpus[(size_t)gi];
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        size_t fb0 = 0, tb = 0;
        cudaMemGetInfo(&fb0, &tb);

        auto& bw = impl_->blocks[(size_t)b];
        bw.gpu_slot = gi;
        bw.spec = spec;
        if (b < (int)cvec.rows.size() && !cvec.rows[b].empty()) {
            const auto& row = cvec.rows[b];
            auto* data = g.dev_alloc<float>(row.size(), err);
            if (!data) return false;
            NC_CUDA_CHECK(cudaMemcpy(data, row.data(), row.size() * sizeof(float), cudaMemcpyHostToDevice));
            bw.d_cvec = data;
            bw.cvec_rank = int(row.size() / (H + 1));
        }
        if (impl_->is_gguf) {
            std::string bp = "blk." + std::to_string(b);
            if (!impl_->upload_bf16(g, bp + ".attn_norm.weight", H, bw.attn_norm, err)) return false;
            if (!impl_->load_wide_conn_gguf(g, bp, "attn", cfg_.wide_max_forget, bw.attn_conn, err)) return false;

            if (spec.mixer == MixerKind::GDP) {
                const int hh = cfg_.gdp_num_householder;
                const int nh = cfg_.gdp_n_v_heads;
                const int nkh = cfg_.gdp_n_qk_heads;
                auto unpermute_uhd = [&](uint16_t* dst_buf, const uint16_t* src_buf, int d_per_head, int n_h, int row_width) {
                    const size_t block_elems = (size_t)d_per_head * (size_t)row_width;
                    for (int h = 0; h < n_h; ++h) {
                        for (int u = 0; u < hh; ++u) {
                            const size_t src_idx = ((size_t)u * n_h + h) * block_elems;
                            const size_t dst_idx = ((size_t)h * hh + u) * block_elems;
                            std::memcpy(dst_buf + dst_idx, src_buf + src_idx, block_elems * sizeof(uint16_t));
                        }
                    }
                };
                {
                    const int total_N = cfg_.gdp_q_dim() + cfg_.gdp_k_dim() + cfg_.gdp_v_dim()
                                      + cfg_.gdp_o_dim() + nh + nh * hh;
                    std::vector<uint16_t> buf((size_t)total_N * (size_t)H);
                    size_t off = 0;
                    auto load_row_chunk = [&](const std::string& tname, int nrows) -> bool {
                        if (!impl_->gguf.read_bf16(tname, buf.data() + off * (size_t)H, (size_t)nrows * (size_t)H, err)) return false;
                        off += (size_t)nrows;
                        return true;
                    };
                    auto load_unperm_chunk = [&](const std::string& tname, int nrows, int n_h, int d_per_h) -> bool {
                        std::vector<uint16_t> raw_u((size_t)nrows * (size_t)H);
                        if (!impl_->gguf.read_bf16(tname, raw_u.data(), (size_t)nrows * (size_t)H, err)) return false;
                        unpermute_uhd(buf.data() + off * (size_t)H, raw_u.data(), d_per_h, n_h, H);
                        off += (size_t)nrows;
                        return true;
                    };
                    if (!load_row_chunk(bp + ".attn_q.weight", cfg_.gdp_q_dim())) return false;
                    if (!load_unperm_chunk(bp + ".attn_k.weight", cfg_.gdp_k_dim(), nkh, cfg_.gdp_qk_head_dim)) return false;
                    if (!load_unperm_chunk(bp + ".attn_v.weight", cfg_.gdp_v_dim(), nh, cfg_.gdp_v_head_dim)) return false;
                    if (!load_row_chunk(bp + ".attn_gate.weight", cfg_.gdp_o_dim())) return false;
                    if (!load_row_chunk(bp + ".ssm_alpha.weight", nh)) return false;
                    if (!load_unperm_chunk(bp + ".ssm_beta.weight", nh * hh, nh, 1)) return false;

                    bw.gdp.w_fused_in = NcLinearWeight{};
                    bw.gdp.w_fused_in.N = total_N;
                    bw.gdp.w_fused_in.K = H;
                    bw.gdp.w_fused_in.is_fp8 = false;
                    g.max_linear_elems = std::max(g.max_linear_elems, (size_t)total_N * (size_t)H);
                    g.max_linear_io    = std::max(g.max_linear_io, (size_t)(total_N + H));
                    bw.gdp.w_fused_in.bf16 = g.dev_alloc<__nv_bfloat16>((size_t)total_N * (size_t)H, err);
                    if (!bw.gdp.w_fused_in.bf16) return false;
                    NC_CUDA_CHECK(cudaMemcpy(bw.gdp.w_fused_in.bf16, buf.data(), (size_t)total_N * (size_t)H * 2, cudaMemcpyHostToDevice));
                    bw.gdp.has_fused_in = true;
                }
                const size_t dq4 = (size_t)cfg_.gdp_q_dim() * 4;
                const size_t dk4 = (size_t)cfg_.gdp_k_dim() * 4;
                const size_t dv4 = (size_t)cfg_.gdp_v_dim() * 4;
                std::vector<float> conv_f32(dq4 + dk4 + dv4);
                if (!impl_->gguf.read_f32(bp + ".ssm_conv1d.weight", conv_f32.data(), conv_f32.size(), err)) return false;
                auto upload_conv_slice = [&](size_t off, size_t cnt, int n_h, int d_per_h, bool unperm, __nv_bfloat16*& dst) -> bool {
                    dst = g.dev_alloc<__nv_bfloat16>(cnt, err);
                    if (!dst) return false;
                    std::vector<uint16_t> bf(cnt);
                    for (size_t i = 0; i < cnt; ++i) bf[i] = GgufDir::f32_to_bf16(conv_f32[off + i]);
                    if (unperm) {
                        std::vector<uint16_t> bf_unperm(cnt);
                        unpermute_uhd(bf_unperm.data(), bf.data(), d_per_h, n_h, 4);
                        NC_CUDA_CHECK(cudaMemcpy(dst, bf_unperm.data(), cnt * 2, cudaMemcpyHostToDevice));
                    } else {
                        NC_CUDA_CHECK(cudaMemcpy(dst, bf.data(), cnt * 2, cudaMemcpyHostToDevice));
                    }
                    return true;
                };
                if (!upload_conv_slice(0, dq4, nkh, cfg_.gdp_qk_head_dim, false, bw.gdp.q_conv1d)) return false;
                if (!upload_conv_slice(dq4, dk4, nkh, cfg_.gdp_qk_head_dim, true, bw.gdp.k_conv1d)) return false;
                if (!upload_conv_slice(dq4 + dk4, dv4, nh, cfg_.gdp_v_head_dim, true, bw.gdp.v_conv1d)) return false;
                {
                    std::vector<float> a_neg(cfg_.gdp_n_v_heads);
                    if (!impl_->gguf.read_f32(bp + ".ssm_a.weight", a_neg.data(), cfg_.gdp_n_v_heads, err)) return false;
                    for (int h = 0; h < cfg_.gdp_n_v_heads; ++h) {
                        a_neg[(size_t)h] = std::log(std::max(1e-30f, -a_neg[(size_t)h]));
                    }
                    bw.gdp.A_log = g.dev_alloc<float>(cfg_.gdp_n_v_heads, err);
                    if (!bw.gdp.A_log) return false;
                    NC_CUDA_CHECK(cudaMemcpy(bw.gdp.A_log, a_neg.data(), (size_t)cfg_.gdp_n_v_heads * sizeof(float), cudaMemcpyHostToDevice));
                }
                if (!impl_->upload_f32(g, bp + ".ssm_dt.bias", cfg_.gdp_n_v_heads, bw.gdp.dt_bias, err)) return false;
                if (!impl_->upload_bf16(g, bp + ".ssm_norm.weight", cfg_.gdp_o_dim(), bw.gdp.o_norm, err)) return false;
                if (!impl_->upload_linear(g, bp + ".attn_output.weight", H, cfg_.gdp_o_dim(), bw.gdp.wo, err)) return false;

                auto& gs = impl_->gdp_states[(size_t)spec.gdp_idx];
                if (!(gs.q_conv = g.dev_alloc<__nv_bfloat16>((size_t)cfg_.gdp_q_dim() * 3, err))) return false;
                if (!(gs.k_conv = g.dev_alloc<__nv_bfloat16>((size_t)cfg_.gdp_k_dim() * 3, err))) return false;
                if (!(gs.v_conv = g.dev_alloc<__nv_bfloat16>((size_t)cfg_.gdp_v_dim() * 3, err))) return false;
                if (!(gs.ssm    = g.dev_alloc<float>((size_t)cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim, err))) return false;
            } else {
                if (!impl_->load_dsa(g, bp, cfg_, bw.dsa, err)) return false;
                auto& dc = impl_->dsa_caches[(size_t)spec.dsa_idx];
                if (!(dc.k_cache     = g.dev_alloc<__nv_bfloat16>((size_t)opts.max_ctx * cfg_.head_dim, err))) return false;
                if (!(dc.v_cache     = g.dev_alloc<__nv_bfloat16>((size_t)opts.max_ctx * cfg_.head_dim, err))) return false;
                if (!(dc.idx_k_cache = g.dev_alloc<__nv_bfloat16>((size_t)opts.max_ctx * cfg_.dsa_head_dim, err))) return false;
            }

            if (spec.ffn == FfnKind::DENSE) {
                if (!impl_->upload_bf16(g, bp + ".ffn_norm.weight", H, bw.ffn_norm, err)) return false;
                if (!impl_->load_wide_conn_gguf(g, bp, "ffn", cfg_.wide_max_forget, bw.ffn_conn, err)) return false;
                if (!impl_->upload_linear(g, bp + ".ffn_up.weight", cfg_.hidden_dim, H, bw.dense.w1, err)) return false;
                if (!impl_->upload_linear(g, bp + ".ffn_down.weight", H, cfg_.hidden_dim, bw.dense.w2, err)) return false;
            } else if (spec.ffn == FfnKind::MOE) {
                if (!impl_->upload_bf16(g, bp + ".ffn_norm.weight", H, bw.ffn_norm, err)) return false;
                if (!impl_->load_wide_conn_gguf(g, bp, "ffn", cfg_.wide_max_forget, bw.ffn_conn, err)) return false;
                if (!impl_->load_moe_dense_only(g, bp, cfg_, true, bw.moe, err)) return false;
            }
        } else {
            std::string mpref = "layers." + std::to_string(spec.mixer_sublayer);

            if (!impl_->upload_bf16(g, mpref + ".attention_norm.weight", H, bw.attn_norm, err)) return false;
            if (!impl_->load_wide_conn(g, mpref + ".attention_connection", bw.attn_conn, err)) return false;

            if (spec.mixer == MixerKind::GDP) {
                std::string ap = mpref + ".attention";
                std::vector<std::pair<std::string, int>> gdp_items = {
                    {ap + ".wq.weight", cfg_.gdp_q_dim()},
                    {ap + ".wk.weight", cfg_.gdp_k_dim()},
                    {ap + ".wv.weight", cfg_.gdp_v_dim()},
                    {ap + ".wo_gate.weight", cfg_.gdp_o_dim()},
                    {ap + ".w_decay.weight", cfg_.gdp_n_v_heads},
                    {ap + ".w_beta.weight", cfg_.gdp_n_v_heads * cfg_.gdp_num_householder},
                };
                if (!impl_->try_upload_linear_stacked(g, gdp_items, H, bw.gdp.w_fused_in, bw.gdp.has_fused_in, err)) return false;
                if (!bw.gdp.has_fused_in) {
                    if (!impl_->upload_linear(g, ap + ".wq.weight", cfg_.gdp_q_dim(), H, bw.gdp.wq, err)) return false;
                    if (!impl_->upload_linear(g, ap + ".wk.weight", cfg_.gdp_k_dim(), H, bw.gdp.wk, err)) return false;
                    if (!impl_->upload_linear(g, ap + ".wv.weight", cfg_.gdp_v_dim(), H, bw.gdp.wv, err)) return false;
                    if (!impl_->upload_linear(g, ap + ".wo_gate.weight", cfg_.gdp_o_dim(), H, bw.gdp.wo_gate, err)) return false;
                    if (!impl_->upload_linear(g, ap + ".w_decay.weight", cfg_.gdp_n_v_heads, H, bw.gdp.w_decay, err)) return false;
                    if (!impl_->upload_linear(g, ap + ".w_beta.weight", cfg_.gdp_n_v_heads * cfg_.gdp_num_householder, H, bw.gdp.w_beta, err)) return false;
                }
                if (!impl_->upload_bf16(g, ap + ".q_conv1d.weight", (size_t)cfg_.gdp_q_dim() * 4, bw.gdp.q_conv1d, err)) return false;
                if (!impl_->upload_bf16(g, ap + ".k_conv1d.weight", (size_t)cfg_.gdp_k_dim() * 4, bw.gdp.k_conv1d, err)) return false;
                if (!impl_->upload_bf16(g, ap + ".v_conv1d.weight", (size_t)cfg_.gdp_v_dim() * 4, bw.gdp.v_conv1d, err)) return false;
                if (!impl_->upload_f32(g, ap + ".decay.A_log", cfg_.gdp_n_v_heads, bw.gdp.A_log, err)) return false;
                if (!impl_->upload_f32(g, ap + ".decay.dt_bias", cfg_.gdp_n_v_heads, bw.gdp.dt_bias, err)) return false;
                if (!impl_->upload_bf16(g, ap + ".o_norm.weight", cfg_.gdp_o_dim(), bw.gdp.o_norm, err)) return false;
                if (!impl_->upload_linear(g, ap + ".wo.weight", H, cfg_.gdp_o_dim(), bw.gdp.wo, err)) return false;

                auto& gs = impl_->gdp_states[(size_t)spec.gdp_idx];
                if (!(gs.q_conv = g.dev_alloc<__nv_bfloat16>((size_t)cfg_.gdp_q_dim() * 3, err))) return false;
                if (!(gs.k_conv = g.dev_alloc<__nv_bfloat16>((size_t)cfg_.gdp_k_dim() * 3, err))) return false;
                if (!(gs.v_conv = g.dev_alloc<__nv_bfloat16>((size_t)cfg_.gdp_v_dim() * 3, err))) return false;
                if (!(gs.ssm    = g.dev_alloc<float>((size_t)cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim, err))) return false;
                if (opts.load_mtp) {
                    if (!(gs.q_conv_hist = g.dev_alloc<__nv_bfloat16>((size_t)(rank>=0?6:4) * cfg_.gdp_q_dim() * 3, err))) return false;
                    if (!(gs.k_conv_hist = g.dev_alloc<__nv_bfloat16>((size_t)(rank>=0?6:4) * cfg_.gdp_k_dim() * 3, err))) return false;
                    if (!(gs.v_conv_hist = g.dev_alloc<__nv_bfloat16>((size_t)(rank>=0?6:4) * cfg_.gdp_v_dim() * 3, err))) return false;
                    if (!(gs.ssm_hist    = g.dev_alloc<float>((size_t)(rank>=0?6:4) * cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim, err))) return false;
                }
            } else {
                if (!impl_->load_dsa(g, mpref + ".attention", cfg_, bw.dsa, err)) return false;
                auto& dc = impl_->dsa_caches[(size_t)spec.dsa_idx];
                if (!(dc.k_cache     = g.dev_alloc<__nv_bfloat16>((size_t)opts.max_ctx * cfg_.head_dim, err))) return false;
                if (!(dc.v_cache     = g.dev_alloc<__nv_bfloat16>((size_t)opts.max_ctx * cfg_.head_dim, err))) return false;
                if (!(dc.idx_k_cache = g.dev_alloc<__nv_bfloat16>((size_t)opts.max_ctx * cfg_.dsa_head_dim, err))) return false;
            }

            if (spec.ffn == FfnKind::DENSE) {
                std::string fpref = "layers." + std::to_string(spec.ffn_sublayer);
                if (!impl_->upload_bf16(g, fpref + ".ffn_norm.weight", H, bw.ffn_norm, err)) return false;
                if (!impl_->load_wide_conn(g, fpref + ".ffn_connection", bw.ffn_conn, err)) return false;
                if (!impl_->upload_linear(g, fpref + ".ffn.ffn.w1.weight", cfg_.hidden_dim, H, bw.dense.w1, err)) return false;
                if (!impl_->upload_linear(g, fpref + ".ffn.ffn.w2.weight", H, cfg_.hidden_dim, bw.dense.w2, err)) return false;
            } else if (spec.ffn == FfnKind::MOE) {
                std::string fpref = "layers." + std::to_string(spec.ffn_sublayer);
                if (!impl_->upload_bf16(g, fpref + ".ffn_norm.weight", H, bw.ffn_norm, err)) return false;
                if (!impl_->load_wide_conn(g, fpref + ".ffn_connection", bw.ffn_conn, err)) return false;
                if (!impl_->load_moe_dense_only(g, fpref, cfg_, true, bw.moe, err)) return false;
            }
        }

        size_t fb1 = 0;
        cudaMemGetInfo(&fb1, &tb);
        placement_.dense_gib[(size_t)gi] += (double)(fb0 - fb1) / (1024.0 * 1024.0 * 1024.0);
        g.block_bytes=g.allocated-g.scratch;
    }

    {
        auto& gl = impl_->gpus[(size_t)(n_gpus - 1)];
        NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
        size_t fb0 = 0, tb = 0;
        cudaMemGetInfo(&fb0, &tb);

        if (impl_->is_gguf) {
            if (!impl_->upload_f32_inv_sigmoid(gl, "hc_head_read.weight", 3, gl.d_readout_logit, err)) return false;
            if (!impl_->upload_bf16(gl, "output_norm.weight", H, gl.d_final_norm_w, err)) return false;
        } else {
            if (!impl_->upload_f32(gl, "wide_residual_readout.read_logit", 3, gl.d_readout_logit, err)) return false;
            if (!impl_->upload_bf16(gl, "norm.weight", H, gl.d_final_norm_w, err)) return false;
        }
        if (!impl_->upload_linear(gl, "output.weight", cfg_.vocab_size/(rank>=0?4:1), H, gl.output_w, err)) return false;
        if (!(gl.d_final_h      = gl.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
        if (!(gl.d_saved_last_h = gl.dev_alloc<__nv_bfloat16>(H, err))) return false;
        if (!(gl.d_logits       = gl.dev_alloc<float>((size_t)4 * cfg_.vocab_size, err))) return false;
        if (!(gl.d_argmax_id    = gl.dev_alloc<int32_t>(6*33, err))) return false;
        if (!(gl.d_argmax_val   = gl.dev_alloc<float>(6*33, err))) return false;
        gl.head_bytes=gl.allocated-gl.block_bytes-gl.scratch;

        if (opts.load_mtp && cfg_.has_mtp && !impl_->is_gguf && impl_->st.find("mtp_linear.weight")) {
            auto& m = impl_->mtp;
            m.gpu_slot = n_gpus - 1;
            if (!impl_->upload_bf16(gl, "mtp_norm_e.weight", H, m.norm_e, err)) return false;
            if (!impl_->upload_bf16(gl, "mtp_norm_h.weight", H, m.norm_h, err)) return false;
            if (!impl_->upload_linear(gl, "mtp_linear.weight", H, 2 * H, m.linear, err)) return false;
            if (!impl_->upload_bf16(gl, "mtp_norm.weight", H, m.final_norm, err)) return false;
            if (!impl_->upload_bf16(gl, "mtp_layers.0.attention_norm.weight", H, m.attn_norm, err)) return false;
            if (!impl_->load_dsa(gl, "mtp_layers.0.attention", cfg_, m.dsa, err)) return false;
            if (!impl_->upload_bf16(gl, "mtp_layers.0.ffn_norm.weight", H, m.ffn_norm, err)) return false;
            if (!impl_->load_moe_dense_only(gl, "mtp_layers.0", cfg_, false, m.moe, err)) return false;
            if (!(m.cache.k_cache     = gl.dev_alloc<__nv_bfloat16>((size_t)opts.max_ctx * cfg_.head_dim, err))) return false;
            if (!(m.cache.v_cache     = gl.dev_alloc<__nv_bfloat16>((size_t)opts.max_ctx * cfg_.head_dim, err))) return false;
            if (!(m.cache.idx_k_cache = gl.dev_alloc<__nv_bfloat16>((size_t)opts.max_ctx * cfg_.dsa_head_dim, err))) return false;
            if (!(gl.d_mtp_concat     = gl.dev_alloc<__nv_bfloat16>((size_t)Tmax * 2 * H, err))) return false;
            if (!(gl.d_mtp_x          = gl.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
            if (!(gl.d_mtp_res        = gl.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
            m.loaded = true;
            placement_.mtp_loaded = true;
            gl.draft_bytes=gl.allocated-gl.block_bytes-gl.scratch-gl.head_bytes;
        }

        size_t fb1 = 0;
        cudaMemGetInfo(&fb1, &tb);
        placement_.dense_gib[(size_t)(n_gpus - 1)] += (double)(fb0 - fb1) / (1024.0 * 1024.0 * 1024.0);
    }

    // Allocate reusable FP8 dequant scratch (sm_80+ when FP8 present) OR Turing sm_75 FP16 TC prefill scratch
    for (int gi = 0; gi < n_gpus; ++gi) {
        auto& g = impl_->gpus[(size_t)gi];
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        size_t need = 0;
        if (!g.has_bf16_tc) {
            need = g.max_linear_elems + (size_t)Tmax * g.max_linear_io;
        } else if (g.max_fp8_elems > 0) {
            need = g.max_fp8_elems;
        }
        if (need > 0) {
            if (!(g.d_fp8_deq = g.dev_alloc<__nv_bfloat16>(need, err))) return false;
        }
    }

    if (impl_->stable && impl_->sk_expert_count) {
        err="stable mode requires all MXFP4 experts"; return false;
    }
    int peer_slots_per_layer = 0;
    if (opts.peer_device >= 0) {
        if (n_gpus != 1 || opts.peer_device == opts.gpu_ids[0]) {
            err = "Asymmetric --peer-device requires --gpus 1 and peer_device != primary gpu_id";
            return false;
        }
        int dev_count = 0;
        NC_CUDA_CHECK(cudaGetDeviceCount(&dev_count));
        if (opts.peer_device >= dev_count) {
            err = "Invalid --peer-device " + std::to_string(opts.peer_device) + " (only " + std::to_string(dev_count) + " CUDA devices)";
            return false;
        }
        auto& p = impl_->peer;
        p.dev_id = opts.peer_device;
        p.sm_version = nc_device_sm_version(p.dev_id);
        cudaDeviceProp prop{};
        NC_CUDA_CHECK(cudaGetDeviceProperties(&prop, p.dev_id));
        p.dev_name = prop.name;
        NC_CUDA_CHECK(cudaSetDevice(p.dev_id));
        NC_CUDA_CHECK(cudaStreamCreateWithFlags(&p.stream, cudaStreamNonBlocking));
        NC_CUDA_CHECK(cudaEventCreateWithFlags(&p.done_ev, cudaEventDisableTiming));

        const size_t max_tasks = (size_t)Tmax * (size_t)K;
        if (!(p.d_latent_in       = p.dev_alloc<__nv_bfloat16>((size_t)Tmax * L, err))) return false;
        if (!(p.d_moe_inter       = p.dev_alloc<__nv_bfloat16>(max_tasks * I, err))) return false;
        if (!(p.d_latent_accum    = p.dev_alloc<float>((size_t)Tmax * L, err))) return false;
        if (!(p.d_w1_ptrs         = p.dev_alloc<const uint8_t*>(max_tasks, err))) return false;
        if (!(p.d_s1_ptrs         = p.dev_alloc<const uint8_t*>(max_tasks, err))) return false;
        if (!(p.d_w2_ptrs         = p.dev_alloc<const uint8_t*>(max_tasks, err))) return false;
        if (!(p.d_s2_ptrs         = p.dev_alloc<const uint8_t*>(max_tasks, err))) return false;
        if (!(p.d_task_tok        = p.dev_alloc<int32_t>(max_tasks, err))) return false;
        if (!(p.d_task_wt         = p.dev_alloc<float>(max_tasks, err))) return false;
        if (!(p.d_groups          = p.dev_alloc<GpuExpertGroup>(max_tasks, err))) return false;
        if (!(p.d_blocks_finished = p.dev_alloc<int>(1, err))) return false;
        NC_CUDA_CHECK(cudaMemset(p.d_blocks_finished, 0, sizeof(int)));

        NC_CUDA_CHECK(cudaMallocHost(&p.h_latent_in_bf16, (size_t)Tmax * L * sizeof(__nv_bfloat16)));
        NC_CUDA_CHECK(cudaMallocHost(&p.h_w1_ptrs, max_tasks * sizeof(void*)));
        NC_CUDA_CHECK(cudaMallocHost(&p.h_s1_ptrs, max_tasks * sizeof(void*)));
        NC_CUDA_CHECK(cudaMallocHost(&p.h_w2_ptrs, max_tasks * sizeof(void*)));
        NC_CUDA_CHECK(cudaMallocHost(&p.h_s2_ptrs, max_tasks * sizeof(void*)));
        NC_CUDA_CHECK(cudaMallocHost(&p.h_task_tok, max_tasks * sizeof(int32_t)));
        NC_CUDA_CHECK(cudaMallocHost(&p.h_task_wt, max_tasks * sizeof(float)));
        NC_CUDA_CHECK(cudaMallocHost(&p.h_groups, max_tasks * sizeof(GpuExpertGroup)));

        // Portable mapped host memory accessible from BOTH Peer GPU and Primary GPU (zero-P2P WDDM safe!)
        NC_CUDA_CHECK(cudaHostAlloc((void**)&p.h_latent_out, (size_t)Tmax * L * sizeof(float),
                                    cudaHostAllocPortable | cudaHostAllocMapped));
        NC_CUDA_CHECK(cudaHostAlloc((void**)&p.h_done_flag, sizeof(uint32_t),
                                    cudaHostAllocPortable | cudaHostAllocMapped));
        *p.h_done_flag = 0;
        p.seq = 0;
        NC_CUDA_CHECK(cudaHostGetDevicePointer(&p.d_latent_out_peer, (void*)p.h_latent_out, 0));
        NC_CUDA_CHECK(cudaHostGetDevicePointer(&p.d_done_flag_peer, (void*)p.h_done_flag, 0));
        NC_CUDA_CHECK(cudaSetDevice(impl_->gpus[0].dev_id));
        NC_CUDA_CHECK(cudaHostGetDevicePointer(&p.d_latent_out_main, (void*)p.h_latent_out, 0));
        NC_CUDA_CHECK(cudaHostGetDevicePointer(&p.d_done_flag_main, (void*)p.h_done_flag, 0));

        NC_CUDA_CHECK(cudaSetDevice(p.dev_id));
        size_t p_free = 0, p_tot = 0;
        cudaMemGetInfo(&p_free, &p_tot);
        size_t p_reserve = (size_t)(opts.vram_reserve_gib * 1024.0 * 1024.0 * 1024.0);
        size_t p_avail = (p_free > p_reserve) ? (p_free - p_reserve) : 0;
        int n_moe_total = cfg_.num_moe_layers + (impl_->mtp.loaded ? 1 : 0);
        if (n_moe_total > 0) {
            peer_slots_per_layer = (int)(p_avail / ((size_t)n_moe_total * impl_->eb.total()));
            peer_slots_per_layer = std::min(peer_slots_per_layer, cfg_.num_experts);
        }
        placement_.peer_device = p.dev_id;
        placement_.peer_slots_per_moe = peer_slots_per_layer;
        placement_.peer_direct_signal = impl_->peer_direct_signal;
    }

    if(opts.graphs){
        NC_CUDA_CHECK(cudaMallocHost(&impl_->host_pos,sizeof(int)));
        for(auto& g:impl_->gpus){
            NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
            if(opts.split_pipe) NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.consumed,cudaEventDisableTiming));
            NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.handoff,cudaEventDisableTiming));
            if(!(g.live_pos=g.dev_alloc<int>(1,err)))return false;
        }
        for(int i=0;i<n_gpus;i++) for(int j=0;j<n_gpus;j++) if(i!=j){
            auto& a=impl_->gpus[i]; auto& b=impl_->gpus[j];
            NC_CUDA_CHECK(cudaSetDevice(a.dev_id));
            int can=0;
            NC_CUDA_CHECK(cudaDeviceCanAccessPeer(&can,a.dev_id,b.dev_id));
            if(can){
                auto rc=cudaDeviceEnablePeerAccess(b.dev_id,0);
                if(rc==cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
                else if(rc!=cudaSuccess){can=0;cudaGetLastError();}
            }
            if(!can || !probe_direction(a.dev_id,b.dev_id,(unsigned*)a.d_streams,(unsigned*)b.d_streams)){
                std::fprintf(stderr,"[wave] P2P probe failed %d->%d, eager host bridge\n",i,j);
                opts_.graphs=false;
                impl_->p2p_ok=false;
                std::fill(impl_->p2p_pair.begin(),impl_->p2p_pair.end(),false);
            }
        }
    }
    int total_vram_exp = 0;
    int total_peer_exp = 0;
    int total_moe_exp = cfg_.num_moe_layers * cfg_.num_experts + (impl_->mtp.loaded ? cfg_.num_experts : 0);
    for (int gi = 0; gi < n_gpus; ++gi) {
        auto& g = impl_->gpus[(size_t)gi];
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        if(opts.stage_min){
            for(int i=0;i<2;i++){
                g.slab[i]=opts.reclaim_prefill ?
                    reinterpret_cast<uint8_t*>(g.wy_blocks)+g.wy_bytes+i*g.slab_size*impl_->eb.total() :
                    g.dev_alloc<uint8_t>(g.slab_size*impl_->eb.total(),err);
                if(!g.slab[i])return false;
                NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.ready[i],cudaEventDisableTiming));
                NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.used[i],cudaEventDisableTiming));
            }
        }
        size_t free_b = 0, tot_b = 0;
        cudaMemGetInfo(&free_b, &tot_b);

        std::vector<MoeLayerWeights*> gpu_moes;
        for (int b = placement_.block_start[(size_t)gi]; b < placement_.block_end[(size_t)gi]; ++b) {
            if (impl_->blocks[(size_t)b].spec.ffn == FfnKind::MOE) gpu_moes.push_back(&impl_->blocks[(size_t)b].moe);
        }
        int trunk=int(gpu_moes.size());
        bool has_draft=impl_->mtp.loaded && impl_->mtp.gpu_slot==gi;
        if(has_draft)gpu_moes.push_back(&impl_->mtp.moe);

        size_t reserve_b = (size_t)(opts.vram_reserve_gib * 1024.0 * 1024.0 * 1024.0);
        size_t avail_b = (free_b > reserve_b) ? (free_b - reserve_b) : 0;
        if (opts.vram_experts_cap_gib >= 0.0) {
            size_t cap_b = (size_t)(opts.vram_experts_cap_gib * 1024.0 * 1024.0 * 1024.0);
            avail_b = std::min(avail_b, cap_b);
        }
        int slots_per_layer = 0;
        bool separate=has_draft && opts.draft_slots>=0;
        if(separate){
            bool draft_spare=impl_->cache_budget && opts.draft_slots>0 && opts.draft_slots<cfg_.num_experts;
            size_t bytes=size_t(opts.draft_slots+int(draft_spare))*impl_->eb.total();
            if(bytes>avail_b){err="not enough memory for draft slots";return false;}
            avail_b-=bytes;
        }
        int requested=gi==n_gpus-1 && opts.last_slots>=0 ? opts.last_slots : opts.fixed_slots;
        int uniform=int(gpu_moes.size())-int(separate);
        if (uniform) {
            slots_per_layer = (int)(avail_b / ((size_t)uniform * impl_->eb.total()));
            // Charge a spare to partial layers only. Do not round away
            // the spare before handling a fixed 511-slot request.
            if(impl_->cache_budget && slots_per_layer>0 &&
               (slots_per_layer<cfg_.num_experts || (requested>=0 && requested<cfg_.num_experts)))
                --slots_per_layer;
            slots_per_layer=std::min(slots_per_layer,cfg_.num_experts);
        }
        if(requested>=0 && uniform){
            if (!impl_->stable || slots_per_layer<requested){
                err="fixed slots require stable mode; available on GPU "+std::to_string(gi)+": "+std::to_string(slots_per_layer); return false;
            }
            slots_per_layer=requested;
        }
        int extra=opts.reclaim_prefill ? SplitArena::extra(g.arena_bytes,impl_->eb.total(),trunk,slots_per_layer) : 0;
        int borrowed_layer=0;
        if(impl_->split_fast && !opts.quiet)std::fprintf(stderr,
            "[split] gpu=%d trunk=%d fixed=%d decode=%d draft=%d reserve=%zu\n",gi,trunk,
            slots_per_layer,slots_per_layer+extra,has_draft?(separate?opts.draft_slots:slots_per_layer):0,reserve_b);
        if(rank>=0 && slots_per_layer!=512){err="TP4 requires 512 resident experts";return false;}
        placement_.vram_slots_per_moe[(size_t)gi] = slots_per_layer;
        for (auto* mp : gpu_moes) {
            if(extra && mp!=&impl_->mtp.moe){
                mp->borrowed=reinterpret_cast<uint8_t*>(g.wy_blocks)+borrowed_layer++*extra*impl_->eb.total();
                mp->refill.resize(extra);
            }
            int resident=(separate && mp==&impl_->mtp.moe)?opts.draft_slots:slots_per_layer;
            if (!impl_->load_moe_experts_placed(g, *mp, cfg_, resident, opts_.promote_thresh, err,
                                                (gi == 0 && impl_->peer.active()) ? &impl_->peer : nullptr,
                                                (gi == 0 && impl_->peer.active()) ? peer_slots_per_layer : 0)) {
                return false;
            }
            if(impl_->split_fast && mp->vram_slots<cfg_.num_experts){
                if ((opts.split_early_cpu || opts.route_packet) && !g.route_host) {
                    NC_CUDA_CHECK(cudaHostAlloc(&g.route_host, sizeof(sm86::ahead::Packet), cudaHostAllocMapped));
                    NC_CUDA_CHECK(cudaHostGetDevicePointer(&g.route_device, g.route_host, 0));
                }
                mp->device_map=g.dev_alloc<int>(cfg_.num_experts,err);
                if(!mp->device_map)return false;
                NC_CUDA_CHECK(cudaMemcpy(mp->device_map,mp->expert_to_slot.data(),
                    cfg_.num_experts*sizeof(int),cudaMemcpyHostToDevice));
                if(mp->borrowed){
                    mp->decode_slots=mp->expert_to_slot;
                    for(int j=0;j<extra;j++)mp->decode_slots[mp->refill[j]]=512+j;
                    mp->decode_map=g.dev_alloc<int>(cfg_.num_experts,err);
                    if(!mp->decode_map)return false;
                    NC_CUDA_CHECK(cudaMemcpy(mp->decode_map,mp->decode_slots.data(),
                                              cfg_.num_experts*sizeof(int),cudaMemcpyHostToDevice));
                }
            }
            if ((impl_->cache_budget && mp->adaptive) ||
                (opts_.promote_thresh > 0 && !mp->pinned_mxfp4_no_host)) {
                NC_CUDA_CHECK(cudaEventCreateWithFlags(&mp->promo_ev, cudaEventDisableTiming));
            }
            total_vram_exp += mp->vram_slots;
            total_peer_exp += mp->peer_vram_slots;
            total_ram_bytes += mp->host_arena_bytes;
            placement_.expert_vram_gib[(size_t)gi] += (double)(mp->slot_to_expert.size() * impl_->eb.total()) / (1024.0 * 1024.0 * 1024.0);
            placement_.peer_expert_vram_gib += (double)((size_t)mp->peer_vram_slots * impl_->eb.total()) / (1024.0 * 1024.0 * 1024.0);
        }
        if(opts.split_profile){
            int gdp=0,dsa=0;
            for(int b=placement_.block_start[gi];b<placement_.block_end[gi];b++)
                (impl_->blocks[b].spec.mixer==MixerKind::GDP ? gdp : dsa)++;
            size_t kv=size_t(opts.max_ctx)*(2*cfg_.head_dim+cfg_.dsa_head_dim)*2;
            size_t recurrent=size_t(gdp)*(6*cfg_.gdp_conv_dim()+4*cfg_.gdp_n_v_heads*cfg_.gdp_v_head_dim*cfg_.gdp_qk_head_dim);
            size_t history=opts.load_mtp ? recurrent*4 : 0;
            NC_CUDA_CHECK(cudaMemGetInfo(&free_b,&tot_b));
            std::fprintf(stderr,"[bytes] gpu=%d scratch=%zu wy=%zu slab=%zu blocks=%zu kv=%zu recurrent=%zu history=%zu head=%zu draft=%zu draft_kv=%zu allocated=%zu used=%zu free=%zu\n",
                gi,g.scratch,g.wy_bytes,opts.stage_min?2*g.slab_size*impl_->eb.total():size_t(0),
                g.block_bytes,dsa*kv,recurrent,history,g.head_bytes,g.draft_bytes,has_draft?kv:size_t(0),
                g.allocated,tot_b-free_b,free_b);
        }
    }
    if(opts_.graphs && total_vram_exp!=total_moe_exp){
        opts_.graphs=false;
        std::fprintf(stderr,"[wave] partial placement: eager fallback\n");
    }
    placement_.total_vram_experts = total_vram_exp;
    placement_.total_peer_experts = total_peer_exp;
    placement_.total_moe_experts = total_moe_exp;
    placement_.expert_ram_gib = (double)total_ram_bytes / (1024.0 * 1024.0 * 1024.0);

    if(opts_.graphs){
        for(int i=0;i<n_gpus;i++) if(i==0 || (i==n_gpus-1 && impl_->mtp.loaded)){
            auto& g=impl_->gpus[i];
            NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
            if(!(g.table=g.dev_alloc<__nv_bfloat16>(emb_elems,err)) ||
               !(g.token_ids=g.dev_alloc<int>(Tmax,err)))return false;
            NC_CUDA_CHECK(cudaMemcpy(g.table,impl_->tok_embeddings.get(),emb_elems*2,cudaMemcpyHostToDevice));
        }
    }
    int expected_low=impl_->low_bits?224+64*int(impl_->low_trunk)+int(impl_->low_head):0;
    if(impl_->low_count!=expected_low){
        err="unexpected low-bit matrix count "+std::to_string(impl_->low_count);return false;
    }
    if (q!="bf16" && (impl_->fp8_linear_count!=(impl_->quant_a?104:0) ||
        impl_->q8_count+impl_->low_count!=(impl_->q8all?104+(impl_->mtp.loaded?13:0):0)+(impl_->quant_b?280:0)+(impl_->quant_c?1:0))) {
        err="unexpected packed matrix count"; return false;
    }
    if (!opts.quiet && (impl_->stable || q!="bf16")) std::fprintf(stderr,"[wave] quant=%s q8=%d fp8=%d stable=%d\n",
        q.c_str(),impl_->q8_count,impl_->fp8_linear_count,int(impl_->stable));
    impl_->cpu_pool = std::make_unique<CpuMxfp4Pool>(opts.cpu_threads,impl_->stable,opts.cpu_q8);
    if (opts.specter && !opts.quiet) {
        std::fprintf(stderr, "[specter] enabled: defer=%d burst=%d,%d ahead=%d inflight=%d pipe=%d gdp_segments=1 prefill_seed=1\n",
                     impl_->specter_defer_mode, impl_->specter_draft_k_cold, impl_->specter_draft_k_warm,
                     impl_->specter_ahead, impl_->specter_inflight, impl_->specter_pipe_mode);
    }
    reset_state();

    double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (!opts.quiet) {
        std::fprintf(stderr, "[nc] Loaded in %.2fs | CPU=%d thr (mxfp4=%s, sk=%s) | FP8_linears=%d | SK_experts=%d | P2P=%d | overlap=%d | promote=%d | MTP=%d\n",
                     load_s, impl_->cpu_pool->num_threads(), active_mxfp4_cpu_isa(), strata::quant::sk::active_sk_isa(),
                     impl_->fp8_linear_count, impl_->sk_expert_count, (int)impl_->p2p_ok,
                     (int)opts.shortcut_overlap, opts_.promote_thresh, (int)impl_->mtp.loaded);
        for (int gi = 0; gi < n_gpus; ++gi) {
            const auto& g = impl_->gpus[(size_t)gi];
            std::fprintf(stderr, "[nc]   GPU %d (%s, sm_%d %s, blocks %d..%d): dense=%.2f GiB, kv+scratch=%.2f GiB, experts=%.2f GiB (%d/%d slots/MoE = %.1f%%)\n",
                         opts.gpu_ids[(size_t)gi], g.dev_name.c_str(), g.sm_version, g.has_bf16_tc ? "BF16-TC" : "FP16-TC",
                         placement_.block_start[(size_t)gi], placement_.block_end[(size_t)gi] - 1,
                         placement_.dense_gib[(size_t)gi], placement_.kv_state_gib[(size_t)gi],
                         placement_.expert_vram_gib[(size_t)gi],
                         placement_.vram_slots_per_moe[(size_t)gi], cfg_.num_experts,
                         100.0 * placement_.vram_slots_per_moe[(size_t)gi] / cfg_.num_experts);
        }
        if (impl_->peer.active()) {
            std::fprintf(stderr, "[nc]   Peer GPU %d (%s, sm_%d, direct_signal=%d): experts=%.2f GiB (%d/%d slots/MoE = %.1f%%)\n",
                         impl_->peer.dev_id, impl_->peer.dev_name.c_str(), impl_->peer.sm_version,
                         (int)impl_->peer_direct_signal, placement_.peer_expert_vram_gib,
                         placement_.peer_slots_per_moe, cfg_.num_experts,
                         100.0 * placement_.peer_slots_per_moe / cfg_.num_experts);
        }
        std::fprintf(stderr, "[nc]   Total VRAM experts: %d/%d (%.1f%%, peer=%d) | Host RAM experts: %.2f GiB\n",
                     total_vram_exp + total_peer_exp, total_moe_exp,
                     100.0 * (total_vram_exp + total_peer_exp) / total_moe_exp,
                     total_peer_exp, placement_.expert_ram_gib);
    }
    return true;
}

void NcEngine::reset_state() {
    cur_pos_ = 0;
    if(tp_){for(auto& e:tp_->ranks)e.reset_state();return;}
    for (int b = 0; b < (int)impl_->blocks.size(); ++b) {
        const auto& bw = impl_->blocks[(size_t)b];
        auto& g = impl_->gpus[(size_t)bw.gpu_slot];
        cudaSetDevice(g.dev_id);
        if (bw.spec.mixer == MixerKind::GDP) {
            auto& gs = impl_->gdp_states[(size_t)bw.spec.gdp_idx];
            cudaMemsetAsync(gs.q_conv, 0, (size_t)cfg_.gdp_q_dim() * 3 * 2, g.stream);
            cudaMemsetAsync(gs.k_conv, 0, (size_t)cfg_.gdp_k_dim() * 3 * 2, g.stream);
            cudaMemsetAsync(gs.v_conv, 0, (size_t)cfg_.gdp_v_dim() * 3 * 2, g.stream);
            cudaMemsetAsync(gs.ssm, 0, (size_t)cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim * sizeof(float), g.stream);
        }
    }
    if (impl_->mtp.loaded) impl_->mtp.pos = 0;
    for (auto& g : impl_->gpus) {
        cudaSetDevice(g.dev_id);
        cudaStreamSynchronize(g.stream);
    }
}

bool NcEngine::forward_tokens(const int* token_ids, int T,
                              bool need_full_logits,
                              std::vector<float>* out_last_logits,
                              int* out_greedy_id,
                              std::string& err) {
    if (T <= 0) return true;
    if (cur_pos_ + T > opts_.max_ctx) {
        err = "context overflow: pos=" + std::to_string(cur_pos_) + " + T=" + std::to_string(T) +
              " > max_ctx=" + std::to_string(opts_.max_ctx);
        return false;
    }

    if(tp_)return tp_->forward(*this,token_ids,T,0,nullptr,need_full_logits?out_last_logits:nullptr,out_greedy_id,err);
    if(!impl_->phase(T,stats_,err))return false;
    impl_->prefill=T>4;
    if(impl_->prefill && impl_->cache_warm){
        for(auto& b:impl_->blocks) if(b.moe.adaptive)b.moe.adaptive->prompt.fill(0);
        if(impl_->mtp.moe.adaptive)impl_->mtp.moe.adaptive->prompt.fill(0);
    }
    if(!impl_->prefill && !impl_->record_gdp_hist) {
        impl_->specter_step_h2d = 0;
        if(impl_->cache_budget) impl_->admissions.begin(impl_->cache_budget);
    }
    const bool do_dump = !opts_.dump_taps_dir.empty() && !impl_->taps_dumped;
    const bool pipe = opts_.split_pipe && opts_.graphs && !do_dump && T>opts_.max_chunk;
    // Keep all asynchronous token transfers immutable until the last stage drains.
    int* prompt = reinterpret_cast<int*>(impl_->h_emb_stage);
    if(pipe)for(int i=0;i<T;i++)prompt[i]=token_ids[i]>=0 && token_ids[i]<cfg_.vocab_size ? token_ids[i]:0;
    int done = 0;
    while (done < T) {
        int chunk = std::min(T - done, opts_.max_chunk);
        bool is_last_chunk = (done + chunk == T);
        const int H = cfg_.dim;
        const int R = cfg_.num_residuals;
        const int n_gpus = (int)impl_->gpus.size();

        auto& g0=impl_->gpus.front();
        auto& gl=impl_->gpus.back();
        bool verify=impl_->record_gdp_hist && T==4;
        // A one-row adaptive verifier records GDP history and must not
        // replay the ordinary one-row graph (which also updates draft state).
        bool graph=opts_.graphs && !do_dump && ((T==1 && !impl_->record_gdp_hist) || verify) &&
                   !(cur_pos_+1<128 && cur_pos_+T>=128) &&
                   !(cur_pos_<cfg_.dsa_topk && cur_pos_+T>cfg_.dsa_topk);
        int slot=(verify?3:0)+(cur_pos_+chunk>cfg_.dsa_topk?2:(cur_pos_+chunk>=128?1:0));
        auto& executable=impl_->steps[slot];
        if(!pipe)for(int t=0;t<chunk;t++){
            int tid=token_ids[done+t];
            if(tid<0||tid>=cfg_.vocab_size)tid=0;
            if(g0.table) reinterpret_cast<int*>(impl_->h_emb_stage)[t]=tid;
            else std::memcpy(impl_->h_emb_stage+size_t(t)*H,impl_->tok_embeddings.get()+size_t(tid)*H,H*2);
        }
        NC_CUDA_CHECK(cudaSetDevice(g0.dev_id));
        if(graph)*impl_->host_pos=cur_pos_;
        if(!graph || !executable) {
        if(graph) {
            NC_CUDA_CHECK(cudaStreamBeginCapture(g0.stream,cudaStreamCaptureModeThreadLocal));
            impl_->capturing_step=true;
        }
        if(g0.table){
            NC_CUDA_CHECK(cudaMemcpyAsync(g0.token_ids,prompt+(pipe?done:0),chunk*sizeof(int),cudaMemcpyHostToDevice,g0.stream));
            gather_emb<<<dim3((H+255)/256,chunk),256,0,g0.stream>>>(g0.table,g0.token_ids,g0.d_emb_in,H);
        }else{
            NC_CUDA_CHECK(cudaMemcpyAsync(g0.d_emb_in,impl_->h_emb_stage,
                size_t(chunk)*H*2,cudaMemcpyHostToDevice,g0.stream));
        }
        nc_embed_to_wide_streams(g0.d_emb_in, g0.d_streams, chunk, H, R, g0.stream);
        {
            cudaError_t ke = cudaGetLastError();
            if (ke == cudaErrorNoKernelImageForDevice) {
                err = "No CUDA kernel image compiled for GPU " + std::to_string(g0.dev_id) + " (" + g0.dev_name +
                      ", sm_" + std::to_string(g0.sm_version) + "). Rebuild with -DCMAKE_CUDA_ARCHITECTURES=" +
                      std::to_string(g0.sm_version);
                return false;
            } else if (ke != cudaSuccess) {
                err = std::string("CUDA launch error: ") + cudaGetErrorString(ke);
                return false;
            }
        }

        if (do_dump && done == 0) {
            std::filesystem::create_directories(opts_.dump_taps_dir);
            impl_->dump_bf16_as_f32_device(0, g0.d_emb_in, (size_t)chunk * H, opts_.dump_taps_dir + "/embed.bin");
        }

        for (int gi = 0; gi < n_gpus; ++gi) {
            auto& g = impl_->gpus[(size_t)gi];
            NC_CUDA_CHECK(cudaSetDevice(g.dev_id));

            if (gi > 0) {
                auto& gprev = impl_->gpus[(size_t)(gi - 1)];
                size_t sbytes = (size_t)chunk * R * H * sizeof(float);
                if(graph || pipe){
                    NC_CUDA_CHECK(cudaSetDevice(gprev.dev_id));
                    NC_CUDA_CHECK(cudaEventRecord(gprev.handoff,gprev.stream));
                    NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
                    NC_CUDA_CHECK(cudaStreamWaitEvent(g.stream,gprev.handoff,0));
                    NC_CUDA_CHECK(cudaMemcpyAsync(g.d_streams,gprev.d_streams,sbytes,cudaMemcpyDeviceToDevice,g.stream));
                    if(pipe){
                        // Source may reuse its activation buffer as soon as the peer read completes.
                        NC_CUDA_CHECK(cudaEventRecord(g.consumed,g.stream));
                        NC_CUDA_CHECK(cudaSetDevice(gprev.dev_id));
                        NC_CUDA_CHECK(cudaStreamWaitEvent(gprev.stream,g.consumed,0));
                        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
                    }
                } else if (impl_->p2p_pair[(size_t)gi]) {
                    cudaSetDevice(gprev.dev_id);
                    cudaStreamSynchronize(gprev.stream);
                    cudaSetDevice(g.dev_id);
                    NC_CUDA_CHECK(cudaMemcpyPeerAsync(g.d_streams, g.dev_id, gprev.d_streams, gprev.dev_id, sbytes, g.stream));
                } else {
                    cudaSetDevice(gprev.dev_id);
                    cudaStreamSynchronize(gprev.stream);
                    NC_CUDA_CHECK(cudaMemcpy(impl_->h_streams_bridge, gprev.d_streams, sbytes, cudaMemcpyDeviceToHost));
                    cudaSetDevice(g.dev_id);
                    NC_CUDA_CHECK(cudaMemcpyAsync(g.d_streams, impl_->h_streams_bridge, sbytes, cudaMemcpyHostToDevice, g.stream));
                }
            }

            if(graph) NC_CUDA_CHECK(cudaMemcpyAsync(g.live_pos,impl_->host_pos,sizeof(int),cudaMemcpyHostToDevice,g.stream));
            const int b0 = placement_.block_start[(size_t)gi];
            const int b1 = placement_.block_end[(size_t)gi];
            for (int b = b0; b < b1; ++b) {
                auto& bw = impl_->blocks[(size_t)b];
                const auto& spec = bw.spec;
                Impl::MoeDispatchPlan moe_plan;

                const bool specter_pipe = opts_.specter && impl_->split_fast && !impl_->prefill &&
                                          chunk <= 4 && spec.ffn == FfnKind::MOE &&
                                          bw.moe.device_map && g.route_device &&
                                          opts_.shortcut_overlap && !opts_.hint_sink;
                MoeLayerWeights* specter_future_moe = nullptr;
                if (specter_pipe) {
                    // Only launch lookahead router kernels when target future layer is free AND USB4 has a free slot!
                    if (!impl_->specter_defer_mode && impl_->specter_ahead > 0 && impl_->cache_budget > 0) {
                        for (int j = b + 1; j < b1; ++j) {
                            auto& future = impl_->blocks[j];
                            if (future.spec.ffn != FfnKind::MOE || !future.moe.device_map ||
                                future.spec.moe_idx != spec.moe_idx + impl_->specter_ahead) continue;
                            auto* fpol = future.moe.adaptive.get();
                            if (fpol && fpol->pending < 0) {
                                bool cold = fpol->sp_is_cold_regime();
                                int eff_cap = impl_->cache_budget;
                                int eff_in = cold ? impl_->specter_inflight : 1;
                                if (impl_->specter_step_h2d < eff_cap && Impl::can_submit_h2d(g, eff_in)) {
                                    auto& fm = future.moe;
                                    moe_plan.target = future.spec.moe_idx;
                                    specter_future_moe = &fm;
                                    nc_wide_read_rmsnorm(g.d_streams, fm.d_shortcut_read_logit,
                                        fm.shortcut_pre_norm, g.d_shortcut, chunk, H, R, cfg_.norm_eps, g.stream);
                                    nc_linear_f32(g.cublas, g.d_shortcut, fm.gate, g.d_router_logits, chunk, g.d_fp8_deq, g.stream);
                                    nc_moe_router_topk(g.d_router_logits, fm.router_biases, g.d_task_tok, g.d_task_wt,
                                        chunk, cfg_.num_experts, 10, 1.f, cfg_.router_bias_in_score_space, g.stream);
                                }
                            }
                            break;
                        }
                    }
                    nc_wide_read_rmsnorm(g.d_streams, bw.moe.d_shortcut_read_logit,
                                         bw.moe.shortcut_pre_norm, g.d_shortcut,
                                         chunk, H, R, cfg_.norm_eps, g.stream);
                    impl_->specter_enqueue_moe(g, bw.moe, cfg_, g.d_shortcut, chunk, stats_, moe_plan);
                    if (moe_plan.layer_pipe_mode != 2)
                        impl_->specter_dispatch_cpu_and_prefetch(g, bw.moe, cfg_, chunk, stats_, moe_plan, specter_future_moe);
                } else if (spec.ffn == FfnKind::MOE) {
                    if (opts_.hint_sink && bw.moe.device_map && chunk<=4) {
                        // Predict before this MoE runs. Reuse scratch only until the
                        // real shortcut projection overwrites it. No cross-device reads.
                        for (int j=b+1; j<b1; ++j) {
                            auto& future = impl_->blocks[j];
                            if (future.spec.ffn != FfnKind::MOE || !future.moe.device_map ||
                                future.spec.moe_idx != spec.moe_idx + opts_.hint_ahead) continue;
                            auto& m = future.moe;
                            moe_plan.target = future.spec.moe_idx;
                            nc_wide_read_rmsnorm(g.d_streams, m.d_shortcut_read_logit,
                                m.shortcut_pre_norm, g.d_shortcut, chunk, H, R, cfg_.norm_eps, g.stream);
                            nc_linear_f32(g.cublas, g.d_shortcut, m.gate, g.d_router_logits, chunk, g.d_fp8_deq, g.stream);
                            nc_moe_router_topk(g.d_router_logits, m.router_biases, g.d_task_tok, g.d_task_wt,
                                chunk, cfg_.num_experts, 10, 1.f, cfg_.router_bias_in_score_space, g.stream);
                            break;
                        }
                    }
                    nc_wide_read_rmsnorm(g.d_streams, bw.moe.d_shortcut_read_logit,
                                         bw.moe.shortcut_pre_norm, g.d_shortcut,
                                         chunk, H, R, cfg_.norm_eps, g.stream);
                    impl_->begin_moe_routed(g, bw.moe, cfg_, g.d_shortcut, chunk,
                                            opts_.shortcut_overlap, opts_.promote_thresh,
                                            stats_, moe_plan);
                    if (moe_plan.target >= 0) {
                        for (int r=0; r<chunk; ++r) {
                            NcExpertHint hint{moe_plan.target, opts_.hint_ahead, r};
                            std::copy_n(g.route_host->predicted + 10*r, 10, hint.ids);
                            std::copy_n(g.route_host->score + 10*r, 10, hint.confidence);
                            opts_.hint_sink(opts_.hint_context, hint);
                        }
                    }
                }

                // GDP has no position-dependent host arguments. Capture only this
                // GPU island, outside routing, peer handoffs and the CPU join.
                bool segment=(opts_.split_segments || opts_.specter) && chunk<=4 && !do_dump && spec.mixer==MixerKind::GDP;
                int key=8*b+2*(chunk-1)+int(impl_->record_gdp_hist);
                auto* exec=segment ? &g.segments[key] : nullptr;
                if(!exec || !*exec){
                if(exec)NC_CUDA_CHECK(cudaStreamBeginCapture(g.stream,cudaStreamCaptureModeThreadLocal));
                nc_wide_read_rmsnorm(g.d_streams, bw.attn_conn.d_read_logit,
                                     bw.attn_norm, g.d_normed,
                                     chunk, H, R, cfg_.norm_eps, g.stream);
                if (spec.mixer == MixerKind::GDP) {
                    impl_->run_gdp_mixer(g, bw.gdp, impl_->gdp_states[(size_t)spec.gdp_idx],
                                         cfg_, g.d_normed, g.d_mixer_out, chunk);
                } else {
                    impl_->run_dsa_mixer(g, bw.dsa, impl_->dsa_caches[(size_t)spec.dsa_idx],
                                         cfg_, g.d_normed, g.d_mixer_out, cur_pos_, chunk);
                }

                nc_wide_write(g.d_streams, g.d_mixer_out, nullptr,
                              bw.attn_conn.d_write_logit, bw.attn_conn.d_ret_logit,
                              cfg_.wide_max_forget, chunk, H, R, g.stream);
                bw.project_streams(g.d_streams, chunk, H, R, g.stream);
                if(exec){
                    cudaGraph_t dag=nullptr;
                    NC_CUDA_CHECK(cudaStreamEndCapture(g.stream,&dag));
                    auto rc=cudaGraphInstantiate(exec,dag,nullptr,nullptr,0);
                    cudaGraphDestroy(dag);
                    NC_CUDA_CHECK(rc);
                }
                }
                if(exec)NC_CUDA_CHECK(cudaGraphLaunch(*exec,g.stream));

                if (spec.ffn == FfnKind::DENSE) {
                    nc_wide_read_rmsnorm(g.d_streams, bw.ffn_conn.d_read_logit,
                                         bw.ffn_norm, g.d_ffn_in,
                                         chunk, H, R, cfg_.norm_eps, g.stream);
                    nc_linear(g.cublas, g.d_ffn_in, bw.dense.w1, g.d_dense_inter, chunk, g.d_fp8_deq, g.stream);
                    nc_clamped_relu2_inplace(g.d_dense_inter, (int64_t)chunk * cfg_.hidden_dim, cfg_.clamp_scale, g.stream);
                    nc_linear(g.cublas, g.d_dense_inter, bw.dense.w2, g.d_ffn_out, chunk, g.d_fp8_deq, g.stream);
                    nc_wide_write(g.d_streams, g.d_ffn_out, nullptr,
                                  bw.ffn_conn.d_write_logit, bw.ffn_conn.d_ret_logit,
                                  cfg_.wide_max_forget, chunk, H, R, g.stream);
                    bw.project_streams(g.d_streams, chunk, H, R, g.stream);
                } else if (specter_pipe) {
                    nc_wide_read_rmsnorm(g.d_streams, bw.ffn_conn.d_read_logit,
                                         bw.ffn_norm, g.d_ffn_in,
                                         chunk, H, R, cfg_.norm_eps, g.stream);
                    nc_linear(g.cublas, g.d_ffn_in, bw.moe.shared_w1, g.d_shared_inter, chunk, g.d_fp8_deq, g.stream);
                    nc_clamped_relu2_inplace(g.d_shared_inter, (int64_t)chunk * cfg_.expert_hidden_dim, cfg_.clamp_scale, g.stream);
                    nc_linear(g.cublas, g.d_shared_inter, bw.moe.shared_w2, g.d_shared_out, chunk, g.d_fp8_deq, g.stream);
                    if (moe_plan.layer_pipe_mode == 2)
                        impl_->specter_dispatch_cpu_and_prefetch(g, bw.moe, cfg_, chunk, stats_, moe_plan, specter_future_moe);
                    impl_->specter_finish_moe(g, bw.moe, cfg_, g.d_routed_out, chunk, stats_, moe_plan);
                    nc_wide_write(g.d_streams, g.d_routed_out, g.d_shared_out,
                                  bw.ffn_conn.d_write_logit, bw.ffn_conn.d_ret_logit,
                                  cfg_.wide_max_forget, chunk, H, R, g.stream);
                    bw.project_streams(g.d_streams, chunk, H, R, g.stream);
                } else if (spec.ffn == FfnKind::MOE) {
                    nc_wide_read_rmsnorm(g.d_streams, bw.ffn_conn.d_read_logit,
                                         bw.ffn_norm, g.d_ffn_in,
                                         chunk, H, R, cfg_.norm_eps, g.stream);
                    impl_->finish_moe_routed(g, bw.moe, cfg_, g.d_ffn_in,
                                             g.d_shared_out, g.d_routed_out,
                                             chunk, opts_.shortcut_overlap, stats_, moe_plan);
                    nc_wide_write(g.d_streams, g.d_routed_out, g.d_shared_out,
                                  bw.ffn_conn.d_write_logit, bw.ffn_conn.d_ret_logit,
                                  cfg_.wide_max_forget, chunk, H, R, g.stream);
                    bw.project_streams(g.d_streams, chunk, H, R, g.stream);
                }

                if (do_dump && done == 0 && (b < cfg_.num_blocks())) {
                    char fn[256];
                    std::snprintf(fn, sizeof(fn), "%s/block_%02d_streams.bin", opts_.dump_taps_dir.c_str(), b);
                    impl_->dump_f32_device(gi, g.d_streams, (size_t)chunk * R * H, fn);
                }
            }
        }

        NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
        if (opts_.specter && impl_->specter_defer_mode && !impl_->prefill) {
            impl_->flush_specter_draft_admits(gl, stats_);
        }
        nc_wide_read_rmsnorm(gl.d_streams, gl.d_readout_logit,
                             gl.d_final_norm_w, gl.d_final_h,
                             chunk, H, R, cfg_.norm_eps, gl.stream);

        // If MTP is loaded and this is a multi-token prefill, populate MTP KV cache in ONE batched pass
        // including the boundary pair (token[done], prev_chunk_last_h) when done > 0!
        if (impl_->mtp.loaded && T > 1) {
            if (done > 0 && impl_->mtp.pos < opts_.max_ctx) {
                impl_->pipe_ids=pipe?prompt+done:nullptr;
                impl_->run_mtp_step(gl, cfg_, token_ids[done], gl.d_saved_last_h,
                                    nullptr, opts_.shortcut_overlap, 0, stats_);
            }
            int mtp_batch = std::min(chunk - 1, opts_.max_ctx - impl_->mtp.pos);
            if (mtp_batch > 0) {
                // Without a device embedding table, trunk and draft share a
                // pinned host buffer. A fully resident MoE has no router D2H
                // fence. Finish reading the buffer before either side rewrites it.
                bool shared_stage=impl_->split_fast && !gl.table && mtp_batch>1 &&
                                  !impl_->mtp.moe.device_map;
                if(shared_stage && placement_.total_moe_experts==placement_.total_vram_experts){
                    NC_CUDA_CHECK(cudaSetDevice(g0.dev_id));
                    NC_CUDA_CHECK(cudaStreamSynchronize(g0.stream));
                    NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
                }
                impl_->pipe_ids=pipe?prompt+done+1:nullptr;
                impl_->run_mtp_batch(gl, cfg_, token_ids + done + 1, gl.d_final_h,
                                     mtp_batch, nullptr, opts_.shortcut_overlap, 0, stats_);
                if(shared_stage && !is_last_chunk)NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
            }
        }

        impl_->pipe_ids=nullptr;
        // Always save last trunk hidden state of this chunk (for next chunk MTP boundary + next decode step)
        const __nv_bfloat16* last_h = gl.d_final_h + (size_t)(chunk - 1) * H;
        cudaMemcpyAsync(gl.d_saved_last_h, last_h, (size_t)H * 2, cudaMemcpyDeviceToDevice, gl.stream);

        if(graph){
            nc_linear_f32(gl.cublas,gl.d_final_h,gl.output_w,gl.d_logits,chunk,gl.d_fp8_deq,gl.stream);
            for(int i=0;i<chunk;i++)
                nc_argmax_f32(gl.d_logits+size_t(i)*cfg_.vocab_size,cfg_.vocab_size,gl.d_argmax_id+i,gl.d_argmax_val+i,gl.stream);
            if(n_gpus>1) {
                NC_CUDA_CHECK(cudaEventRecord(gl.handoff,gl.stream));
                NC_CUDA_CHECK(cudaSetDevice(g0.dev_id));
                NC_CUDA_CHECK(cudaStreamWaitEvent(g0.stream,gl.handoff,0));
            }
            cudaGraph_t dag=nullptr;
            impl_->capturing_step=false;
            NC_CUDA_CHECK(cudaStreamEndCapture(g0.stream,&dag));
            auto rc=cudaGraphInstantiate(&executable,dag,nullptr,nullptr,0);
            cudaGraphDestroy(dag);
            NC_CUDA_CHECK(rc);
        }
        } else {
            uint64_t hits=uint64_t(chunk)*cfg_.num_moe_layers*cfg_.num_experts_per_tok;
            stats_.total_expert_lookups+=hits;
            stats_.vram_expert_hits+=hits;
        }
        if(graph){
            NC_CUDA_CHECK(cudaGraphLaunch(executable,g0.stream));
            ++impl_->replays[slot];
            NC_CUDA_CHECK(cudaStreamSynchronize(g0.stream));
            NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
        }
        impl_->verify_ready=graph && verify;
        cur_pos_+=chunk;
        const auto* final_row=gl.d_final_h+size_t(chunk-1)*H;
        done += chunk;

        if (is_last_chunk) {
            if (do_dump) {
                impl_->dump_bf16_as_f32_device(n_gpus - 1, gl.d_final_h, (size_t)chunk * H,
                                               opts_.dump_taps_dir + "/final_norm.bin");
                impl_->taps_dumped = true;
            }

            if (!graph && (need_full_logits || out_greedy_id != nullptr)) {
                nc_linear_f32(gl.cublas, final_row, gl.output_w, gl.d_logits, 1, gl.d_fp8_deq, gl.stream);
            }

            if (need_full_logits && out_last_logits) {
                out_last_logits->resize((size_t)cfg_.vocab_size);
                NC_CUDA_CHECK(cudaMemcpyAsync(out_last_logits->data(), gl.d_logits,
                                              (size_t)cfg_.vocab_size * sizeof(float),
                                              cudaMemcpyDeviceToHost, gl.stream));
                NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
                if (out_greedy_id) {
                    int best = 0;
                    float bv = (*out_last_logits)[0];
                    for (int i = 1; i < cfg_.vocab_size; ++i) {
                        if ((*out_last_logits)[(size_t)i] > bv) { bv = (*out_last_logits)[(size_t)i]; best = i; }
                    }
                    *out_greedy_id = best;
                }
            } else if (out_greedy_id) {
                if(!graph) nc_argmax_f32(gl.d_logits, cfg_.vocab_size, gl.d_argmax_id, gl.d_argmax_val, gl.stream);
                if (opts_.specter && gl.h_argmax_pin) {
                    NC_CUDA_CHECK(cudaMemcpyAsync(gl.h_argmax_pin, gl.d_argmax_id, sizeof(int32_t), cudaMemcpyDeviceToHost, gl.stream));
                    NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
                    *out_greedy_id = gl.h_argmax_pin[0];
                } else {
                    NC_CUDA_CHECK(cudaMemcpyAsync(out_greedy_id, gl.d_argmax_id, sizeof(int32_t), cudaMemcpyDeviceToHost, gl.stream));
                    NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
                }
            } else {
                NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
            }
        }
    }
    return true;
}

bool NcEngine::set_mtp_floor(float floor) {
    if(!impl_->split_fast || !impl_->mtp.loaded || opts_.graphs || !(floor>=0 && floor<=1))return false;
    opts_.mtp_floor=floor;
    return true;
}

bool NcEngine::step_mtp_greedy(int last_token, int depth, std::vector<int>& out_tokens, std::string& err) {
    out_tokens.clear();
    if(tp_ && placement_.mtp_loaded && depth>0 && cur_pos_<opts_.max_ctx-1)
        return tp_->forward(*this,&last_token,1,std::min({depth,5,opts_.max_chunk-1,opts_.max_ctx-cur_pos_-1}),&out_tokens,nullptr,nullptr,err);
    return step_split(last_token,depth,out_tokens,err,nullptr);
}

bool NcEngine::step_split(int last_token,int depth,std::vector<int>& out_tokens,
                          std::string& err,std::vector<float>* first_logits) {
    if (!impl_->mtp.loaded || depth <= 0 || (impl_->split_fast && cur_pos_>=opts_.max_ctx-1)) {
        int nxt = 0;
        if (!forward_tokens(&last_token, 1, false, nullptr, &nxt, err)) return false;
        out_tokens.push_back(nxt);
        return true;
    }
    depth = impl_->split_fast ? std::min({depth,3,opts_.max_ctx-cur_pos_-1}) : std::min(depth,3); // history holds 1 + 3 = 4 positions

    const int H = cfg_.dim;
    auto& gl = impl_->gpus[(size_t)impl_->mtp.gpu_slot];
    auto& m = impl_->mtp;
    NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));

    const int saved_pos = cur_pos_;
    const int saved_mtp_pos = m.pos;
    if(!impl_->phase(1,stats_,err))return false;
    NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
    using Clock=std::chrono::steady_clock;
    auto start=opts_.split_profile ? Clock::now() : Clock::time_point{};

    // 1. Draft `depth` tokens sequentially using 1-layer MTP head
    impl_->prefill=false;
    impl_->specter_step_h2d = 0;
    if(impl_->cache_budget)impl_->admissions.begin(impl_->cache_budget);
    std::vector<int> draft_ids;
    draft_ids.reserve((size_t)depth);
    int cur_tok = last_token;
    __nv_bfloat16* cur_h = gl.d_saved_last_h;

    for (int d = 0; d < depth; ++d) {
        if (m.pos >= opts_.max_ctx) break;
        impl_->run_mtp_step(gl, cfg_, cur_tok, cur_h, gl.d_final_h,
                            opts_.shortcut_overlap, opts_.promote_thresh, stats_);
        cur_h = gl.d_final_h;
        nc_linear_f32(gl.cublas, gl.d_final_h, gl.output_w, gl.d_logits, 1, gl.d_fp8_deq, gl.stream);
        nc_argmax_f32(gl.d_logits, cfg_.vocab_size, gl.d_argmax_id, gl.d_argmax_val, gl.stream);
        int pair[2]={};
        if(opts_.mtp_floor>0){
            draft_sum<<<32,256,0,gl.stream>>>(gl.d_logits,cfg_.vocab_size,gl.d_argmax_val);
            draft_probability<<<1,32,0,gl.stream>>>(gl.d_argmax_val,gl.d_argmax_id);
        }
        if (opts_.specter && gl.h_argmax_pin) {
            NC_CUDA_CHECK(cudaMemcpyAsync(gl.h_argmax_pin, gl.d_argmax_id, opts_.mtp_floor>0?sizeof(pair):sizeof(int),
                                          cudaMemcpyDeviceToHost, gl.stream));
            NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
            pair[0] = gl.h_argmax_pin[0];
            if (opts_.mtp_floor > 0) pair[1] = gl.h_argmax_pin[1];
        } else {
            NC_CUDA_CHECK(cudaMemcpyAsync(pair,gl.d_argmax_id,opts_.mtp_floor>0?sizeof(pair):sizeof(int),
                                          cudaMemcpyDeviceToHost,gl.stream));
            NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
        }
        int pred=pair[0];
        float probability;
        std::memcpy(&probability,pair+1,sizeof(float));
        if(!draft_allowed(probability,opts_.mtp_floor))break;
        draft_ids.push_back(pred);
        cur_tok = pred;
    }

    // 2. SINGLE batched trunk verify pass on [last_token, draft_0, ..., draft_{k-1}] recording on-device GDP history!
    bool old_mtp_flag = m.loaded;
    m.loaded = false;
    impl_->record_gdp_hist = true;
    std::vector<int> verify_in;
    verify_in.push_back(last_token);
    for (int d : draft_ids) verify_in.push_back(d);
    const int Vlen = (int)verify_in.size();
    auto draft_end=opts_.split_profile ? Clock::now() : Clock::time_point{};
    auto misses=stats_.cpu_expert_misses, groups=stats_.cpu_groups;
    double hot=stats_.hot_ms;
    ++stats_.widths[Vlen-1];

    // Pass out_greedy_id=nullptr to skip redundant lm_head read inside forward_tokens!
    bool ok = forward_tokens(verify_in.data(), Vlen, false, nullptr, nullptr, err);
    impl_->record_gdp_hist = false;
    m.loaded = old_mtp_flag;
    if (!ok) return false;

    // 3. Exact greedy verification over all Vlen<=4 verify positions in ONE single batched lm_head read!
    NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
    if(!impl_->verify_ready){
    nc_linear_f32(gl.cublas, gl.d_final_h, gl.output_w, gl.d_logits, Vlen, gl.d_fp8_deq, gl.stream);
    for (int i = 0; i < Vlen; ++i) {
        nc_argmax_f32(gl.d_logits + (size_t)i * cfg_.vocab_size, cfg_.vocab_size,
                      gl.d_argmax_id + i, gl.d_argmax_val + i, gl.stream);
    }
    }
    if(first_logits){
        first_logits->resize(cfg_.vocab_size);
        NC_CUDA_CHECK(cudaMemcpyAsync(first_logits->data(),gl.d_logits,
            size_t(cfg_.vocab_size)*sizeof(float),cudaMemcpyDeviceToHost,gl.stream));
    }
    std::vector<int> target_ids((size_t)Vlen);
    if (opts_.specter && gl.h_argmax_pin && Vlen <= 8) {
        NC_CUDA_CHECK(cudaMemcpyAsync(gl.h_argmax_pin, gl.d_argmax_id, (size_t)Vlen * sizeof(int32_t), cudaMemcpyDeviceToHost, gl.stream));
        NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
        for (int i = 0; i < Vlen; ++i) target_ids[(size_t)i] = gl.h_argmax_pin[i];
    } else {
        NC_CUDA_CHECK(cudaMemcpyAsync(target_ids.data(), gl.d_argmax_id, (size_t)Vlen * sizeof(int32_t), cudaMemcpyDeviceToHost, gl.stream));
        NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
    }
    if(opts_.split_profile){
        stats_.draft_ms+=std::chrono::duration<double,std::milli>(draft_end-start).count();
        double ms=std::chrono::duration<double,std::milli>(Clock::now()-draft_end).count();
        stats_.verify_ms+=ms;
        if(Vlen==4){
            ++stats_.four_windows;
            stats_.four_misses+=stats_.cpu_expert_misses-misses;
            stats_.four_groups+=stats_.cpu_groups-groups;
            stats_.four_hot_ms+=stats_.hot_ms-hot;
            stats_.four_verify_ms+=ms;
        }
    }

    int accepted = 0;
    // The teacher supplies the next token. Commit one target row even on agreement.
    if(first_logits)out_tokens.push_back(target_ids.front());
    else for (int d = 0; d < (int)draft_ids.size(); ++d) {
        // Match TP4: emit EOS but leave it unconsumed. Otherwise the next
        // chat turn starts at a different batch boundary than ordinary Base.
        if (impl_->split_fast && target_ids[d]==2) {
            out_tokens.push_back(2);
            break;
        }
        if (target_ids[(size_t)d] == draft_ids[(size_t)d]) {
            out_tokens.push_back(draft_ids[(size_t)d]);
            accepted++;
        } else {
            out_tokens.push_back(target_ids[(size_t)d]);
            break;
        }
    }
    if (!first_logits && accepted == (int)draft_ids.size()) {
        out_tokens.push_back(target_ids[(size_t)draft_ids.size()]);
    }

    stats_.mtp_drafted += (uint64_t)draft_ids.size();
    stats_.mtp_accepted += (uint64_t)accepted;
    stats_.mtp_steps += 1;

    // 4. ZERO-REPLAY on-device GDP state rollback to exact index `accepted` (10 microseconds D2D!)
    if (accepted < (int)draft_ids.size()) {
        const size_t q_sz = (size_t)cfg_.gdp_q_dim() * 3;
        const size_t k_sz = (size_t)cfg_.gdp_k_dim() * 3;
        const size_t v_sz = (size_t)cfg_.gdp_v_dim() * 3;
        const size_t s_sz = (size_t)cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim;
        for (int b = 0; b < (int)impl_->blocks.size(); ++b) {
            const auto& bw = impl_->blocks[(size_t)b];
            if (bw.spec.mixer != MixerKind::GDP) continue;
            auto& g = impl_->gpus[(size_t)bw.gpu_slot];
            cudaSetDevice(g.dev_id);
            auto& gs = impl_->gdp_states[(size_t)bw.spec.gdp_idx];
            cudaMemcpyAsync(gs.q_conv, gs.q_conv_hist + (size_t)accepted * q_sz, q_sz * 2, cudaMemcpyDeviceToDevice, g.stream);
            cudaMemcpyAsync(gs.k_conv, gs.k_conv_hist + (size_t)accepted * k_sz, k_sz * 2, cudaMemcpyDeviceToDevice, g.stream);
            cudaMemcpyAsync(gs.v_conv, gs.v_conv_hist + (size_t)accepted * v_sz, v_sz * 2, cudaMemcpyDeviceToDevice, g.stream);
            cudaMemcpyAsync(gs.ssm,    gs.ssm_hist    + (size_t)accepted * s_sz, s_sz * 4, cudaMemcpyDeviceToDevice, g.stream);
        }
        if (opts_.graphs) {
            auto& root=impl_->gpus.front();
            for (size_t r=1;r<impl_->gpus.size();++r) {
                auto& g=impl_->gpus[r];
                NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
                NC_CUDA_CHECK(cudaEventRecord(g.handoff,g.stream));
                NC_CUDA_CHECK(cudaSetDevice(root.dev_id));
                NC_CUDA_CHECK(cudaStreamWaitEvent(root.stream,g.handoff,0));
            }
        }
        cur_pos_ = saved_pos + accepted + 1;
        NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
        cudaMemcpyAsync(gl.d_saved_last_h, gl.d_final_h + (size_t)accepted * H, (size_t)H * 2, cudaMemcpyDeviceToDevice, gl.stream);
        m.pos = saved_mtp_pos + accepted + 1;
    } else {
        // All drafts accepted + bonus token! Fill the 1 missing MTP KV slot for draft_{depth-1} so MTP cache stays 100% contiguous!
        NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
        // At K=0 the rejected draft already appended the one committed
        // input to the draft KV. Do not roll it back or run it twice.
        m.pos = saved_mtp_pos + std::max(accepted,1);
        if (m.pos < opts_.max_ctx && accepted > 0) {
            impl_->run_mtp_step(gl, cfg_, draft_ids.back(), gl.d_final_h + (size_t)(accepted - 1) * H,
                                gl.d_mtp_x, impl_->split_fast && opts_.shortcut_overlap, 0, stats_);
        }
        // d_saved_last_h already points to gl.d_final_h[accepted] (last row of verify_in)!
    }
    return true;
}

}  // namespace strata::nemochonk
