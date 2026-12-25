// Included only by smart_cache.cu. One graph request per layer. No graph
// node waits for a promotion: a late copy simply misses another round.
#pragma once
#include "strata/hy4flash_gguf/attention.hpp"
#include "strata/hy4flash_gguf/own.hpp"
#include "strata/hy4flash_gguf/own_decode.hpp"
#include "strata/hy4flash_gguf/smart_policy.hpp"
#include "strata/hy4flash_gguf/window.hpp"
#include "lowbit.hpp"
#include "swiglu_math.hpp"
#ifdef STRATA_HY41_SM86_MOE
#include "hy41_moe.hpp"
#endif
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdexcept>

namespace strata::hy4_flash::smart {
constexpr int width = 1536;
constexpr int max_blocks = 64;
constexpr int rows = kWindowEntries;
constexpr int values = kWindowTokens*width;
constexpr size_t act_stride = own::act_row_size(width);
using Slot = int16_t;

struct Frame {
    int32_t ids[rows], index[rows];
    float weights[rows];
    union {
        float input[values];
        own::ActBlock packed[values/32];
    };
};
// Single sequential trunk stream. GPU -> host input and host -> GPU result
// are on different cache lines; the mailbox cannot be reused until the join.
struct alignas(64) Mail {
    volatile uint32_t request, error;
    int block, tokens;
    uint32_t applied, masks[kWindowTokens];
    alignas(64) volatile uint32_t cpu_done, peer_done;
    alignas(64) volatile uint32_t patch[max_blocks];
    alignas(64) Frame frame;
    alignas(64) uint16_t partial[values];
    alignas(64) float cold[rows*width];
    alignas(64) float peer_sum[values];
};

struct Work {
    Frame frame;
    float repeated[rows*width], gate[rows*width], up[rows*width];
    alignas(16) uint8_t xq[own::act_size(width,rows)], hq[own::act_size(width,rows)];
    int32_t index[rows], prefill[experts];
};

// The staging interface takes int32 indices. Leave unpublished fills in
// their spare slots and never advance the answer policy on a prompt.
__global__ void expand_slots(const Slot* map, int32_t* out) {
    out[threadIdx.x]=map[threadIdx.x];
}

// Q8_1 with ties to even and independently rounded scale and sum.
// The CPU consumes ActBlock, the device products consume planar bytes.
__device__ inline void quant_group(float v, own::ActBlock* host, uint8_t* image, int g) {
    const int lane=threadIdx.x&31;
    float peak=fabsf(v);
    for (int s=16;s;s>>=1) peak=fmaxf(peak,__shfl_xor_sync(~0u,peak,s));
    const bool active=peak>=own::kActFlush;
    const float d=active ? __fdiv_rn(peak,127.f) : 0.f;
    const int q=active ? __float2int_rn(__fmul_rn(v,__fdiv_rn(127.f,peak))) : 0;
    int sum=q;
    for (int s=16;s;s>>=1) sum+=__shfl_xor_sync(~0u,sum,s);
    if (host) host->q[lane]=int8_t(q);
    if (image) image[32*g+lane]=uint8_t(q);
    if (!lane) {
        const float scale=__half2float(__float2half_rn(d));
        const float total=__half2float(__float2half_rn(__fmul_rn(d,float(sum))));
        if (host) { host->d=scale; host->s=total; }
        if (image) {
            auto* scales=reinterpret_cast<float*>(image+width);
            scales[g]=scale;
            scales[width/32+g]=total;
        }
    }
}

__global__ void expand_q81(const own::ActBlock* input, uint8_t* xq, const int32_t* index) {
    const int r=blockIdx.y;
    if (index[r]<0) return;
    const int i=blockIdx.x*blockDim.x+threadIdx.x, g=i/32;
    const auto& a=input[(r/kWindowTopK)*(width/32)+g];
    auto* row=xq+r*act_stride;
    row[i]=uint8_t(a.q[i%32]);
    if (!(i%32)) {
        auto* scales=reinterpret_cast<float*>(row+width);
        scales[g]=a.d;
        scales[width/32+g]=a.s;
    }
}

__global__ void hidden_q81(const float* gate, const float* up, float limit, uint8_t* hq, const int32_t* index) {
    const int r=blockIdx.y;
    if (index[r]<0) return;
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    float g=gate[r*width+i], u=up[r*width+i];
    if (limit>0.f) {
        g=fminf(g,limit);
        u=fmaxf(-limit,fminf(u,limit));
    }
    quant_group(__fmul_rn(own::own_silu(g),u),nullptr,hq+r*act_stride,i/32);
}

// The spare slot never appears in the map until all three planes have
// landed. A single block owns the patch and every lookup for this layer.
__global__ void publish(Mail* mail, int block, bool peer, Slot* map, int32_t* index,
                        const int32_t* ids, const float* weights, const float* x, int nt, own::ActBlock* packed) {
    const int i=threadIdx.x;
    __shared__ int need_input;
    if (i==0) {
        const uint32_t patch=mail->patch[block];
        if (patch) {
            const int old=int((patch>>9)&1023)-1;
            if (old>=0) map[old]=-1;
            map[patch&511]=Slot((patch>>19)&511);
        }
        mail->applied=patch;
        mail->tokens=nt;
        mail->block=block;
        need_input=peer;
    }
    __syncthreads();
    const bool selected=i<nt*kWindowTopK;
    int slot=-1;
    if (selected) {
        const int id=ids[i];
        slot=unsigned(id)<experts ? map[id] : -1;
        index[i]=slot;
        mail->frame.ids[i]=id;
        if (peer) mail->frame.index[i]=slot;
        mail->frame.weights[i]=weights[i];
    }
    const unsigned misses=__ballot_sync(0xffffffffu,selected && slot<0);
    if (selected && !(i&15)) {
        const uint32_t mask=(misses>>(i&16))&0xffffu;
        mail->masks[i/16]=mask;
        if (mask) atomicExch(&need_input,1);
    }
    __syncthreads();
    if (packed) {
        for (int j=i;j<nt*width;j+=blockDim.x)
            quant_group(x[j],packed+j/32,nullptr,0);
        __syncthreads();
        if (need_input) for (int j=i;j<nt*(width/32);j+=blockDim.x)
            mail->frame.packed[j]=packed[j];
    } else if (need_input) for (int j=i;j<nt*width;j+=blockDim.x) mail->frame.input[j]=x[j];
    __threadfence_system();
    __syncthreads();
    if (i==0) {
        const uint32_t next=mail->request+1;
        if (!next) mail->error=1;
        else mail->request=next;
    }
}

__global__ void repeat_input(float* y, const float* x) {
    const int j=blockIdx.x*blockDim.x+threadIdx.x;
    y[j]=x[(j/width/kWindowTopK)*width + j%width];
}

template<int T>
__device__ inline float accumulate(const uint8_t* p,int g,int i,int dot,float d,
                                   const float* scales,int group,float acc) {
    if constexpr (T==40) {
        return __fmaf_rn(float(dot),__fmul_rn(lowbit::nv_scale(p,g,i/4),scales[group]),acc);
    }
    acc=__fmaf_rn(float(dot*lowbit::scale<T>(p,g,i/4)),__fmul_rn(d,scales[group]),acc);
    if constexpr (T==13) if (!i) {
        float bias=-__half2float(__ushort_as_half(lowbit::u16(p+2)))*lowbit::q5_min(p,g);
        acc=__fmaf_rn(bias,scales[width/32+group],acc);
    }
    return acc;
}

// Native rule-E fallback for mixed low-bit rows. One warp per output, one
// dp4a per lane and 128 input values. Negative slot leaves the row untouched.
template<int T, bool Pair>
__global__ void indexed(const uint8_t* a, const uint8_t* b, size_t stride,
                        const uint8_t* q, float* y, float* z, const int32_t* index) {
    const int e=blockIdx.y, slot=index[e];
    if (slot<0) return;
    const int r=blockIdx.x*blockDim.y+threadIdx.y, lane=threadIdx.x, i=lane&7;
    const auto* act=q+size_t(e)*act_stride;
    const auto* scales=reinterpret_cast<const float*>(act+width);
    const size_t offset=size_t(slot)*stride+size_t(r)*(width/256)*lowbit::bytes(T);
    float v=0.f, u=0.f;
    for (int sb=0;sb<width/256;++sb) {
        const auto* p=a+offset+sb*lowbit::bytes(T);
        const float d=__half2float(__ushort_as_half(lowbit::d<T>(p)))*lowbit::unit<T>();
#pragma unroll
        for (int g=lane/8;g<8;g+=4) {
            const int group=8*sb+g;
            const int h=reinterpret_cast<const int*>(act)[group*8+i];
            const int dot=__dp4a(int(lowbit::word<T>(p,g,i)),h,0);
            v=accumulate<T>(p,g,i,dot,d,scales,group,v);
            if constexpr (Pair) {
                const auto* p2=b+offset+sb*lowbit::bytes(T);
                const float d2=__half2float(__ushort_as_half(lowbit::d<T>(p2)))*lowbit::unit<T>();
                const int dot2=__dp4a(int(lowbit::word<T>(p2,g,i)),h,0);
                u=accumulate<T>(p2,g,i,dot2,d2,scales,group,u);
            }
        }
    }
    for (int s=16;s;s>>=1) {
        v+=__shfl_xor_sync(0xffffffffu,v,s);
        if constexpr (Pair) u+=__shfl_xor_sync(0xffffffffu,u,s);
    }
    if (lane==0) {
        y[e*width+r]=v;
        if constexpr (Pair) z[e*width+r]=u;
    }
}

template<bool Pair>
static void rows_gpu(int type, const void* a, const void* b, size_t stride, const uint8_t* q,
                     float* y, float* z, const int32_t* index, int n, cudaStream_t s) {
    const size_t col=own::act_row_size(width);
    if (own::mmvq_grouped_supported(type,1)) {
        if constexpr (Pair) {
            if (own::mmvq_grouped_pair(type,a,stride,b,stride,q,col,y,z,width,width,n,s,index,1)) return;
            own::mmvq_grouped_context(type,b,stride,q,col,z,width,width,n,s,index,1);
        }
        own::mmvq_grouped_context(type,a,stride,q,col,y,width,width,n,s,index,1);
        return;
    }
    const dim3 blocks(width/4,n), threads(32,4);
#define HY4_SMART_DOT(T) case T: indexed<T,Pair><<<blocks,threads,0,s>>>( \
    static_cast<const uint8_t*>(a),static_cast<const uint8_t*>(b),stride,q,y,z,index); break
    switch (type) {
        HY4_SMART_DOT(11);
        HY4_SMART_DOT(16);
        HY4_SMART_DOT(17);
        HY4_SMART_DOT(18);
        HY4_SMART_DOT(21);
        HY4_SMART_DOT(22);
        HY4_SMART_DOT(13);
        HY4_SMART_DOT(23);
        HY4_SMART_DOT(40);
        default: throw std::runtime_error("unsupported smart expert dtype");
    }
#undef HY4_SMART_DOT
}

static size_t workspace_bytes() {
#ifdef STRATA_HY41_SM86_MOE
    return sizeof(Work)+sm86::scratch(kWindowTokens);
#else
    return sizeof(Work);
#endif
}

static void hot(const ExpertGroup& p, int gu, int down, float clamp, Work* work,
                const float* input, const int32_t* ids, const int32_t* index, float* parts, int nt, cudaStream_t s, bool canonical) {
#ifdef STRATA_HY41_SM86_MOE
    if (canonical && uses_q8_1(gu,down)) {
        // Match the CPU 32-lane butterfly and its polynomial SiLU. The
        // independent sm86 eight-lane product rounds at different points.
        const int n=nt*kWindowTopK;
        dim3 grid(width/256,n);
        expand_q81<<<grid,256,0,s>>>(work->frame.packed,work->xq,index);
        rows_gpu<true>(gu,p.gate,p.up,p.gate_stride,work->xq,work->gate,work->up,index,n,s);
        hidden_q81<<<grid,256,0,s>>>(work->gate,work->up,clamp,work->hq,index);
        rows_gpu<false>(down,p.down,nullptr,p.down_stride,work->hq,parts,nullptr,index,n,s);
        return;
    }
    if (uses_q8_1(gu,down)) {
        auto group=p;
        group.index=index;
        sm86::run(group,gu,down,input,ids,nullptr,parts,nt,clamp,work+1,s);
        return;
    }
#else
    (void)ids;
#endif
    const int n=nt*kWindowTopK;
    repeat_input<<<n*width/256,256,0,s>>>(work->repeated,input);
    own::quantize_act(work->repeated,work->xq,width,n,s);
    rows_gpu<true>(gu,p.gate,p.up,p.gate_stride,work->xq,work->gate,work->up,index,n,s);
    own::swiglu_clamp_quantize_act_masked(work->gate,work->up,work->hq,width,n,clamp,index,s);
    rows_gpu<false>(down,p.down,nullptr,p.down_stride,work->hq,parts,nullptr,index,n,s);
}

__global__ void wait_results(Mail* m, bool peer) {
    if (!threadIdx.x) {
        const auto epoch=m->request;
        const auto start=clock64();
        while ((m->cpu_done!=epoch || (peer && m->peer_done!=epoch)) && !m->error) {
            if (clock64()-start>30000000000ULL) { m->error=2; break; }
            STRATA_HY4_NAP(128);
        }
    }
    __threadfence_system();
}

// Peer computes complete routed layers, not a remote read of every weight
// over PCIe. The primary reads its one weighted sum plus the CPU half row.
template<bool OnPeer>
__global__ void merge(Mail* m, bool peer, const int32_t* index, const float* parts, const float* weights,
                      float* latent, bool canonical) {
    const int j=blockIdx.x*blockDim.x+threadIdx.x, t=j/width, d=j%width;
    float v=0.f;
    if (peer && !OnPeer) v=m->peer_sum[j];
    else for (int r=t*kWindowTopK;r<(t+1)*kWindowTopK;++r)
        if (index[r]>=0) v=__fmaf_rn(parts[r*width+d],weights[r],v);
        else if (canonical) v=__fmaf_rn(m->cold[r*width+d],weights[r],v);
    if constexpr (OnPeer) {
        m->peer_sum[j]=v;
        __threadfence_system();
    } else {
        if (!canonical && m->masks[t]) v+=__half2float(__ushort_as_half(m->partial[j]));
        latent[j]=v;
    }
}

__global__ void peer_signal(Mail* m, uint32_t epoch) {
    __threadfence_system();
    if (!threadIdx.x) m->peer_done=epoch;
}
} // namespace strata::hy4_flash::smart
