// SPDX-License-Identifier: MIT
#include "own/hy41_hybrid.hpp"
#include "own/host_alloc.hpp"
#include "strata/hy4flash_gguf/cpu_experts.hpp"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdexcept>

namespace strata::hy4_flash::sm86 {
namespace {
void check(cudaError_t e) {
    if (e!=cudaSuccess) throw std::runtime_error(std::string("Hy4.1 split: ")+cudaGetErrorString(e));
}

struct Mail {
    int slot[E], ids[kWindowEntries];
    float weights[kWindowEntries], input[kWindowTokens*D];
    uint16_t sums[kWindowTokens*D];
};

__global__ void join_cpu(const half* sums,float* latent) {
    const int i=blockIdx.x*256+threadIdx.x;
    latent[i]+=__half2float(sums[i]);
}
} // namespace

struct Hybrid::Impl {
    CpuExperts pool;
    cpu::NativeFmt fmt{};
    ExpertGroup gpu{};
    const uint8_t* planes[3]{};
    SmartExpertCache* next=nullptr;
    int gu=0,dn=0;
    float clamp=0;
    bool hits=false, misses=false;
    RouteTap tap{};
    Mail* host=nullptr;
    int* slots=nullptr;
    half* sums=nullptr;
    cudaEvent_t ready=nullptr;
    uint32_t masks[kWindowTokens]{};

    explicit Impl(int workers):pool(workers,true) {}
    void init() {
        check(cudaHostAlloc(reinterpret_cast<void**>(&host),sizeof(Mail),own::host_alloc_flags(cudaHostAllocDefault)));
        check(cudaMalloc(&slots,E*sizeof(int)));
        check(cudaMalloc(&sums,kWindowTokens*D*sizeof(half)));
        check(cudaEventCreateWithFlags(&ready,cudaEventDisableTiming));
    }
    ~Impl() {
        if (ready) cudaEventDestroy(ready);
        if (slots) cudaFree(slots);
        if (sums) cudaFree(sums);
        if (host) cudaFreeHost(host);
    }
};

Hybrid::Hybrid(int workers):p(std::make_unique<Impl>(workers)) { p->init(); }
Hybrid::~Hybrid()=default;

void Hybrid::bind(ExpertGroup gpu,const int* slots,int count,const uint8_t* const host[3],
                  int gu,int dn,float clamp,SmartExpertCache* next) {
    if (!slots || !host || count<0 || !bytes(gu) || !bytes(dn) || next==this)
        throw std::invalid_argument("invalid Hy4.1 split table");
    std::string error;
    if (!CpuExperts::make_format(gu,dn,D,D,clamp,p->fmt,error)) throw std::runtime_error(error);
    p->tap={};
    p->gpu=gpu;
    p->gpu.index=nullptr;
    p->gu=gu; p->dn=dn; p->clamp=clamp; p->next=next;
    p->hits=p->misses=false;
    for (int e=0;e<E;++e) {
        if (slots[e]>=count) throw std::out_of_range("invalid Hy4.1 device slot");
        p->host->slot[e]=slots[e];
        p->hits|=slots[e]>=0;
        p->misses|=slots[e]<0;
    }
    for (int r=0;r<3;r++) {
        p->planes[r]=host[r];
        if (p->misses && !host[r]) throw std::runtime_error("missing Hy4.1 host plane");
    }
}

void Hybrid::routed(const RouteTap& tap) {
    if (!p->hits && !p->misses) throw std::logic_error("unbound Hy4.1 split");
    if (tap.tokens<1 || tap.tokens>kWindowTokens || tap.experts!=E || tap.top_k!=K ||
        !tap.ids || !tap.weights || !tap.stream) throw std::invalid_argument("invalid split route");
    if (p->next) p->next->routed(tap);
    p->tap=tap;
    const auto s=static_cast<cudaStream_t>(tap.stream);
    if (p->hits) check(cudaMemcpyAsync(p->slots,p->host->slot,E*sizeof(int),cudaMemcpyHostToDevice,s));
    if (p->misses) {
        check(cudaMemcpyAsync(p->host->ids,tap.ids,tap.tokens*K*sizeof(int),cudaMemcpyDeviceToHost,s));
        check(cudaMemcpyAsync(p->host->weights,tap.weights,tap.tokens*K*sizeof(float),cudaMemcpyDeviceToHost,s));
    }
}

void Hybrid::execute(const float* input,float* parts,float* latent,void* workspace) {
    auto& a=*p;
    const int m=a.tap.tokens;
    if (m<1 || !input || !parts || !latent || !workspace)
        throw std::invalid_argument("missing Hy4.1 split input or route");
    const auto s=static_cast<cudaStream_t>(a.tap.stream);
    if (a.misses)
        check(cudaMemcpyAsync(a.host->input,input,m*D*sizeof(float),cudaMemcpyDeviceToHost,s));
    // The host only waits up to this event. GPU work after it overlaps the AVX2 pool.
    check(cudaEventRecord(a.ready,s));
    if (a.hits) {
        if (a.misses) check(cudaMemsetAsync(parts,0,m*K*D*sizeof(float),s));
        run(a.gpu,a.gu,a.dn,input,a.tap.ids,a.slots,parts,m,a.clamp,workspace,s);
        combine(parts,a.tap.weights,latent,m,s);
    } else check(cudaMemsetAsync(latent,0,m*D*sizeof(float),s));
    check(cudaEventSynchronize(a.ready));
    if (!a.misses) return;
    bool any=false;
    for (int t=0;t<m;t++) {
        uint32_t mask=0;
        for (int j=0;j<K;j++) {
            int id=a.host->ids[t*K+j];
            if (unsigned(id)>=E) throw std::out_of_range("invalid Hy4.1 route");
            if (a.host->slot[id]<0) mask|=1u<<j;
        }
        a.masks[t]=mask;
        any|=mask!=0;
    }
    if (!any) return;
    // Device work is already queued. The caller can drive the persistent
    // CPU pool directly while the GPU computes the complementary subset.
    std::string error;
    if (!a.pool.compute_masked(a.fmt,a.planes,a.host->ids,a.host->weights,a.masks,m,
                               a.host->input,a.host->sums,error))
        throw std::runtime_error(error);
    // Same stream as the next routing tap. Its ready event fences reuse of sums.
    check(cudaMemcpyAsync(a.sums,a.host->sums,m*D*sizeof(half),cudaMemcpyHostToDevice,s));
    join_cpu<<<m*D/256,256,0,s>>>(a.sums,latent);
    check(cudaGetLastError());
}
} // namespace strata::hy4_flash::sm86
