// SPDX-License-Identifier: MIT
#include "own/hy41_hybrid.hpp"
#include "own/host_alloc.hpp"
#include "strata/hy4flash_gguf/cpu_experts.hpp"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <exception>
#include <stdexcept>
#include <vector>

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
    cudaEvent_t ready=nullptr, joined=nullptr;
    cudaStream_t branch=nullptr;
    int* captured_slots=nullptr;
    std::exception_ptr failure;
    Picks picks;

    // No CUDA calls in a graph host node. Mail is shared across blocks:
    // each CPU branch rejoins the compute stream before the next route.
    struct Job {
        Impl* owner;
        int rows;
        cpu::NativeFmt fmt;
        const uint8_t* planes[3];
        const int* map;
        bool reduce() const {
            auto& h=*owner->host;
            uint32_t masks[kWindowTokens]{};
            bool any=false;
            for (int t=0;t<rows;t++) {
                for (int j=0;j<K;j++) {
                    int id=h.ids[t*K+j];
                    if (unsigned(id)>=E) throw std::out_of_range("invalid Hy4.1 route");
                    if (map[id]<0) {
                        masks[t]|=1u<<j;
                        ++owner->picks.misses;
                    } else ++owner->picks.hits;
                }
                any|=masks[t]!=0;
            }
            if (!any) return false;
            std::string error;
            if (!owner->pool.compute_masked(fmt,planes,h.ids,h.weights,masks,rows,h.input,h.sums,error))
                throw std::runtime_error(error);
            return true;
        }
        static void CUDART_CB all_hits(void* arg) noexcept {
            auto& job=*static_cast<Job*>(arg);
            job.owner->picks.hits+=job.rows*K;
        }
        static void CUDART_CB callback(void* arg) noexcept {
            auto& job=*static_cast<Job*>(arg);
            auto& a=*job.owner;
            try {
                if (!a.failure && job.reduce()) return;
            } catch (...) {
                a.failure=std::current_exception();
            }
            // Graphs always copy the sum, including all-hit replays.
            std::fill_n(a.host->sums,job.rows*D,uint16_t(0));
        }
    };
    std::vector<Job> jobs;
    Job* captured=nullptr;

    Impl(int workers,int blocks):pool(workers,true),jobs(size_t(blocks)*kWindowTokens) {}
    void init() {
        check(cudaHostAlloc(reinterpret_cast<void**>(&host),sizeof(Mail),own::host_alloc_flags(cudaHostAllocDefault)));
        check(cudaMalloc(&slots,E*sizeof(int)));
        check(cudaMalloc(&sums,kWindowTokens*D*sizeof(half)));
        check(cudaEventCreateWithFlags(&ready,cudaEventDisableTiming));
        check(cudaEventCreateWithFlags(&joined,cudaEventDisableTiming));
        check(cudaStreamCreateWithFlags(&branch,cudaStreamNonBlocking));
        check(cudaHostAlloc(&captured_slots,jobs.size()/kWindowTokens*E*sizeof(int),own::host_alloc_flags(cudaHostAllocDefault)));
    }
    ~Impl() {
        if (branch) cudaStreamDestroy(branch);
        if (joined) cudaEventDestroy(joined);
        if (captured_slots) cudaFreeHost(captured_slots);
        if (ready) cudaEventDestroy(ready);
        if (slots) cudaFree(slots);
        if (sums) cudaFree(sums);
        if (host) cudaFreeHost(host);
    }
};

Hybrid::Hybrid(int workers,int blocks) {
    if (blocks<1) throw std::invalid_argument("missing hybrid blocks");
    p=std::make_unique<Impl>(workers,blocks);
    p->init();
}
Hybrid::~Hybrid()=default;
Hybrid::Picks Hybrid::picks() const { return p->picks; }

bool Hybrid::finish(std::string& error) {
    if (!p->failure) return true;
    try { std::rethrow_exception(p->failure); }
    catch (const std::exception& e) { error=e.what(); }
    catch (...) { error="hybrid CPU graph callback failed"; }
    p->failure=nullptr;
    return false;
}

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
    cudaStreamCaptureStatus status;
    check(cudaStreamIsCapturing(s,&status));
    p->captured=nullptr;
    int* map=p->host->slot;
    if (status==cudaStreamCaptureStatusActive) {
        if (p->next) throw std::logic_error("external hybrid observers require eager execution");
        if (tap.block<0 || size_t(tap.block)>=p->jobs.size()/kWindowTokens)
            throw std::out_of_range("invalid hybrid block");
        map=p->captured_slots+size_t(tap.block)*E;
        std::copy_n(p->host->slot,E,map);
        p->captured=&p->jobs[size_t(tap.block)*kWindowTokens+tap.tokens-1];
        *p->captured={p.get(),tap.tokens,p->fmt,{p->planes[0],p->planes[1],p->planes[2]},map};
    }
    if (p->hits) check(cudaMemcpyAsync(p->slots,map,E*sizeof(int),cudaMemcpyHostToDevice,s));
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
    if (a.captured && a.misses) {
        check(cudaStreamWaitEvent(a.branch,a.ready,0));
        check(cudaLaunchHostFunc(a.branch,Impl::Job::callback,a.captured));
        check(cudaMemcpyAsync(a.sums,a.host->sums,m*D*sizeof(half),cudaMemcpyHostToDevice,a.branch));
        check(cudaEventRecord(a.joined,a.branch));
    }
    if (a.hits) {
        if (a.misses) check(cudaMemsetAsync(parts,0,m*K*D*sizeof(float),s));
        run(a.gpu,a.gu,a.dn,input,a.tap.ids,a.slots,parts,m,a.clamp,workspace,s);
        combine(parts,a.tap.weights,latent,m,s);
    } else check(cudaMemsetAsync(latent,0,m*D*sizeof(float),s));
    if (a.captured) {
        if (!a.misses) {
            check(cudaLaunchHostFunc(s,Impl::Job::all_hits,a.captured));
            return;
        }
        check(cudaStreamWaitEvent(s,a.joined,0));
    } else {
        check(cudaEventSynchronize(a.ready));
        if (!a.misses) { a.picks.hits+=m*K; return; }
        Impl::Job job{&a,m,a.fmt,{a.planes[0],a.planes[1],a.planes[2]},a.host->slot};
        if (!job.reduce()) return;
        check(cudaMemcpyAsync(a.sums,a.host->sums,m*D*sizeof(half),cudaMemcpyHostToDevice,s));
    }
    join_cpu<<<m*D/256,256,0,s>>>(a.sums,latent);
    check(cudaGetLastError());
}
} // namespace strata::hy4_flash::sm86
