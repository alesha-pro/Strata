// A two-layer graph with deliberately changing routes. Without arguments
// use generated IQ2_XXS rows. Optional: GU_TYPE DOWN_TYPE expert.bin [peer]
// for the same test with a real concatenated gate/up/down expert sample.
#include "strata/hy4flash_gguf/smart_cache.hpp"
#include "strata/hy4flash_gguf/smart_policy.hpp"
#include "strata/hy4flash_gguf/attention.hpp"
#include "strata/hy4flash_gguf/cpu/own_rows.hpp"
#include "strata/quant/fp16.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <stdexcept>

using namespace strata::hy4_flash;
constexpr int K=1536, R=16, M=8;

static void check(cudaError_t e) {
    if (e!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
static void require(bool ok, const char* msg) { if (!ok) throw std::runtime_error(msg); }
struct Device {
    float x[M*K], w[M*R], parts[M*R*K], result[2][M*K];
    int32_t ids[M*R];
};

int main(int argc, char** argv) try {
    int devices=0;
    if (cudaGetDeviceCount(&devices)!=cudaSuccess || !devices) return 77;
    const bool peer=argc==5 && std::string(argv[4])=="peer";
    if (peer && devices<2) return 77;
    require(argc==1 || argc==4 || peer,"bad arguments");
    const int gu=argc>1?std::stoi(argv[1]):16, down=argc>1?std::stoi(argv[2]):16;
    std::string why;
    smart::Weights l;
    require(CpuExperts::make_format(gu,down,K,K,10,l.fmt,why),"unsupported format");
    l.fmt.q8_1=smart::uses_q8_1(gu,down);
    const auto& f=l.fmt;
    std::vector<uint8_t> sample(f.bytes);
    if (argc>1) {
        std::ifstream in(argv[3],std::ios::binary);
        require(in.read((char*)sample.data(),sample.size()) && in.peek()==EOF,"sample size");
    } else {
        std::mt19937 gen(13);
        for (auto& byte:sample) byte=uint8_t(gen());
        for (size_t i=0;i<sample.size();i+=66) {sample[i]=0; sample[i+1]=12;}
    }
    // Only slots 0..31 are ever routed. Make each output distinguishable
    // so a map error cannot pass just because the source expert was cloned.
    auto ram=std::unique_ptr<uint8_t[]>(new uint8_t[512*f.bytes]);
    const size_t offset[]={0,f.up_off,f.down_off,f.bytes};
    for (int p=0;p<3;++p) {
        const size_t n=offset[p+1]-offset[p];
        auto* base=ram.get()+512*offset[p];
        l.plane[p]=base;
        for (int id=0;id<32;++id) {
            auto* expert=base+id*n;
            std::memcpy(expert,sample.data()+offset[p],n);
            if (p==2) for (size_t i=0;i<n;i+=cpu::own_rows::block_bytes(down)) {
                auto* d=expert+i+(down==14?208:down==11?108:0);
                uint16_t v; std::memcpy(&v,d,2);
                v=strata::quant::fp32_to_fp16(strata::quant::fp16_to_fp32(v)*(.75f+id/64.f));
                std::memcpy(d,&v,2);
            }
        }
    }
    std::vector<smart::Weights> layers(2,l);
    layers[0].block=1; layers[1].block=2;
    smart::Config cfg;
    cfg.canonical=true;
    cfg.profile=SMART_TEST_PROFILE;
    cfg.pin_pct=25;
    cfg.moves=2;
    cfg.min_picks=2;
    const char* pf=std::getenv("STRATA_HY4_FLASH_SMART_PREFETCH");
    const char* width=std::getenv("STRATA_HY4_FLASH_SMART_WIDTH");
    const int fills=!peer && pf && std::atoi(pf) && width ? std::max(1,std::atoi(width)) : 1;
    if (fills>1) {
        cfg.pin_pct=50;
        cfg.moves=2*fills;
        cfg.hints.reset(new smart::Hints[3]);
        cfg.hint_blocks=3;
    }
    if (peer) { cfg.peer=1; cfg.peer_bytes=17*f.bytes; }
    const size_t bytes=(peer?17:34)*f.bytes;
    if (!peer) cfg.prompt_bytes=bytes/2;
    void* arena=nullptr;
    Device* device=nullptr;
    uint8_t* bank=nullptr;
    ExpertGroup batch;
    if (!peer) {
        check(cudaMalloc(&bank,2*f.bytes));
        for (int r=0;r<3;++r)
            check(cudaMemcpy(bank+2*offset[r],l.plane[r],2*(offset[r+1]-offset[r]),cudaMemcpyHostToDevice));
        batch.gate=bank;
        batch.up=bank+2*f.up_off;
        batch.down=bank+2*f.down_off;
        batch.gate_stride=batch.up_stride=f.up_off;
        batch.down_stride=f.bytes-f.down_off;
    }
    cudaStream_t s=nullptr;
    check(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));
    check(cudaMalloc(&arena,bytes));
    check(cudaMalloc(&device,sizeof(Device)));
    auto h=std::make_unique<Device>();
    for (int i=0;i<M*K;++i) h->x[i]=std::sin(.19f*i);
    for (int i=0;i<M*R;++i) h->w[i]=(i%R+1)/136.f;
    check(cudaMemcpy(device,h.get(),sizeof(Device),cudaMemcpyHostToDevice));
    CpuExperts cpu(8,true);
    double worst=0;
    {
        smart::SmartExpertCache cache(layers,arena,bytes,cpu,cfg);
        cache.lend_prompt(0);
        if (peer) {
            auto rejected = [&](size_t n, bool banks) {
                try { cache.lend_prompt(n, banks); }
                catch (const std::invalid_argument&) { return true; }
                return false;
            };
            require(rejected(f.bytes, false), "peer loan accepted");
            require(rejected(0, true), "peer bank transition accepted");
            cache.lend_prompt(0);
        }
        for (int m : {1,2,3,4,5,6,7,8}) {
            cudaGraph_t graph=nullptr;
            cudaGraphExec_t exec=nullptr;
            check(cudaStreamBeginCapture(s,cudaStreamCaptureModeThreadLocal));
            for (int b=1;b<=2;++b) cache.run(b,device->x,device->ids,device->w,device->parts,device->result[b-1],m,s);
            check(cudaStreamEndCapture(s,&graph));
            check(cudaGraphInstantiate(&exec,graph,nullptr,nullptr,0));
            check(cudaGraphDestroy(graph));
            for (int phase=0;phase<3;++phase) {
                // Cold, pinned-only, then a topic shift with no pinned hits.
                for (int t=0;t<m;++t) for (int r=0;r<R;++r) {
                    const int id=(r+3*t)%R;
                    h->ids[R*t+r]=phase==0?id:phase==1 && id<4?id:id+16;
                }
                check(cudaMemcpyAsync(device->ids,h->ids,m*R*sizeof(int32_t),cudaMemcpyHostToDevice,s));
                uint32_t masks[M]; std::fill_n(masks,m,65535u);
                std::vector<float> ref(m*R*K); int jobs=0;
                if (!cpu.compute_masked(f,l.plane,h->ids,h->w,masks,m,h->x,nullptr,why,&jobs,ref.data())) throw std::runtime_error(why);
                require(jobs==16,"expected shared CPU weight passes");
                const int replays=m==1 && phase==0?32:3;
                for (int it=0;it<replays;++it) {
                    if (cfg.hints && (it || phase || m>1)) {
                        const float confidence[]={1,1,1,1,1,1};
                        cfg.hints[2].publish(h->ids+it%10,confidence,6,6,0.5f);
                    }
                    check(cudaGraphLaunch(exec,s));
                    check(cudaMemcpyAsync(h->result,device->result,sizeof(h->result),cudaMemcpyDeviceToHost,s));
                    check(cudaStreamSynchronize(s));
                    if (!cache.check(why)) throw std::runtime_error(why);
                    const auto st=cache.stats();
                    if (m==1 && !phase && !it) require(st.hits==8 && st.jobs==24,"first split");
                    if (!peer && it==1 && phase==2) {
                        // Exercise the graph again after overwriting both layers,
                        // including any pending but still unpublished DMA spare.
                        cache.lend_prompt(bytes);
                        check(cudaMemsetAsync(arena,0xa5,bytes,s));
                        check(cudaStreamSynchronize(s));
                        cache.lend_prompt(bytes/2,true);
                        const int32_t keys[]={0,1};
                        cache.restore_bank(1,batch,keys,2,s);
                        cache.finish_prompt_layer(1,s);
                        cache.finish_prompt_layer(2,s);
                        check(cudaStreamSynchronize(s));
                        require(cache.stats().prompt_d2d_bytes==st.prompt_d2d_bytes+2*f.bytes,
                                "bank did not restore both pinned slots");
                        ExpertGroup group;
                        int32_t map[512];
                        require(!cache.prompt_slots(2,group,map),"exposed a borrowed layer");
                        require(std::all_of(map,map+512,[](int id){return id==-1;}),"stale prompt slot");
                        cache.lend_prompt(0,true);
                        cache.lend_prompt(0);
                        require(cache.prompt_slots(2,group,map)==17,"failed to return a layer");
                        require(cache.stats().moves==st.moves,"loan changed replacement state");
                    }
                    for (int b=0;b<2;++b) {
                        double err=0, norm=0;
                        for (int j=0;j<m*K;++j) {
                            float expected=0;
                            for (int r=j/K*R;r<(j/K+1)*R;++r)
                                expected=std::fma(ref[r*K+j%K],h->w[r],expected);
                            const double d=h->result[b][j]-expected;
                            err+=d*d; norm+=expected*expected;
                        }
                        const double rel=std::sqrt(err/std::max(1.e-20,norm));
                        // Both products now share the CPU's activation contract.
                        if (rel!=0) {
                            std::fprintf(stderr,"bad merge: M=%d phase=%d replay=%d block=%d rel_L2=%g\n",m,phase,it,b+1,rel);
                            throw std::runtime_error("weighted result drift");
                        }
                        worst=std::max(worst,rel);
                    }
                }
            }
            check(cudaGraphExecDestroy(exec));
        }
        const auto st=cache.stats();
        require(st.moves>0 && st.evictions>0 && st.hits>st.pinned_hits,"ring never changed");
        require(!peer || st.peer_hits>0,"remote cache unused");
        require(st.return_bytes==(st.picks-st.hits)*K*sizeof(float),"per-rank output traffic");
        for (int b=1;b<=2;++b) {
            ExpertGroup group;
            int slots=0;
            const auto* view=cache.prefill_view(b,group,slots,s);
            if (peer && b==2) {
                require(!view && !group.gate && !slots,"exposed remote prompt weights");
                continue;
            }
            require(view && group.gate && group.up && group.down && slots==17,"bad prompt view");
            int32_t map[512];
            check(cudaMemcpyAsync(map,view,sizeof(map),cudaMemcpyDeviceToHost,s));
            check(cudaStreamSynchronize(s));
            bool seen[17]={};
            int resident=0;
            for (int id=0;id<512;++id) {
                if (id<4) require(map[id]==id,"pinned prompt entry");
                if (map[id]<0) continue;
                require(map[id]<slots && !seen[map[id]],"bad physical prompt index");
                seen[map[id]]=true;
                ++resident;
            }
            // In multi-fill mode only the second layer has a predecessor
            // to issue forecasts. The first retains its four seed slots.
            const int expected=fills>1 && b==1 ? 4 : 17-fills;
            require(resident==expected,"prompt view exposed spare slot");
        }
        require(cache.stats().picks==st.picks && cache.stats().moves==st.moves,"prompt trained answer policy");
        std::printf("smart graph gu=%d down=%d devices=%d M=1..8 layers=%llu hits=%llu/%llu peer_hits=%llu "
                    "moves=%llu evictions=%llu jobs=%llu result_bytes=%llu worst_relative_L2=%.8g\n",
                    gu,down,peer?2:1,(unsigned long long)st.layers,(unsigned long long)st.hits,
                    (unsigned long long)st.picks,(unsigned long long)st.peer_hits,(unsigned long long)st.moves,
                    (unsigned long long)st.evictions,(unsigned long long)st.jobs,(unsigned long long)st.return_bytes,worst);
    }
    if (bank) check(cudaFree(bank));
    check(cudaStreamDestroy(s)); check(cudaFree(device)); check(cudaFree(arena));
    return 0;
} catch (const std::exception& e) { std::fprintf(stderr,"%s\n",e.what()); return 1; }
