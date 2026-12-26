#include "profile.hpp"
// The trunk graph owns slot visibility. A CPU worker services the current
// misses and one independent DMA worker per GPU fills spare slots for later
// requests. None of them calls a CUDA API from a graph host callback.
#include "strata/hy4flash_gguf/smart_cache.hpp"
#include "strata/hy4flash_gguf/cpu/pool.hpp"
#include "strata/platform/cpu_relax.hpp"
#include "own/device.hpp"
#include "own/smart_kernels.cuh"
#include <atomic>
#include <chrono>
#include <climits>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <mutex>
#include <thread>
#if defined(__linux__)
#include <sys/mman.h>
#include <sys/syscall.h>
#include <linux/mempolicy.h>
#include <unistd.h>
#endif

namespace strata::hy4_flash::smart {
namespace {
using Clock = std::chrono::steady_clock;
void cuda_ok(cudaError_t status) {
    if (status!=cudaSuccess) throw std::runtime_error(std::string("smart cache: ")+cudaGetErrorString(status));
}
int env_int(const char* key, int fallback, int max) {
    const char* text=std::getenv(key);
    if (!text || !*text) return fallback;
    char* end=nullptr;
    const long value=std::strtol(text,&end,10);
    if (*end || value<0 || value>max) throw std::invalid_argument(std::string("bad ")+key);
    return int(value);
}
size_t plane_size(const cpu::NativeFmt& f, int r) { return r==2 ? f.bytes-f.down_off : f.up_off; }

// Rank each additional slot by its marginal answer picks per byte. A
// half-size floor leaves room for a new workload even in sparse profiles.
// Only resident slots earn hits. Exclude every reserved DMA spare.
std::vector<int> allocate_slots(const std::vector<Weights>& src, const std::vector<Counts>& profile,
                                size_t bytes, int uniform, int spares) {
    struct Bid { double value; int layer; };
    std::vector<Bid> bids;
    const int floor=std::max(2*spares,uniform/2);
    std::vector<int> slots(src.size(),floor);
    for (size_t i=0;i<src.size();++i) {
        const auto& w=src[i];
        bytes-=floor*w.fmt.bytes;
        auto picks=profile[w.block];
        std::sort(picks.begin(),picks.end(),std::greater<uint64_t>());
        for (int rank=floor-spares;rank<experts-1-spares && picks[rank];++rank)
            bids.push_back({double(picks[rank])/double(w.fmt.bytes),int(i)});
    }
    if (bids.empty()) return std::vector<int>(src.size(),uniform);
    std::stable_sort(bids.begin(),bids.end(),[](const Bid& x,const Bid& y){return x.value>y.value;});
    for (auto bid:bids) {
        const auto cost=src[bid.layer].fmt.bytes;
        if (cost<=bytes) { ++slots[bid.layer]; bytes-=cost; }
    }
    // When the profile is short, use the balance for online admissions.
    for (int level=floor;level<experts-1;++level)
        for (size_t i=0;i<src.size();++i)
            if (slots[i]==level && bytes>=src[i].fmt.bytes) {
                ++slots[i];
                bytes-=src[i].fmt.bytes;
            }
    return slots;
}

// Optional, explicit RAM copy. Don't change policy on somebody else's mmap,
// request huge pages only on our own mapping, and report mlock failures.
struct Locked {
    void* allocation=nullptr;
    size_t bytes=0;
    uint8_t* make(size_t n) {
#if defined(__linux__)
        const size_t align=2u<<20;
        bytes=n+align;
        allocation=mmap(nullptr,bytes,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
        if (allocation==MAP_FAILED) { allocation=nullptr; throw std::runtime_error("smart host mmap failed"); }
        auto* base=reinterpret_cast<uint8_t*>((uintptr_t(allocation)+align-1)&~(align-1));
        // Only bind our private copy, before its first touch. On NPS1 the
        // memory controller selects channels within the single Linux node.
        if (env_int("STRATA_HY4_FLASH_SMART_INTERLEAVE",0,1)) {
            unsigned long nodes[16]={};
            constexpr unsigned long bits=sizeof(nodes)*8;
            if (syscall(SYS_get_mempolicy,nullptr,nodes,bits,nullptr,MPOL_F_MEMS_ALLOWED) ||
                syscall(SYS_mbind,base,n,MPOL_INTERLEAVE,nodes,bits,0))
                throw std::runtime_error("smart RAM interleave failed");
        }
        return base;
#else
        (void)n;
        throw std::runtime_error("smart aligned mlock storage needs Linux");
#endif
    }
    void seal(uint8_t* base,size_t n) {
#if defined(__linux__)
        // Populate on the copy, then advise. Requesting synchronous compaction
        // on every first touch can stall for minutes on a fragmented host.
        if (mlock(base,n)!=0) throw std::runtime_error("smart mlock failed: check RLIMIT_MEMLOCK and available RAM");
        const bool advised=madvise(base,n,MADV_HUGEPAGE)==0;
        std::fprintf(stderr,"HY4_FLASH_SMART_RAM bytes=%zu locked=1 alignment=2097152 thp_advised=%d\n",n,int(advised));
#else
        (void)base; (void)n;
#endif
    }
    ~Locked() {
#if defined(__linux__)
        if (allocation) munmap(allocation,bytes);
#endif
    }
};

// Multi-fill mode has one mailbox per layer. The DMA worker publishes
// ready only after every plane of every spare has arrived. A later graph
// can acknowledge the batch if it missed the current window.
constexpr int max_fills=4;
struct alignas(64) BatchNote {
    volatile uint32_t ready, applied, words[max_fills];
};
__global__ void apply_fills(BatchNote* note, Slot* map) {
    if (threadIdx.x) return;
    const uint32_t n=note->ready;
    for (uint32_t j=0;j<n;++j) {
        const uint32_t word=note->words[j];
        const int old=int((word>>9)&1023)-1;
        if (old>=0) map[old]=-1;
        map[word&511]=Slot((word>>19)&511);
    }
    note->applied=n;
    __threadfence_system();
}

// In single-fill mode reserve the same single spare as Policy. The
// service thread is the sole writer. A forecast can nominate a cold ID
// before it has ever been observed, but never contributes to measured heat.
struct Lookahead {
    Slots slots;
    ExpertHeat heat;
    std::array<bool,experts> forecast{};
    int size, spare, cursor=0;
    Patch pending;
    bool predicted=false;
    uint64_t issued=0;
    std::array<uint64_t,experts> last{};
    std::array<Patch,max_fills> fills{};
    std::array<int,max_fills> spares{};
    int n=0;

    explicit Lookahead(const Policy& p):slots(p.slots()),size(p.size()),spare(size) {
        heat.reset(experts);
        std::iota(spares.begin(),spares.end(),size);
    }
    // Use the previous window's misses as a second forecast alongside
    // ExpertNet. Only real picks advance recency or the decaying LFU count.
    int plan(const Policy& base, uint64_t hints, uint64_t now, int limit, int min_picks) {
        if (n || !limit) return 0;
        struct Rank { int id=-1, score=INT_MIN; };
        Rank incoming[max_fills], cold[max_fills];
        auto insert=[&](Rank* list, Rank v) {
            for (int i=0;i<limit;++i) if (v.score>list[i].score) std::swap(v,list[i]);
        };
        for (int id=0;id<experts;++id) {
            const bool resident=slots[id]>=0;
            if (resident && slots[id]<base.pinned()) continue;
            const bool hint=Hints::contains(hints,id);
            if (resident && hint) continue;
            const auto age=last[id] ? now-last[id] : UINT64_MAX;
            if (!resident && !hint && age>1) continue;
            const int hits=heat.score(id);
            if (!resident && !hint && hits<min_picks) continue;
            const int value=2*hits+(age<=1 ? 8 : age<=3 ? 4 : age<=6 ? 1 : 0);
            if (resident) insert(cold,{id,-value});
            else insert(incoming,{id,value+(hint ? 10 : 0)});
        }
        const int empty=base.capacity()-size;
        while (n<limit && incoming[n].id>=0) {
            int victim=-1;
            if (n>=empty) {
                const auto v=cold[n-empty];
                if (v.id<0 || incoming[n].score<=2-v.score) break;
                victim=v.id;
            }
            fills[n]={incoming[n].id,victim,spares[n]};
            ++n;
        }
        issued=now;
        return n;
    }
    void commit(const BatchNote& note, int width) {
        if (!n || note.applied!=uint32_t(n)) throw std::runtime_error("bad batch size");
        for (int i=0;i<n;++i) {
            const Patch p=fills[i];
            if (note.words[i]!=p.encode()) throw std::runtime_error("bad batch patch");
            if (p.victim>=0) {
                spares[i]=slots[p.victim];
                slots[p.victim]=-1;
                forecast[p.victim]=false;
            } else {
                spares[i]=size+width;
                ++size;
            }
            slots[p.incoming]=int16_t(p.slot);
            forecast[p.incoming]=true;
        }
        n=0;
    }
    Patch propose(const Policy& base, uint64_t hints, int fallback=-1) {
        if (pending.incoming>=0 || base.pinned()==base.capacity()) return {};
        int best=fallback;
        for (auto h=hints;h;h>>=10) {
            const int id=int(h&1023)-1;
            if (unsigned(id)<experts && slots[id]<0) { best=id; break; }
        }
        if (best<0 || slots[best]>=0) return {};
        int victim=-1;
        if (size==base.capacity()) {
            // Prefer a cold unpinned slot. Protect other predicted IDs.
            int least=INT_MAX;
            for (int i=0;i<experts;++i) {
                const int id=(cursor+i)%experts;
                if (slots[id]<base.pinned() || Hints::contains(hints,id)) continue;
                const int score=heat.score(id);
                if (score<least) { victim=id; least=score; }
                if (!least) break;
            }
            if (victim<0 || (!hints && 4*int(heat.score(best))<=5*least+4)) return {};
            cursor=(victim+1)%experts;
        }
        predicted=hints!=0;
        pending={best,victim,spare};
        return pending;
    }
    void acknowledge(uint32_t word) {
        if (pending.encode()!=word) throw std::runtime_error("bad lookahead acknowledgement");
        if (pending.victim>=0) {
            spare=slots[pending.victim];
            slots[pending.victim]=-1;
            forecast[pending.victim]=false;
        } else spare=++size;
        slots[pending.incoming]=int16_t(pending.slot);
        forecast[pending.incoming]=predicted;
        pending={};
    }
};

struct Layer {
    Weights host;
    ExpertGroup gpu;
    Policy policy;
    std::unique_ptr<Lookahead> look;
    const Slots& slots() const { return look ? look->slots : policy.slots(); }
    int size() const { return look ? look->size : policy.size(); }
    bool busy() const { return look ? look->pending.incoming>=0 || look->n : policy.busy(); }
    Counts observations{};
    int ordinal, physical;
    bool peer;
    size_t arena_end=0;
    Layer(const Weights& w, int idx, bool remote, int slots, uint8_t* base, const Counts& counts, int pct, int width)
        : host(w), policy(slots-width+1,pct,counts), ordinal(idx), physical(slots), peer(remote) {
        gpu.gate=base;
        gpu.up=base+slots*w.fmt.up_off;
        gpu.down=base+slots*w.fmt.down_off;
        gpu.gate_stride=gpu.up_stride=w.fmt.up_off;
        gpu.down_stride=w.fmt.bytes-w.fmt.down_off;
    }
};

// One pending group per layer. Canonical moves share a bounded DMA ring.
struct Move { Layer* layer=nullptr; Patch patch; int publish=0; };
struct Engine {
    int device=-1;
    uint8_t* arena=nullptr;
    Work* work=nullptr;
    Mail* mail=nullptr; // mapped alias on this particular device
    float* parts=nullptr;
    cudaStream_t dma=nullptr, compute=nullptr;
    uint8_t* stage=nullptr;
    // Prompt seeding and decode moves are mutually exclusive. During
    // seeding the two halves of this same host buffer alternate.
    static constexpr int packet=8;
    size_t packet_bytes=0;
    unsigned next_packet=0;
    cudaEvent_t sent[2]{};
    bool owns_arena=false, quit=false;
    std::thread worker;
    std::mutex mutex;
    std::condition_variable wake;
    std::array<Move,max_blocks> ring{};
    unsigned head=0, tail=0;
    unsigned depth=2;
    cudaEvent_t ready[2*max_fills]={};
    size_t stage_stride=0;
    // Single producer. Keep up to two candidates private until the last
    // routed layer, and count queued and in-flight fills together.
    Move deferred[2];
    unsigned pending=0;
    std::atomic<unsigned> outstanding{0};

    bool can_defer() const {
        return pending+outstanding.load(std::memory_order_relaxed)<depth;
    }
    void flush() {
        if (!pending) return;
        {
            std::lock_guard<std::mutex> guard(mutex);
            outstanding.fetch_add(pending,std::memory_order_relaxed);
            for (unsigned j=0;j<pending;++j) ring[tail++%ring.size()]=deferred[j];
            pending=0;
        }
        wake.notify_one();
    }

    void push(Move m) {
        std::lock_guard<std::mutex> guard(mutex);
        if (tail-head>=ring.size()) throw std::runtime_error("smart ring overflow");
        ring[tail++%ring.size()]=m;
        wake.notify_one();
    }
    void shutdown() {
        { std::lock_guard<std::mutex> guard(mutex); quit=true; }
        wake.notify_all();
        if (worker.joinable()) worker.join();
        if (device<0) return;
        own::DeviceGuard guard(device);
        if (dma) { cudaStreamSynchronize(dma); cudaStreamDestroy(dma); }
        if (compute) { cudaStreamSynchronize(compute); cudaStreamDestroy(compute); }
        if (work) cudaFree(work);
        if (parts) cudaFree(parts);
        for (auto event:ready) if (event) cudaEventDestroy(event);
        for (auto event:sent) if (event) cudaEventDestroy(event);
        if (stage) cudaFreeHost(stage);
        if (owns_arena && arena) cudaFree(arena);
    }
};

void upload(Engine& engine, const Layer& layer, int id, int slot, bool initializing, unsigned buffer=0) {
    // Only the startup pass can use a pageable source directly. During
    // decode even the fallback host memcpy runs on the DMA thread.
    const auto& w=layer.host;
    auto* base=static_cast<const uint8_t*>(layer.gpu.gate);
    const void* targets[]={base,layer.gpu.up,layer.gpu.down};
    size_t pos=buffer*engine.stage_stride;
    for (int r=0;r<3;++r) {
        const size_t size=plane_size(w.fmt,r);
        auto* dst=static_cast<uint8_t*>(const_cast<void*>(targets[r]))+size_t(slot)*size;
        const uint8_t* src=w.plane[r]+size_t(id)*size;
        if (engine.stage && !initializing) {
            std::memcpy(engine.stage+pos,src,size);
            src=engine.stage+pos;
        }
        cuda_ok(cudaMemcpyAsync(dst,src,size,cudaMemcpyHostToDevice,engine.dma));
        pos+=size;
    }
}

// Send contiguous runs of occupied slots. The map can contain holes and
// the GPU may have a spare that the next graph replay will publish.
void seed(Engine& engine, const Layer& layer, uint32_t patch=0, const bool* copied=nullptr) {
    const auto& slots=layer.slots();
    if (!engine.packet_bytes) {
        for (int id=0;id<experts;++id)
            if (slots[id]>=0 && (!copied || !copied[slots[id]])) upload(engine,layer,id,slots[id],true);
        if (patch) upload(engine,layer,patch&511,(patch>>19)&511,true);
        if (layer.look) for (int j=0;j<layer.look->n;++j) {
            const auto& p=layer.look->fills[j];
            upload(engine,layer,p.incoming,p.slot,true);
        }
        return;
    }
    std::array<int,experts> keys;
    keys.fill(-1);
    for (int id=0;id<experts;++id)
        if (slots[id]>=0 && (!copied || !copied[slots[id]])) keys[slots[id]]=id;
    if (patch) keys[(patch>>19)&511]=patch&511;
    if (layer.look) for (int j=0;j<layer.look->n;++j) {
        const auto& p=layer.look->fills[j];
        keys[p.slot]=p.incoming;
    }
    const auto& w=layer.host;
    const void* targets[]={layer.gpu.gate,layer.gpu.up,layer.gpu.down};
    for (int first=0;first<experts;) {
        if (keys[first]<0) { ++first; continue; }
        int n=1;
        while (n<Engine::packet && first+n<experts && keys[first+n]>=0) ++n;
        const auto bank=engine.next_packet++ & 1u;
        cuda_ok(cudaEventSynchronize(engine.sent[bank]));
        auto* chunk=engine.stage+bank*engine.packet_bytes;
        for (int r=0;r<3;++r) {
            const auto bytes=plane_size(w.fmt,r);
            for (int i=0;i<n;++i)
                std::memcpy(chunk+i*bytes,w.plane[r]+size_t(keys[first+i])*bytes,bytes);
            auto* dst=static_cast<uint8_t*>(const_cast<void*>(targets[r]))+size_t(first)*bytes;
            cuda_ok(cudaMemcpyAsync(dst,chunk,n*bytes,cudaMemcpyHostToDevice,engine.dma));
            chunk+=n*bytes;
        }
        cuda_ok(cudaEventRecord(engine.sent[bank],engine.dma));
        first+=n;
    }
}
} // namespace

void lock_planes(std::vector<Weights>& layers) {
    size_t bytes=0;
    for (const auto& w:layers) {
        if (!w.plane[0] || !w.plane[1] || !w.plane[2] || !w.fmt.bytes ||
            w.fmt.down_off!=2*w.fmt.up_off || w.fmt.down_off>=w.fmt.bytes ||
            w.fmt.bytes>(SIZE_MAX-bytes-(2u<<20))/experts)
            throw std::invalid_argument("invalid smart host plane");
        bytes+=experts*w.fmt.bytes;
    }
    if (!bytes) throw std::invalid_argument("empty smart host copy");
    auto storage=std::make_shared<Locked>();
    auto* base=storage->make(bytes);
    auto* ptr=base;
    auto copy=layers;
    for (auto& w:copy) {
        for (int r=0;r<3;++r) {
            const auto n=plane_size(w.fmt,r)*experts;
            std::memcpy(ptr,w.plane[r],n);
            w.plane[r]=ptr;
            ptr+=n;
        }
        w.locked=storage;
    }
    storage->seal(base,bytes);
    layers.swap(copy);
}

bool enabled() {
    static const bool on=[] {
        const auto* v=std::getenv("STRATA_HY4_FLASH_SMART_CACHE");
        return v && std::strcmp(v,"1")==0;
    }();
    return on;
}

bool uses_q8_1(int gu, int down) {
#ifdef STRATA_HY41_SM86_MOE
    return sm86::bytes(gu) && sm86::bytes(down);
#else
    (void)gu;
    (void)down;
    return false;
#endif
}

Config config_from_env() {
    Config c;
    c.pin_pct=env_int("STRATA_HY4_FLASH_SMART_PIN_PCT",c.pin_pct,100);
    c.min_picks=env_int("STRATA_HY4_FLASH_SMART_MIN_PICKS",c.min_picks,65535);
    c.moves=env_int("STRATA_HY4_FLASH_SMART_MOVES",c.moves,max_blocks);
    c.canonical=env_int("STRATA_HY4_FLASH_SMART_CANONICAL",0,1)!=0;
    c.freeze=env_int("STRATA_HY4_FLASH_SMART_FREEZE",0,1)!=0;
    c.locked_ram=env_int("STRATA_HY4_FLASH_SMART_LOCKED_RAM",0,1)!=0;
    if (const auto* s=std::getenv("STRATA_HY4_FLASH_SMART_PROFILE")) c.profile=s;
    if (const auto* s=std::getenv("STRATA_HY4_FLASH_SMART_SAVE_PROFILE")) c.save_profile=s;
    c.peer=own::peer_device();
    c.peer_bytes=size_t(env_int("STRATA_HY4_FLASH_SMART_PEER_GIB",c.peer>=0?22:0,512))<<30;
    return c;
}

struct SmartExpertCache::Impl {
    CpuExperts& cpu;
    const Config cfg;
    Engine primary, peer;
    std::array<std::unique_ptr<Layer>,max_blocks> layers;
    int count=0;
    uint64_t round=0;
    Mail* host=nullptr;
    BatchNote *batch=nullptr, *device_batch=nullptr;
    int fill_width=1;
    Slot* map=nullptr;
    std::atomic<bool> stop{false};
    std::thread service;
    mutable std::mutex mutex;
    std::string error;
    Stats stats;
    uint64_t hinted_layers=0, hinted_moves=0;
    bool initialized=false, lookahead=false;
    int budget=0;
    uint64_t pf_sent=0, pf_committed=0, pf_matched=0, pf_timely=0, pf_hits=0, pf_bytes=0;
    size_t capacity_bytes=0, prompt_bytes=0;
    // Only the synchronized trunk changes the loan. Ordered GPU consumers
    // see the newly committed prefix after the bank copy and DMA fence.
    size_t ready_bytes=0;
    bool from_banks=false;
    int next_layer=0, copied_count=0;
    std::array<bool,experts> copied{};
    cudaEvent_t seeded=nullptr;

    Impl(CpuExperts& executor, const Config& config):cpu(executor),cfg(config) {}
    ~Impl() {
        stop.store(true);
        if (service.joinable()) service.join();
        primary.shutdown();
        peer.shutdown();
        if (seeded) cudaEventDestroy(seeded);
        if (map) cudaFree(map);
        if (host) cudaFreeHost(host);
        if (batch) cudaFreeHost(batch);
        if (!initialized) return;
        if (!cfg.save_profile.empty() && error.empty()) {
            std::ofstream f(cfg.save_profile);
            for (const auto& l:layers) if (l)
                for (int i=0;i<experts;++i) if (l->observations[i])
                    f<<l->host.block<<' '<<i<<' '<<l->observations[i]<<'\n';
            f.close();
            if (!f) std::fprintf(stderr,"HY4_FLASH_SMART_ERROR cannot save answer profile\n");
        }
        const auto& a=stats;
        // matched_moves counts fills used on the acknowledgement window.
        // pf_hits counts all routed picks until the prefetched ID is evicted.
        if (lookahead)
            std::fprintf(stderr,"HY4_FLASH_SMART_PREFETCH enqueued=%llu committed=%llu matched_moves=%llu pf_hits=%llu h2d_bytes=%llu same_window=%llu\n",
                (unsigned long long)pf_sent,(unsigned long long)pf_committed,(unsigned long long)pf_matched,
                (unsigned long long)pf_hits,(unsigned long long)pf_bytes,(unsigned long long)pf_timely);
        if (cfg.hints)
            std::fprintf(stderr,"HY4_FLASH_SMART_HINTS layers=%llu matched_moves=%llu\n",
                         (unsigned long long)hinted_layers,(unsigned long long)hinted_moves);
        std::fprintf(stderr,"HY4_FLASH_SMART_STATS layers=%llu picks=%llu hits=%llu pinned=%llu peer=%llu"
            " cpu_unique=%llu compute_ms=%.3f return_bytes=%llu scheduled=%llu committed=%llu evictions=%llu"
            " dma_bytes=%llu seed_bytes=%llu prompt_d2d_bytes=%llu\n",
            (unsigned long long)a.layers,(unsigned long long)a.picks,(unsigned long long)a.hits,
            (unsigned long long)a.pinned_hits,(unsigned long long)a.peer_hits,(unsigned long long)a.jobs,
            double(a.cpu_ns)*1e-6,(unsigned long long)a.return_bytes,(unsigned long long)a.moves,
            (unsigned long long)a.committed,(unsigned long long)a.evictions,(unsigned long long)a.dma_bytes,
            (unsigned long long)a.seed_bytes,(unsigned long long)a.prompt_d2d_bytes);
    }
    void fail(const char* why) {
        std::lock_guard<std::mutex> guard(mutex);
        if (error.empty()) {
            error=why;
            std::fprintf(stderr,"HY4_FLASH_SMART_ERROR %s\n",why);
        }
        own::store_release(&host->error,1u);
        stop.store(true);
    }
    void init_engine(Engine& e, int dev, void* arena, size_t bytes, size_t max_size) {
        e.device=dev;
        own::DeviceGuard guard(dev);
        int current=-1;
        cuda_ok(cudaGetDevice(&current));
        if (current!=dev) throw std::runtime_error("smart GPU selection failed");
        e.arena=static_cast<uint8_t*>(arena);
        if (!arena) {
            e.owns_arena=true;
            cuda_ok(cudaMalloc(&e.arena,bytes));
            cuda_ok(cudaMalloc(&e.parts,rows*width*sizeof(float)));
            cuda_ok(cudaStreamCreateWithFlags(&e.compute,cudaStreamNonBlocking));
        }
        if (cfg.canonical) {
            int least=0, greatest=0;
            cuda_ok(cudaDeviceGetStreamPriorityRange(&least,&greatest));
            cuda_ok(cudaStreamCreateWithPriority(&e.dma,cudaStreamNonBlocking,least));
            for (unsigned i=0;i<e.depth;++i)
                cuda_ok(cudaEventCreateWithFlags(&e.ready[i],cudaEventDisableTiming));
            e.stage_stride=max_size;
        } else cuda_ok(cudaStreamCreateWithFlags(&e.dma,cudaStreamNonBlocking));
        cuda_ok(cudaHostGetDevicePointer(reinterpret_cast<void**>(&e.mail),host,0));
        if ((cfg.prompt_bytes || cfg.seed_from_prompt) && (!cfg.pinned_source || cfg.locked_ram)) {
            e.packet_bytes=max_size*Engine::packet;
            max_size=2*e.packet_bytes;
            for (auto& event:e.sent) cuda_ok(cudaEventCreateWithFlags(&event,cudaEventDisableTiming));
        }
        cuda_ok(cudaMalloc(&e.work,workspace_bytes()));
        if (!cfg.pinned_source || cfg.locked_ram)
            cuda_ok(cudaHostAlloc(&e.stage,e.packet_bytes ? max_size : max_size+(e.depth-1)*e.stage_stride,cudaHostAllocPortable));
    }
    void init(std::vector<Weights> src, void* arena, size_t bytes) {
        if (cfg.prompt_bytes>bytes || ((cfg.prompt_bytes || cfg.seed_from_prompt) && cfg.peer>=0))
            throw std::invalid_argument("invalid primary smart cache loan");
        capacity_bytes=bytes;
        prompt_bytes=cfg.prompt_bytes;
        from_banks=cfg.seed_from_prompt;
        ready_bytes=from_banks ? 0 : bytes-prompt_bytes;
        if (src.empty() || !arena || !bytes || cfg.moves<0 || cfg.moves>max_blocks ||
            cfg.min_picks<1 || cfg.min_picks>65535 || (cfg.peer>=0)!=(cfg.peer_bytes!=0) ||
            (cfg.peer>=0 && src.size()<2)) throw std::invalid_argument("invalid smart cache configuration");
        if (!cfg.save_profile.empty() && cfg.save_profile==cfg.profile)
            throw std::invalid_argument("smart profile output must differ from input");
        size_t total=0, max_size=0;
        int last=-1;
        for (const auto& w:src) {
            const auto& f=w.fmt;
            std::string why;
            cpu::NativeFmt checked;
            if (w.block<=last || w.block>=max_blocks || !w.plane[0] || !w.plane[1] || !w.plane[2] ||
                f.n_embd!=width || f.n_ff!=width || f.had_gu || f.had_d ||
                !CpuExperts::make_format(f.gu_type,f.d_type,width,width,f.swiglu_clamp,checked,why) ||
                checked.up_off!=f.up_off || checked.down_off!=f.down_off || checked.bytes!=f.bytes)
                throw std::invalid_argument("invalid smart layer or weight geometry");
            last=w.block;
            total+=f.bytes;
            max_size=std::max(max_size,f.bytes);
        }
        count=int(src.size());
        std::vector<Counts> profile(last+1);
        if (!cfg.profile.empty()) {
            std::ifstream stream(cfg.profile);
            if (!stream) throw std::runtime_error("cannot open answer profile");
            profile=read_profile(stream,last+1);
        }
        // Balance whole layers in proportion to VRAM, allowing unequal
        // expert sizes. No expert weights cross the GPU-to-GPU boundary.
        int split=count;
        size_t a=total;
        int dev=-1;
        cuda_ok(cudaGetDevice(&dev));
        if (cfg.peer>=0) {
            if (dev==cfg.peer) throw std::invalid_argument("smart peer is the primary GPU");
            a=src[0].fmt.bytes;
            split=1;
            const double target=double(total)*double(bytes)/(double(bytes)+cfg.peer_bytes);
            while (split<count-1 && a+src[split].fmt.bytes*.5<target) a+=src[split++].fmt.bytes;
        }
        const int local_slots=int(std::min<size_t>(experts,bytes/a));
        const int remote_slots=split==count?0:int(std::min<size_t>(experts,cfg.peer_bytes/(total-a)));
        if (local_slots<2 || (cfg.peer>=0 && remote_slots<2))
            throw std::runtime_error("smart cache needs at least two physical slots per layer");
        lookahead=cfg.canonical && !cfg.freeze && cfg.hints && cfg.peer<0 && cfg.moves &&
                  local_slots<experts && env_int("STRATA_HY4_FLASH_SMART_PREFETCH",0,1);
        if (lookahead) {
            const int requested=env_int("STRATA_HY4_FLASH_SMART_WIDTH",1,max_fills);
            fill_width=std::clamp(requested,1,local_slots/2);
        }
        const bool weighted=cfg.peer<0 && local_slots<experts && !cfg.profile.empty() &&
                            env_int("STRATA_HY4_FLASH_SMART_WEIGHTED",0,1);
        const auto layout=weighted ? allocate_slots(src,profile,bytes,local_slots,fill_width)
                                   : std::vector<int>(count,local_slots);
        size_t primary_bytes=0;
        for (int i=0;i<split;++i) primary_bytes+=layout[i]*src[i].fmt.bytes;
        if (primary_bytes>bytes) throw std::runtime_error("smart cache layout exceeds primary arena");
        if (weighted) {
            std::fprintf(stderr,"HY4_FLASH_SMART_LAYOUT uniform=%d bytes=%zu unused=%zu slots=",
                         local_slots,primary_bytes,bytes-primary_bytes);
            for (int i=0;i<count;++i) std::fprintf(stderr,"%s%d",i?",":"",layout[i]);
            std::fprintf(stderr,"\n");
        }
        cuda_ok(cudaHostAlloc(&host,sizeof(Mail),cudaHostAllocMapped|cudaHostAllocPortable));
        std::memset(host,0,sizeof(Mail));
        cuda_ok(cudaMalloc(&map,max_blocks*experts*sizeof(Slot)));
        if (fill_width>1) {
            primary.depth=2*fill_width;
            cuda_ok(cudaHostAlloc(&batch,max_blocks*sizeof(BatchNote),cudaHostAllocMapped|cudaHostAllocPortable));
            std::memset(batch,0,max_blocks*sizeof(BatchNote));
            cuda_ok(cudaHostGetDevicePointer(reinterpret_cast<void**>(&device_batch),batch,0));
            std::fprintf(stderr,"HY4_FLASH_SMART_RING depth=%u fills_per_layer=%d\n",primary.depth,fill_width);
        }
        init_engine(primary,dev,arena,bytes,max_size);
        cuda_ok(cudaEventCreateWithFlags(&seeded,cudaEventDisableTiming));
        stats.peer_bytes=remote_slots*(total-a);
        if (cfg.peer>=0) init_engine(peer,cfg.peer,nullptr,stats.peer_bytes,max_size);
        if (cfg.locked_ram && !std::all_of(src.begin(),src.end(),[](const Weights& w){return bool(w.locked);}))
            lock_planes(src);
        uint8_t* ptr=primary.arena;
        int pinned=0, resident=0, capacity=0, q8_layers=0;
        for (int i=0;i<count;++i) {
            const auto& w=src[i];
            const bool remote=i>=split;
            auto& engine=remote?peer:primary;
            if (i==split) ptr=peer.arena;
            const int n=remote?remote_slots:layout[i];
            auto& l=layers[w.block];
            l=std::make_unique<Layer>(w,i,remote,n,ptr,profile[w.block],cfg.pin_pct,fill_width);
            l->host.fmt.q8_1=uses_q8_1(w.fmt.gu_type,w.fmt.d_type);
            q8_layers+=l->host.fmt.q8_1;
            ptr+=n*w.fmt.bytes;
            if (!remote) l->arena_end=size_t(ptr-primary.arena);
            const auto& policy=l->policy;
            if (lookahead) l->look=std::make_unique<Lookahead>(policy);
            pinned+=policy.pinned();
            resident+=policy.size();
            capacity+=policy.capacity();
            cuda_ok(cudaMemcpy(map+w.block*experts,policy.slots().data(),sizeof(Slots),cudaMemcpyHostToDevice));
            if (l->arena_end>ready_bytes) continue;
            stats.seed_bytes+=policy.size()*w.fmt.bytes;
            own::DeviceGuard selected(engine.device);
            seed(engine,*l);
        }
        for (Engine* e:{&primary,&peer}) if (e->device>=0) {
            own::DeviceGuard guard(e->device);
            cuda_ok(cudaStreamSynchronize(e->dma));
            e->worker=std::thread([this,e]{dma_loop(*e);});
        }
        stats.capacity=capacity;
        stats.resident=resident;
        service=std::thread([this]{serve();});
        initialized=true;
        std::fprintf(stderr,"HY4_FLASH_SMART_INIT primary_layers=%d peer_layers=%d primary_slots=%d peer_slots=%d"
            " primary_bytes=%zu peer_bytes=%zu capacity=%d resident=%d pinned=%d moves=%d min_picks=%d freeze=%d host=%s q8_1_layers=%d canonical=%d\n",
            split,count-split,weighted ? -1 : local_slots,remote_slots,primary_bytes,size_t(stats.peer_bytes),
            capacity,resident,pinned,cfg.moves,cfg.min_picks,int(cfg.freeze),
            cfg.locked_ram?"mlock":cfg.pinned_source?"registered":"staged",q8_layers,int(cfg.canonical));
    }
    void dma_loop(Engine& e) try {
        cuda_ok(cudaSetDevice(e.device));
        for (;;) {
            Move moves[2*max_fills];
            unsigned n=0;
            {
                std::unique_lock<std::mutex> lock(e.mutex);
                e.wake.wait(lock,[&]{return e.quit || e.tail!=e.head;});
                if (e.quit) return;
                do { moves[n++]=e.ring[e.head++%e.ring.size()]; }
                while (cfg.canonical && n<e.depth && e.head!=e.tail);
            }
            for (unsigned i=0;i<n;++i) {
                const auto& m=moves[i];
                upload(e,*m.layer,m.patch.incoming,m.patch.slot,false,i);
                if (cfg.canonical) cuda_ok(cudaEventRecord(e.ready[i],e.dma));
            }
            for (unsigned i=0;i<n;++i) {
                const auto& m=moves[i];
                if (cfg.canonical) {
                    for (;;) {
                        auto status=cudaEventQuery(e.ready[i]);
                        if (status!=cudaErrorNotReady) { cuda_ok(status); break; }
                        if (stop.load()) return;
                        std::this_thread::sleep_for(std::chrono::microseconds(20));
                    }
                } else cuda_ok(cudaStreamSynchronize(e.dma));
                // One release word covers all three planes. The old slot
                // stays owned until publish applies it and serve sees the ack.
                const int b=m.layer->host.block;
                if (!batch) own::store_release(&host->patch[b],m.patch.encode());
                else if (m.publish) own::store_release(&batch[b].ready,uint32_t(m.publish));
                if (cfg.canonical) e.outstanding.fetch_sub(1,std::memory_order_relaxed);
            }
        }
    } catch (const std::exception& ex) { fail(ex.what()); }

    void peer_hot(const Layer& l, int nt) {
        auto& e=peer;
        auto* work=e.work;
        const auto& fmt=l.host.fmt;
        cuda_ok(cudaMemcpyAsync(&work->frame,&host->frame,offsetof(Frame,input)+nt*(cfg.canonical && fmt.q8_1 ? fmt.act_bytes : width*sizeof(float)),
                                cudaMemcpyHostToDevice,e.compute));
        hot(l.gpu,fmt.gu_type,fmt.d_type,fmt.swiglu_clamp,work,work->frame.input,work->frame.ids,work->frame.index,
            e.parts,nt,e.compute,cfg.canonical);
        cuda_ok(cudaPeekAtLastError());
    }
    void peer_merge(int nt, uint32_t epoch) {
        auto& e=peer;
        auto* work=e.work;
        merge<true><<<nt*width/256,256,0,e.compute>>>(e.mail,true,work->frame.index,e.parts,work->frame.weights,nullptr,cfg.canonical);
        peer_signal<<<1,32,0,e.compute>>>(e.mail,epoch);
        cuda_ok(cudaPeekAtLastError());
    }
    // Called on publication of L, before its CPU work. Never wait for H2D
    // on the trunk. The normal patch/ack path handles late copies and loans.
    void prefetch(int b) {
        for (int d=1;d<=2 && budget && primary.can_defer();++d) {
            const int dst=b+d;
            if (dst>=max_blocks || dst>=cfg.hint_blocks || !layers[dst]) continue;
            auto& next=*layers[dst];
            const auto hints=cfg.hints[dst].word.load(std::memory_order_relaxed);
            if (batch) {
                const int available=int(primary.depth)-int(primary.outstanding.load(std::memory_order_relaxed));
                auto& look=*next.look;
                const int n=look.plan(next.policy,hints,round,std::min({budget,available,fill_width}),cfg.min_picks);
                if (!n) continue;
                primary.outstanding.fetch_add(n,std::memory_order_relaxed);
                for (int j=0;j<n;++j) {
                    const auto& p=look.fills[j];
                    batch[dst].words[j]=p.encode();
                    hinted_moves+=Hints::contains(hints,p.incoming);
                    primary.push({&next,p,j==n-1 ? n : 0});
                }
                budget-=n;
                pf_sent+=n;
                continue;
            }
            if (!hints) continue;
            const Patch patch=next.look->propose(next.policy,hints);
            if (patch.incoming<0) continue;
            next.look->issued=round;
            primary.outstanding.fetch_add(1,std::memory_order_relaxed);
            primary.push({&next,patch});
            --budget;
            ++pf_sent;
            ++hinted_moves;
        }
    }
    void serve() try {
        if (peer.device>=0) cuda_ok(cudaSetDevice(peer.device));
        const int core=cpu::planned_host_core();
        if (core>=0 && !cpu::pin_current_thread(core).valid)
            std::fprintf(stderr,"HY4_FLASH_SMART_CPU coordinator affinity unavailable\n");
        uint32_t previous=0;
        unsigned idle=0;
        while (!stop.load()) {
            const uint32_t epoch=own::load_acquire(&host->request);
            if (epoch==previous) {
                if (++idle<100000) strata_cpu_pause();
                else { idle=100000; std::this_thread::sleep_for(std::chrono::microseconds(50)); }
                continue;
            }
            idle=0;
            const int b=host->block, nt=host->tokens;
            if (epoch!=previous+1 || b<0 || b>=max_blocks || !layers[b] || nt<1 || nt>kWindowTokens)
                throw std::runtime_error("invalid smart mailbox request");
            previous=epoch;
            auto& l=*layers[b];
            auto& policy=l.policy;
            auto& f=host->frame;
            const int applied=batch ? int(batch[b].applied) : 0;
            if (applied) {
                l.look->commit(batch[b],fill_width);
                own::store_release(&batch[b].ready,0u);
            }
            const auto patch=host->applied;
            if (patch) {
                if (l.look) l.look->acknowledge(patch);
                else policy.acknowledge(patch);
                own::store_release(&host->patch[b],0u);
            }
            if (!l.ordinal) {
                ++round;
                budget=std::min(count*fill_width,cfg.moves*nt);
            }
            const auto before=pf_sent;
            if (lookahead) prefetch(b);
            int hits=0, pinned=0, unique=0, best=-1;
            if (l.look) l.look->heat.advance_tokens(nt);
            uint8_t seen[experts]={};
            const int picks=nt*kWindowTopK;
            for (int i=0;i<picks;++i) {
                const int id=f.ids[i];
                if (id<0 || id>=experts) throw std::runtime_error("invalid smart expert id");
                const auto bit=uint8_t(1u<<(i/16));
                if (seen[id]&bit) throw std::runtime_error("duplicate smart expert id");
                unique+=!seen[id];
                seen[id]|=bit;
                const int slot=l.slots()[id];
                if (l.look) {
                    auto& heat=l.look->heat;
                    heat.observe(id);
                    if (batch) l.look->last[id]=round;
                    if (slot<0 && heat.score(id)>=cfg.min_picks &&
                        (best<0 || heat.score(id)>heat.score(best))) best=id;
                    if (slot>=0 && l.look->forecast[id]) ++pf_hits;
                }
                const bool miss=(host->masks[i/16]>>(i%16))&1;
                if ((slot<0)!=miss || (l.peer && slot!=f.index[i]))
                    throw std::runtime_error("smart CPU/GPU map mismatch");
                hits+=!miss;
                pinned+=!miss && slot<policy.pinned();
                if (nt==1 && !cfg.save_profile.empty()) ++l.observations[id];
            }
            if (l.peer) {
                peer_hot(l,nt);
                if (!cfg.canonical) peer_merge(nt,epoch);
            }
            if (patch && l.look && l.look->predicted) {
                ++pf_committed;
                pf_timely+=l.look->issued==round;
                pf_bytes+=l.host.fmt.bytes;
                pf_matched+=seen[patch&511]!=0;
            }
            for (int j=0;j<applied;++j) {
                ++pf_committed;
                pf_timely+=l.look->issued==round;
                pf_bytes+=l.host.fmt.bytes;
                pf_matched+=seen[l.look->fills[j].incoming]!=0;
            }
            auto& owner=l.peer?peer:primary;
            // Rotate reactive admissions over layers.
            const int quota=std::min(count,cfg.canonical ? std::min(2,cfg.moves) : cfg.moves*nt);
            const bool admit=!cfg.freeze && (l.ordinal+round*quota)%count < unsigned(quota)
                             && (!cfg.canonical || owner.can_defer());
            const uint64_t hints=cfg.hints && b<cfg.hint_blocks ? cfg.hints[b].take() : 0;
            Patch move;
            if (l.look) {
                if (!batch && admit && budget && best>=0) move=l.look->propose(policy,0,best);
                if (move.incoming>=0) --budget;
            } else move=policy.observe(f.ids,picks,admit,cfg.min_picks,hints);
            if (hints) {
                ++hinted_layers;
                hinted_moves+=move.incoming>=0 && Hints::contains(hints,move.incoming);
            }
            if (move.incoming>=0) {
                if (lookahead) {
                    owner.outstanding.fetch_add(1,std::memory_order_relaxed);
                    owner.push({&l,move});
                } else if (cfg.canonical) owner.deferred[owner.pending++]={&l,move};
                else owner.push({&l,move});
            }
            int jobs=0;
            uint64_t ns=0;
            if (hits<picks) {
                const auto t=Clock::now();
                std::string why;
                if (!cpu.compute_masked(l.host.fmt,l.host.plane,f.ids,f.weights,host->masks,
                                        nt,f.input,host->partial,why,&jobs,
                                        cfg.canonical ? host->cold : nullptr,
                                        cfg.canonical && l.host.fmt.q8_1 ? f.packed : nullptr)) throw std::runtime_error(why);
                ns=std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-t).count();
                profile::host_compute(ns, nt);
            }
            // The peer reads CPU ranks only after their stores complete.
            if (l.peer && cfg.canonical) peer_merge(nt,epoch);
            {
                std::lock_guard<std::mutex> guard(mutex);
                stats.moves+=pf_sent-before;
                ++stats.layers;
                stats.picks+=picks;
                stats.unique+=unique;
                stats.hits+=hits;
                stats.pinned_hits+=pinned;
                if (l.peer) stats.peer_hits+=hits;
                stats.jobs+=jobs;
                stats.cpu_ns+=ns;
                if (cfg.canonical) stats.return_bytes+=(picks-hits)*width*sizeof(float);
                else for (int t=0;t<nt;++t)
                    if (host->masks[t]) stats.return_bytes+=width*sizeof(uint16_t);
                if (patch) {
                    ++stats.committed;
                    if ((patch>>9)&1023) ++stats.evictions;
                    else ++stats.resident;
                    stats.dma_bytes+=l.host.fmt.bytes;
                }
                for (int j=0;j<applied;++j) {
                    ++stats.committed;
                    if (l.look->fills[j].victim>=0) ++stats.evictions;
                    else ++stats.resident;
                    stats.dma_bytes+=l.host.fmt.bytes;
                }
                if (move.incoming>=0) {
                    ++stats.moves;
                }
            }
            own::store_release(&host->cpu_done,epoch);
            if (cfg.canonical && l.ordinal+1==count) {
                primary.flush();
                peer.flush();
            }
        }
    } catch (const std::exception& ex) { fail(ex.what()); }
};

SmartExpertCache::SmartExpertCache(const std::vector<Weights>& w, void* arena, size_t bytes,
                                   CpuExperts& cpu, const Config& cfg):impl_(std::make_unique<Impl>(cpu,cfg)) {
    impl_->init(w,arena,bytes);
}
SmartExpertCache::~SmartExpertCache()=default;

void SmartExpertCache::lend_prompt(size_t bytes, bool from_banks) {
    auto& a=*impl_;
    std::string why;
    if (!check(why)) throw std::runtime_error(why);
    // A separate prompt workspace leaves the cache intact. The peer
    // can enter and leave that path without borrowing either arena.
    if (!bytes && !a.prompt_bytes && !from_banks && !a.from_banks) return;
    if (bytes>a.capacity_bytes || a.peer.device>=0)
        throw std::invalid_argument("invalid smart prompt arena size or peer configuration");
    if (bytes==a.prompt_bytes && !a.from_banks) return;
    if (a.from_banks) cuda_ok(cudaStreamSynchronize(a.primary.dma));
    // The caller has synchronized the trunk. Acquire the CPU mirror before
    // reading slots, then drain even the spare that is still unpublished.
    if (own::load_acquire(&a.host->cpu_done)!=own::load_acquire(&a.host->request))
        throw std::runtime_error("smart prompt overlaps a decode request");
    const auto deadline=Clock::now()+std::chrono::seconds(30);
    for (const auto& layer:a.layers) if (layer && layer->busy()) {
        const int b=layer->host.block;
        while (!own::load_acquire(a.batch ? &a.batch[b].ready : &a.host->patch[b])) {
            if (!check(why)) throw std::runtime_error(why);
            if (Clock::now()>deadline) throw std::runtime_error("smart prompt DMA drain timed out");
            std::this_thread::yield();
        }
    }
    const size_t to=a.capacity_bytes-bytes;
    a.prompt_bytes=bytes;
    a.from_banks=false;
    a.copied_count=0;
    a.copied.fill(false);
    if (a.ready_bytes>=to) { a.ready_bytes=to; return; }
    if (from_banks) {
        a.next_layer=0;
        a.from_banks=true;
        return;
    }
    // A cancelled prompt, a final residual loan or a direct return to
    // decode has no more banks. Complete any uncovered layers from RAM.
    uint64_t sent=0;
    for (const auto& p:a.layers) {
        if (!p || p->arena_end<=a.ready_bytes || p->arena_end>to) continue;
        const auto patch=own::load_acquire(&a.host->patch[p->host.block]);
        seed(a.primary,*p,patch);
        sent+=(p->size()+int(bool(patch))+(p->look ? p->look->n : 0))*p->host.fmt.bytes;
    }
    cuda_ok(cudaStreamSynchronize(a.primary.dma));
    std::lock_guard<std::mutex> guard(a.mutex);
    a.stats.seed_bytes+=sent;
    a.ready_bytes=to;
}

void SmartExpertCache::restore_bank(int b,const ExpertGroup& bank,const int32_t* ids,int n,void* stream) {
    auto& a=*impl_;
    if (!a.from_banks) return;
    if (b<0 || b>=max_blocks || !a.layers[b] || !stream || !ids || n<1 || n>experts)
        throw std::invalid_argument("invalid smart prompt bank");
    const auto& l=*a.layers[b];
    if (l.arena_end<=a.ready_bytes || l.arena_end>a.capacity_bytes-a.prompt_bytes) return;
    if (l.ordinal!=a.next_layer) throw std::runtime_error("unordered smart prompt bank");
    const auto& slots=l.slots();
    const void* src[]={bank.gate,bank.up,bank.down};
    const size_t stride[]={bank.gate_stride,bank.up_stride,bank.down_stride};
    const void* dst[]={l.gpu.gate,l.gpu.up,l.gpu.down};
    for (int i=0;i<n;++i) {
        if (ids[i]<0 || ids[i]>=experts) throw std::invalid_argument("invalid smart bank key");
        const int slot=slots[ids[i]];
        if (slot<0 || a.copied[slot]) continue;
        for (int r=0;r<3;++r) {
            const size_t bytes=plane_size(l.host.fmt,r);
            if (!src[r] || stride[r]<bytes) throw std::invalid_argument("short smart bank plane");
            auto* out=static_cast<uint8_t*>(const_cast<void*>(dst[r]))+slot*bytes;
            auto* in=static_cast<const uint8_t*>(src[r])+i*stride[r];
            cuda_ok(cudaMemcpyAsync(out,in,bytes,cudaMemcpyDeviceToDevice,static_cast<cudaStream_t>(stream)));
        }
        a.copied[slot]=true;
        ++a.copied_count;
    }
}

void SmartExpertCache::finish_prompt_layer(int b,void* stream) {
    auto& a=*impl_;
    if (!a.from_banks) return;
    if (b<0 || b>=max_blocks || !a.layers[b] || !stream)
        throw std::invalid_argument("invalid smart prompt completion");
    const auto& l=*a.layers[b];
    if (l.ordinal!=a.next_layer) throw std::runtime_error("unordered smart prompt layer");
    const size_t limit=a.capacity_bytes-a.prompt_bytes;
    if (l.arena_end>a.ready_bytes && l.arena_end<=limit) {
        const auto patch=own::load_acquire(&a.host->patch[b]);
        const int missing=l.size()-a.copied_count+int(bool(patch))+(l.look ? l.look->n : 0);
        if (missing) {
            // D2D on the trunk and H2D on the copy stream write disjoint
            // slots. The bank cannot be overwritten before its used event.
            seed(a.primary,l,patch,a.copied.data());
            cuda_ok(cudaEventRecord(a.seeded,a.primary.dma));
            cuda_ok(cudaStreamWaitEvent(static_cast<cudaStream_t>(stream),a.seeded,0));
        }
        std::lock_guard<std::mutex> guard(a.mutex);
        a.stats.prompt_d2d_bytes+=a.copied_count*l.host.fmt.bytes;
        a.stats.seed_bytes+=missing*l.host.fmt.bytes;
        a.ready_bytes=l.arena_end;
        a.copied.fill(false);
        a.copied_count=0;
    }
    if (++a.next_layer==a.count) {
        a.from_banks=false;
        a.ready_bytes=limit;
    }
}

int SmartExpertCache::prompt_slots(int b,ExpertGroup& group,int32_t* slots) const {
    const auto& a=*impl_;
    if (b<0 || b>=max_blocks || !a.layers[b] || !slots || a.peer.device>=0)
        throw std::invalid_argument("invalid smart prompt block");
    const auto& l=*a.layers[b];
    if (l.arena_end>a.ready_bytes) {
        // No published mapping for this layer during the loan. All active
        // experts will use the two streaming banks instead.
        std::fill_n(slots,experts,-1);
        return 0;
    }
    group=l.gpu;
    std::copy_n(l.slots().data(),experts,slots);
    return l.physical;
}

void SmartExpertCache::run(int b, const float* x, const int32_t* ids, const float* weights,
                           float* parts, float* latent, int nt, void* stream) const {
    auto& a=*impl_;
    if (a.prompt_bytes || a.from_banks || b<0 || b>=max_blocks || !a.layers[b] || nt<1 || nt>kWindowTokens || !stream || !x ||
        !ids || !weights || !parts || !latent) throw std::invalid_argument("bad smart dispatch");
    auto& l=*a.layers[b];
    const auto& fmt=l.host.fmt;
    auto s=static_cast<cudaStream_t>(stream);
    auto* work=a.primary.work;
    auto* mail=a.primary.mail;
    if (a.device_batch) apply_fills<<<1,32,0,s>>>(a.device_batch+b,a.map+b*experts);
    publish<<<1,256,0,s>>>(mail,b,l.peer,a.map+b*experts,work->index,ids,weights,x,nt,
                           a.cfg.canonical && fmt.q8_1 ? work->frame.packed : nullptr);
    if (profile::active && !l.peer) profile::start("moe_gemm_gpu", s);
    if (!l.peer)
        hot(l.gpu,fmt.gu_type,fmt.d_type,fmt.swiglu_clamp,work,x,ids,work->index,parts,nt,s,a.cfg.canonical);
    if (profile::active) {
        if (!l.peer) profile::stop(s);
        profile::start("moe_wait", s);
    }
    wait_results<<<1,32,0,s>>>(mail,l.peer);
    if (profile::active) profile::stop(s);
    merge<false><<<nt*width/256,256,0,s>>>(mail,l.peer,work->index,parts,weights,latent,a.cfg.canonical);
    cuda_ok(cudaPeekAtLastError());
}

const int32_t* SmartExpertCache::prefill_view(int b, ExpertGroup& group, int& slots, void* stream) const {
    const auto& a=*impl_;
    if (b<0 || b>=max_blocks || !a.layers[b] || !stream)
        throw std::invalid_argument("bad smart prefill block");
    const auto& l=*a.layers[b];
    if (l.peer || l.arena_end>a.ready_bytes) return nullptr;
    auto* out=a.primary.work->prefill;
    expand_slots<<<1,experts,0,static_cast<cudaStream_t>(stream)>>>(a.map+b*experts,out);
    cuda_ok(cudaPeekAtLastError());
    group=l.gpu;
    slots=l.physical;
    return out;
}

bool SmartExpertCache::check(std::string& why) const {
    std::lock_guard<std::mutex> guard(impl_->mutex);
    if (!impl_->error.empty()) { why=impl_->error; return false; }
    if (const auto code=own::load_acquire(&impl_->host->error)) {
        why=code==2?"smart CPU/peer result timeout":"smart worker failure or epoch exhausted";
        return false;
    }
    return true;
}
Stats SmartExpertCache::stats() const {
    std::lock_guard<std::mutex> guard(impl_->mutex);
    return impl_->stats;
}
} // namespace strata::hy4_flash::smart
