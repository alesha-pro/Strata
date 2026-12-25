// Linux calibration: repeat one real expert in 512 distinct RAM locations
// (a working set > the LLC), then measure the masked lane during a sustained
// three-plane PCIe transfer. This is not an end-to-end decode benchmark.
#include "strata/hy4flash_gguf/cpu_experts.hpp"
#include "strata/hy4flash_gguf/cpu/pool.hpp"
#include "strata/hy4flash_gguf/cpu/own_rows.hpp"
#include <cuda_runtime.h>
#include <sys/mman.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <thread>

using namespace strata::hy4_flash;
using Clock=std::chrono::steady_clock;
constexpr int dim=1536;

static void check(cudaError_t e) {
    if (e!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
static double ms(Clock::time_point start) {
    return std::chrono::duration<double,std::milli>(Clock::now()-start).count();
}

// Same core ordering as the lane. Read two double arrays, write a third.
static void triad(int workers) {
    std::vector<int> cores;
    {
        cpu::ExpertPool pool(workers,true,false,cpu::PoolAffinity::All,0,true);
        cores=pool.worker_cores();
        if (pool.workers()!=workers || int(cores.size())<workers) throw std::runtime_error("too few cores");
    }
    const int n=32*1024*1024;
    std::vector<double> a(n), b(n,1.), c(n,2.);
    std::atomic<int> ready{0}, start{0}, done{0};
    std::vector<std::thread> threads;
    for (int j=0;j<workers;++j) threads.emplace_back([&,j] {
        if (!cpu::pin_current_thread(cores[j]).valid) std::terminate();
        const int lo=int(int64_t(n)*j/workers), hi=int(int64_t(n)*(j+1)/workers);
        ++ready;
        for (int k=1;k<=7;++k) {
            while (start.load()<k) std::this_thread::yield();
            for (int i=lo;i<hi;++i) a[i]=b[i]+k*c[i];
            ++done;
        }
    });
    while (ready.load()<workers) std::this_thread::yield();
    double best=0;
    for (int k=1;k<=7;++k) {
        auto t=Clock::now();
        start.store(k);
        while (done.load()<k*workers) std::this_thread::yield();
        if (k>1) best=std::max(best,24.*n/(ms(t)*1e6));
    }
    for (auto& thread:threads) thread.join();
    if (a.front()!=15 || a.back()!=15) throw std::runtime_error("triad mismatch");
    std::fprintf(stderr,"triad workers=%d best_GBps=%.2f\n",workers,best);
}

int main(int argc, char** argv) try {
    if (argc==2 && std::string(argv[1])=="triad") {
        for (int w : {8,16,24,32}) triad(w);
        return 0;
    }
    if (argc<4 || argc>6 || (argc==6 && std::string(argv[5])!="q8_1"))
        throw std::runtime_error("usage: smart_lane_bench GU DOWN expert.bin [iterations [q8_1]] | triad");
    const int gu=std::stoi(argv[1]), down=std::stoi(argv[2]), iters=argc>4?std::stoi(argv[4]):120;
    if (iters<10 || iters>10000) throw std::runtime_error("bad iterations");
    cpu::NativeFmt f;
    std::string err;
    if (!CpuExperts::make_format(gu,down,dim,dim,10,f,err)) throw std::runtime_error(err);
    f.q8_1=argc==6;
    std::fprintf(stderr,"activation=%s iterations=%d\n",f.q8_1?"Q8_1":"rule-E",iters);
    if (cpu::own_rows::best().tier==cpu::own_rows::Tier::Scalar) throw std::runtime_error("no SIMD tier");
    std::vector<uint8_t> sample(f.bytes);
    std::ifstream file(argv[3],std::ios::binary);
    if (!file.read((char*)sample.data(), f.bytes) || file.peek()!=EOF) throw std::runtime_error("wrong sample size");
    size_t bytes=f.bytes*512;
    void* mem=nullptr;
    if (posix_memalign(&mem,2u<<20,bytes) || madvise(mem,bytes,MADV_HUGEPAGE) || mlock(mem,bytes))
        throw std::runtime_error("cannot reserve aligned locked weights");
    auto* base=static_cast<uint8_t*>(mem);
    const size_t off[]={0,f.up_off,f.down_off,f.bytes};
    const uint8_t* planes[3];
    for (int p=0;p<3;++p) {
        planes[p]=base+512*off[p];
        for (int i=0;i<512;++i)
            std::memcpy(base+512*off[p]+i*(off[p+1]-off[p]),sample.data()+off[p],off[p+1]-off[p]);
    }
    check(cudaHostRegister(mem,bytes,cudaHostRegisterPortable));
    uint8_t* gpu=nullptr;
    check(cudaMalloc(&gpu,f.bytes));
    cudaStream_t stream;
    check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    auto copy=[&](int id) {
        for (int p=0;p<3;++p) {
            const size_t size=off[p+1]-off[p];
            check(cudaMemcpyAsync(gpu+off[p],planes[p]+id*size,size,cudaMemcpyHostToDevice,stream));
        }
    };
    std::vector<double> dma;
    cudaEvent_t start, finish;
    check(cudaEventCreate(&start)); check(cudaEventCreate(&finish));
    for (int i=-16;i<iters;++i) {
        check(cudaEventRecord(start,stream));
        copy((i*107+2048)&511);
        check(cudaEventRecord(finish,stream));
        check(cudaEventSynchronize(finish));
        float t;
        check(cudaEventElapsedTime(&t,start,finish));
        if (i>=0) dma.push_back(t);
    }
    std::sort(dma.begin(),dma.end());
    std::fprintf(stderr,"H2D gu=%d down=%d bytes=%zu median_ms=%.6f p90_ms=%.6f GBps=%.3f\n",
                 gu,down,f.bytes,dma[iters/2],dma[iters*9/10],f.bytes/(dma[iters/2]*1e6));
    float weights[kWindowEntries], x[dim*kWindowTokens];
    uint16_t out[dim*kWindowTokens];
    for (int i=0;i<kWindowEntries;++i) weights[i]=(i%16+1)/136.f;
    for (int i=0;i<dim*kWindowTokens;++i) x[i]=std::sin(i*.031f);
    std::printf("gu,down,workers,rows,misses,ms,p90_ms,copy_ms,load_GBps\n");
    for (int w : {8,16,24,32}) {
        CpuExperts pool(w,true);
        std::atomic<bool> stop{false};
        std::atomic<int> count{0};
        std::thread streaming([&]{
            for (int i=0;!stop.load();++i) {
                for (int j=0;j<16;++j) copy(((i*16+j)*73)&511);
                check(cudaStreamSynchronize(stream));
                count.fetch_add(16);
            }
        });
        auto affinity=cpu::pin_current_thread(cpu::planned_host_core());
        while (!count.load()) std::this_thread::yield();
        try {
            for (int m : {1,4,8}) for (int misses : {1,2,4,8,16}) {
                if (m>1 && misses>4) continue;
                const int reps=m==1 ? iters : std::max(10,iters/3);
                const int c0=count.load();
                const auto batch=Clock::now();
                uint32_t mask[kWindowTokens];
                std::fill_n(mask,m,(1u<<misses)-1);
                std::vector<double> times;
                for (int i=-10;i<reps;++i) {
                    int32_t ids[kWindowEntries];
                    for (int e=0;e<m*16;++e) ids[e]=((i+10)*37+(e%16))&511;
                    const auto t=Clock::now();
                    int unique=0;
                    if (!pool.compute_masked(f,planes,ids,weights,mask,m,x,out,err,&unique)) throw std::runtime_error(err);
                    if (unique!=misses) throw std::runtime_error("wrong job count");
                    if (i>=0) times.push_back(ms(t));
                }
                const double load=(count.load()-c0)*double(f.bytes)/(ms(batch)*1e6);
                std::sort(times.begin(),times.end());
                std::printf("%d,%d,%d,%d,%d,%.6f,%.6f,%.6f,%.3f\n",gu,down,w,m,misses,
                            times[reps/2],times[9*reps/10],dma[iters/2],load);
            }
        } catch (...) { stop=true; streaming.join(); throw; }
        stop=true; streaming.join();
        cpu::restore_thread_affinity(affinity);
        std::fflush(stdout);
    }
    check(cudaEventDestroy(start)); check(cudaEventDestroy(finish)); check(cudaStreamDestroy(stream));
    check(cudaFree(gpu)); check(cudaHostUnregister(mem)); munlock(mem,bytes); std::free(mem);
    return 0;
} catch (const std::exception& e) { std::fprintf(stderr,"%s\n",e.what()); return 1; }
