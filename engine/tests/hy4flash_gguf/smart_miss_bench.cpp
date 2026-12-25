// CPU-only, synthetic Q8_1 miss lane. Rotate through 512 experts (> LLC).
// Every other miss after token zero reuses an expert from the first token.
#include "strata/hy4flash_gguf/cpu_experts.hpp"
#include "strata/hy4flash_gguf/cpu/own_rows.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

using namespace strata::hy4_flash;
int main(int argc, char** argv) try {
    constexpr int d=1536, layers=42;
    const int workers=argc>1 ? std::stoi(argv[1]) : 32;
    const int repeats=argc>2 ? std::stoi(argv[2]) : 7;
    if (workers<1 || repeats<1) return 2;
    CpuExperts pool(workers,true);
    float x[d*8], weights[128];
    int32_t ids[128]={};
    uint32_t masks[8];
    uint16_t output[d*8];
    for (int i=0;i<d*8;++i) x[i]=std::sin(i*.031f);
    for (int i=0;i<128;++i) weights[i]=(i%16+1)/136.f;
    std::puts("type,bytes_per_expert,T,miss_pct,picks,unique,MB_per_step,median_ms,p90_ms");
    for (int type:{16,22,11}) {
        cpu::NativeFmt f;
        std::string why;
        if (!CpuExperts::make_format(type,type,d,d,10,f,why)) throw std::runtime_error(why);
        f.q8_1=true;
        std::vector<uint8_t> mem(f.bytes*512);
        const uint8_t* planes[]={mem.data(),mem.data()+512*f.up_off,mem.data()+512*f.down_off};
        uint32_t seed=42;
        for (size_t j=0;j<f.bytes;++j) mem[j]=(seed=1664525*seed+1013904223)>>24;
        for (size_t j=0;j<f.bytes;j+=cpu::own_rows::block_bytes(type)) {
            auto* h=mem.data()+j+(type==11?108:0);
            h[0]=0; h[1]=0x08;
        }
        for (int j=1;j<512;++j) std::memcpy(mem.data()+j*f.bytes,mem.data(),f.bytes);
        for (int nt:{1,4,8}) for (int pct:{15,25,35}) {
            std::vector<double> ms;
            int unique=0, picks=0;
            for (int it=-1;it<repeats;++it) {
                auto start=std::chrono::steady_clock::now();
                unique=picks=0;
                for (int l=0;l<layers;++l) {
                    for (int t=0;t<nt;++t) {
                        int n=16*pct, i=l*nt+t;
                        int k=(n*(i+1)+50)/100-(n*i+50)/100;
                        masks[t]=(1u<<k)-1;
                        picks+=k;
                        for (int r=0;r<k;++r)
                            ids[t*16+r]=((l+layers*(it+1))*53+r+(r%2?8*t:0))%512;
                    }
                    int jobs=0;
                    if (!pool.compute_masked(f,planes,ids,weights,masks,nt,x,output,why,&jobs))
                        throw std::runtime_error(why);
                    unique+=jobs;
                }
                double dt=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
                if (it>=0) ms.push_back(dt);
            }
            std::sort(ms.begin(),ms.end());
            std::printf("%d,%zu,%d,%d,%d,%d,%.2f,%.3f,%.3f\n",type,f.bytes,nt,pct,picks,unique,
                        unique*f.bytes/1e6,ms[repeats/2],ms[9*repeats/10]);
            std::fflush(stdout);
        }
    }
} catch (const std::exception& ex) {
    std::fprintf(stderr,"%s\n",ex.what());
    return 1;
}
