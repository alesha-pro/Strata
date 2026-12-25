// Check the real 1536-wide rows against an independent FP64 sum of the
// dequantized weights, not just a second implementation of the same dots.
#include "strata/hy4flash_gguf/cpu_experts.hpp"
#include "strata/hy4flash_gguf/cpu/own_rows.hpp"
#include "strata/quant/dequant.hpp"
#include "strata/quant/fp16.hpp"
#include "own/act_format.hpp"
#include "own/swiglu_math.hpp"
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

using namespace strata::hy4_flash;
namespace rows = cpu::own_rows;
namespace quant = strata::quant;
static void require(bool ok, const char* what) { if (!ok) throw std::runtime_error(what); }

static void fill(uint8_t* p, size_t size, int type) {
    static std::mt19937 gen(77);
    for (size_t i = 0; i < size; ++i) p[i] = uint8_t(gen());
    for (size_t i = 0; i < size; i += rows::block_bytes(type)) {
        const auto h = quant::fp32_to_fp16((int(gen()%1001)-500)*0.000001f);
        std::memcpy(p+i+(type==11 ? 108 : 0), &h, 2);
    }
}

static void rows_test(int type) {
    constexpr int K = 1536, R = 13, N = kWindowTokens;
    const size_t stride = rows::row_bytes(type,K);
    std::vector<uint8_t> w(stride*R);
    fill(w.data(),w.size(),type);
    own::ActBlock x[N][K/32];
    const void* xp[N];
    float gold[N][R] = {}, got[N][R] = {}, *gp[N], *op[N];
    for (int t=0; t<N; ++t) {
        float v[K];
        for (int i=0; i<K; ++i) v[i] = t==0 ? 0 : std::sin(.032*i+t)*(i%17);
        rows::best().quant(v,K,x[t]);
        xp[t]=x[t]; gp[t]=gold[t]; op[t]=got[t];
    }
    rows::scalar_kernels().for_type(type)(w.data(),stride,K,xp,N,1,R,gp);
    for (int n=1; n<=N; ++n) {
        rows::best().for_type(type)(w.data(),stride,K,xp,n,1,R,op);
        for (int t=0; t<n; ++t)
            require(std::memcmp(gold[t],got[t],sizeof(gold[t]))==0,"SIMD or window row drift");
    }
    for (int r=1; r<R; ++r) {
        float v[K];
        require(quant::dequant_row(quant::Type(type),w.data()+r*stride,v,K),"dequant failed");
        for (int t=0; t<N; ++t) {
            double exact=0, norm=0;
            for (int i=0; i<K; ++i) {
                const auto& a=x[t][i/32];
                const double p=double(v[i])*double(a.q[i%32])*double(a.d);
                exact+=p; norm+=std::abs(p);
            }
            require(std::abs(exact-got[t][r]) <= 1e-6*norm+1e-9,"FP64 row mismatch");
        }
    }
}

static void activation_test() {
    constexpr int K=1536;
    cpu::NativeFmt f;
    std::string why;
    require(CpuExperts::make_format(16,18,K,K,10.f,f,why),"Q8_1 format");
    float v[K]={};
    // A zero block, positive and negative half ties, then nontrivial scales.
    v[32]=127.f; v[33]=.5f; v[34]=1.5f; v[35]=-2.5f; v[36]=-3.5f;
    for (int i=64;i<K;++i) v[i]=std::sin(.032f*i)*(1+i%19);
    own::ActBlock x[K/32], h[K/32];
    cpu::native_quant_act(f,v,x);
    require(x[1].q[1]==1 && x[1].q[3]==-3,"legacy rule E changed");
    f.q8_1=true;
    cpu::native_quant_act(f,v,x);
    cpu::native_quant_h(f,v,h);
    require(!std::memcmp(x,h,sizeof(x)),"input and intermediate Q8_1 differ");
    auto half=[](float a) { return quant::fp16_to_fp32(quant::fp32_to_fp16(a)); };
    for (int b=0;b<K/32;++b) {
        const float* a=v+b*32;
        float peak=0;
        for (int i=0;i<32;++i) peak=std::fmax(peak,std::fabs(a[i]));
        int sum=0;
        for (int i=0;i<32;++i) {
            const int q=peak ? int(std::nearbyint(a[i]*(127.f/peak))) : 0;
            require(x[b].q[i]==q,"Q8_1 integer rounding");
            sum+=q;
        }
        const float d=peak/127.f;
        require(x[b].d==half(d) && x[b].s==half(d*sum),"Q8_1 half scale/sum");
    }
    require(x[1].q[1]==0 && x[1].q[2]==2 && x[1].q[3]==-2 && x[1].q[4]==-4,"Q8_1 tie");
}

static void split_test(bool q8_1) {
    constexpr int K=256, N=8, E=16;
    CpuExperts pool(2, true);
    cpu::NativeFmt fmt;
    std::string error;
    require(pool.make_format(16,18,K,K,10.f,fmt,error),"mixed format");
    fmt.q8_1=q8_1;
    std::vector<uint8_t> w(2*fmt.bytes);
    fill(w.data(),2*fmt.down_off,16);
    fill(w.data()+2*fmt.down_off,2*(fmt.bytes-fmt.down_off),18);
    const uint8_t* planes[3] = {w.data(),w.data()+2*fmt.up_off,w.data()+2*fmt.down_off};
    int32_t ids[N*E]={}; float weights[N*E]={}, x[N*K];
    uint32_t masks[N] = {0,1,2,3,2,1,1,3};
    uint16_t sums[N*K];
    for (int i=0; i<N*K; ++i) x[i]=std::cos(i*.23f);
    for (int t=0; t<N; ++t) {
        ids[t*E]=t&1; ids[t*E+1]=1-(t&1);
        weights[t*E]=.25f; weights[t*E+1]=.75f;
    }
    int unique=0;
    require(pool.compute_masked(fmt,planes,ids,weights,masks,N,x,sums,error,&unique),"window failed");
    require(unique==2,"duplicate weight pass");
    own::ActBlock packed[N*K/32];
    for (int t=0;t<N;++t) cpu::native_quant_act(fmt,x+t*K,packed+t*K/32);
    std::vector<float> ranks_out(N*E*K,-123.f);
    require(pool.compute_masked(fmt,planes,ids,weights,masks,N,q8_1?nullptr:x,nullptr,error,
                                &unique,ranks_out.data(),q8_1?packed:nullptr),"rank output failed");
    require(unique==2,"rank output lost reuse");
    for (int t=0; t<N; ++t) {
        float parts[E*K]={}; int ranks[2]={0,1};
        const uint8_t* job[3][16]={};
        for (int j=0; j<2; ++j) for (int r=0; r<3; ++r)
            job[r][j]=planes[r]+ids[t*E+j]*(r==2 ? fmt.bytes-fmt.down_off : fmt.up_off);
        require(pool.compute(fmt,job[0],job[1],job[2],ranks,2,x+t*K,parts,error),"singleton failed");
        for (int r=0;r<E;++r) for (int i=0;i<K;++i)
            require(ranks_out[(t*E+r)*K+i]==((masks[t]>>r)&1 ? parts[r*K+i] : -123.f),"packed rank drift");
        for (int i=0; i<K; ++i) {
            float expected=0;
            for (int j=0; j<2; ++j) if (masks[t]&(1u<<j))
                expected=std::fmaf(parts[j*K+i],weights[t*E+j],expected);
            require(sums[t*K+i]==quant::fp32_to_fp16(expected),"FP16 weighted sum");
        }
    }
    ids[3*E+1]=ids[3*E];
    require(!pool.compute_masked(fmt,planes,ids,weights,masks,N,x,sums,error),"duplicate id");
    ids[3*E]=512;
    require(!pool.compute_masked(fmt,planes,ids,weights,masks,N,x,sums,error),"invalid id");
    float v[16]={}; v[0]=1e8f;
    uint32_t one=1;
    require(!pool.weighted_half(v,weights,&one,1,8,sums),"half overflow");
}

int main() try {
    for (int type : {11,16,17,18,21,22}) rows_test(type);
    activation_test();
#if defined(STRATA_OWN_ROWS_X86)
    if (rows::best().tier!=rows::Tier::Scalar) {
        float g[8192],u[8192],y[8192];
        for (int j=0;j<8192;++j) { g[j]=(j-7000)*.0137f; u[j]=13.f*std::sin(j*.021f); }
        rows::swiglu_avx2(g,u,y,8192,10.f);
        for (int j=0;j<8192;++j) {
            float gold=own::own_silu(std::fmin(10.f,g[j]))*std::fmin(10.f,std::fmax(-10.f,u[j]));
            require(!std::memcmp(&gold,y+j,sizeof(float)),"vector SwiGLU drift");
        }
    }
#endif
    split_test(false);
    split_test(true);
    std::printf("smart rows: %s, 6 formats x 8 widths, rule E and Q8_1 masked sums OK\n",rows::best().name);
    return 0;
} catch (const std::exception& e) { std::fprintf(stderr,"%s\n",e.what()); return 1; }
