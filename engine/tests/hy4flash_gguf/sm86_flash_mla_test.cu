// SPDX-License-Identifier: MIT
// Standalone: compare raw partials, then check the host merge against FP64.
#include "sm86_flash_mla.cuh"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>
#include <random>
#include <cstring>

using namespace strata::hy4_flash::flash86;
namespace sk = strata::kernels;
static void ck(cudaError_t e) { if(e!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(e)); }
template<class T> struct Buffer {
    T* p;
    std::vector<T> h;
    explicit Buffer(size_t n):h(n) { ck(cudaMalloc(&p,n*sizeof(T))); }
    ~Buffer() { cudaFree(p); }
    Buffer(const Buffer&) = delete;
    T& operator[](size_t i) { return h[i]; }
    void put() { ck(cudaMemcpy(p,h.data(),h.size()*sizeof(T),cudaMemcpyHostToDevice)); }
    void get() { ck(cudaMemcpy(h.data(),p,h.size()*sizeof(T),cudaMemcpyDeviceToHost)); }
};
template<class F> float us(F fn) {
    cudaEvent_t a,b;
    ck(cudaEventCreate(&a)); ck(cudaEventCreate(&b));
    fn(); ck(cudaEventRecord(a));
    for(int i=0;i<20;++i) fn();
    ck(cudaEventRecord(b)); ck(cudaEventSynchronize(b));
    float ms; ck(cudaEventElapsedTime(&ms,a,b));
    ck(cudaEventDestroy(a)); ck(cudaEventDestroy(b));
    return ms*50;
}
static std::mt19937 gen(91);
static float rnd() { return (int(gen()%255)-127)/128.f; }

static void run(int n,int T,bool sparse,bool q8,bool bench,bool tree=false,bool paged=false,
                int window=512,bool gathered=false) {
    int H=sparse?32:64, S=T>32?1:4, L=sparse?n:4096, B=q8?544:1024;
    const int K=std::min(n,2048);
    Buffer<float> qa(H*T*512),qr(H*T*64),part(H*T*S*512),md(H*T*S*2);
    Buffer<int> qp(T),sel(K*T),lens(T);
    Buffer<unsigned char> lat(size_t(L)*B);
    Buffer<half> pe(L*64);
    for(auto& x:qa.h)x=rnd(); for(auto& x:qr.h)x=rnd();
    for(auto& x:pe.h)x=__float2half(rnd());
    for(int i=0;i<L;++i) {
        auto p=&lat[size_t(i)*B];
        if(q8) {
            for(int k=0;k<512;++k)p[k]=gen();
            for(int k=0;k<16;++k) {
                half d=__float2half((1+gen()%8)/1024.f);
                memcpy(p+512+2*k,&d,2);
            }
        } else {
            for(int k=0;k<512;++k) {
                half d=__float2half(rnd());
                memcpy(p+2*k,&d,2);
            }
        }
    }
    for(int t=0;t<T;++t) {
        qp[t]=(gathered ? 0 : n-T)+t; lens[t]=gathered ? n : qp[t]+1;
        for(int k=0;k<K;++k)sel[t*K+k]=k%29==2?-1:int((long long)k*n/K);
    }
    qa.put(); qr.put(); pe.put(); lat.put(); qp.put(); lens.put(); sel.put();
    Buffer<unsigned char> masks(8);
    Buffer<int> pages(4096/16);
    if(tree) {
        for(int t=0;t<T;++t) {
            int i=t;
            masks[t]=0;
            qp[t]=n-T;
            while(i) {
                masks[t]|=1<<i;
                i=(i-1)/2;
                ++qp[t];
            }
            masks[t]|=1;
        }
        qp.put(); masks.put();
    }
    for(int i=0;i<256;++i)pages[i]=255-i;
    pages.put();
    Args a;
    a.n_head=H; a.n_tok=T; a.scale=0.0625f;
    a.q_abs=qa.p; a.qa_head=T*512; a.qa_tok=512;
    a.q_rope=qr.p; a.qr_head=64; a.qr_tok=H*64;
    a.q_pos=qp.p; a.n_kv=n; a.max_kv=L; a.n_kv_dev=lens.p;
    a.lat=lat.p; a.type=q8?Cache::kQ8_0:Cache::kF16; a.lat_stride=q8?544:512;
    if(q8){a.lat_scales=lat.p+512;a.scale_stride=272;}
    a.pe=pe.p; a.pe_stride=64;
    if(sparse){a.sel=sel.p;a.sel_tok=a.n_sel=K;}
    else {a.kv_pos_linear=true;a.window=window;a.ring_mask=4095;}
    if(paged) {a.page_table=pages.p;a.page_size=16;a.pt_tok=0;}
    a.part=part.p; a.pmd=md.p; a.n_split=S; a.precision=sk::MlaPrecision::kTcFast;
    auto f=[&](){if(!launch(a,nullptr,tree?masks.p:nullptr))throw std::runtime_error("unexpected fallback");};
    a.tree_mask=tree ? masks.p : nullptr;
    auto base=[&](){ck(sk::mla_latent_attn_partials(a,nullptr));};
    base(); part.get(); md.get();
    auto ref_part=part.h, ref_md=md.h;
    ck(cudaMemset(part.p,0xff,part.h.size()*sizeof(float)));
    ck(cudaMemset(md.p,0xff,md.h.size()*sizeof(float)));
    f(); part.get(); md.get();
    if (std::memcmp(ref_part.data(),part.h.data(),part.h.size()*sizeof(float)) ||
        std::memcmp(ref_md.data(),md.h.data(),md.h.size()*sizeof(float)))
        throw std::runtime_error("non-identical partials or softmax state");
    if(bench) {
        float b=us(base), c=us(f);
        printf("event n=%d T=%d sparse=%d q8=%d S=%d base_us=%.2f new_us=%.2f\n",n,T,sparse,q8,S,b,c);
        return;
    }
    double worst=0, kl=0;
    for(int t=0;t<T;t+=tree||T==1?1:T-1)for(int h=0;h<H;h+=7) {
        int id=(h*T+t)*S;
        double m=0, den=0, ref[512]={}, got[512]={};
        for(int s=0;s<S;++s)m=std::max(m,double(md[2*(id+s)]));
        for(int s=0;s<S;++s) {
            double w=exp(md[2*(id+s)]-m);
            den+=w*md[2*(id+s)+1];
            for(int i=0;i<512;++i)got[i]+=w*part[(id+s)*512+i];
        }
        double sum=0;
        for(int j=sparse?0:std::max(0,qp[t]+1-window);j<(sparse?K:qp[t]+1);++j) {
            int r=sparse?sel[t*K+j]:j&4095;
            if(tree && j>=qp[0]) {
                int i=t;
                while(qp[i]>j)i=(i-1)/2;
                r=(qp[0]+i)&4095;
            }
            if(paged) r=(255-r/16)*16+r%16;
            if(r<0||(sparse&&r>=lens[t]))continue;
            double x=0;
            auto p=&lat[size_t(r)*B];
            float v[512];
            for(int k=0;k<512;++k) {
                half d; memcpy(&d,p+(q8?512+2*(k/32):2*k),2);
                v[k]=__half2float(d)*(q8?(signed char)p[k]:1);
                x+=double(v[k])*qa[(h*T+t)*512+k];
            }
            for(int k=0;k<64;++k)x+=double(__half2float(pe[r*64+k]))*qr[(t*H+h)*64+k];
            double w=exp(a.scale*x); sum+=w;
            for(int k=0;k<512;++k)ref[k]+=w*v[k];
        }
        double a0=0,b0=0,d0=0;
        for(int i=0;i<512;++i) {
            ref[i]/=sum; got[i]/=den;
            if(!std::isfinite(got[i]))throw std::runtime_error("nonfinite");
            worst=std::max(worst,fabs(ref[i]-got[i]));
            a0+=exp(ref[i]); b0+=exp(got[i]); d0+=exp(ref[i])*(ref[i]-got[i]);
        }
        kl=std::max(kl,d0/a0+log(b0/a0));
    }
    printf("n=%d T=%d sparse=%d q8=%d window=%d gathered=%d tree=%d max_abs=%.7g latent_softmax_KL=%.7g\n",
           n,T,sparse,q8,sparse ? 0 : window,gathered,tree,worst,kl);
    if(worst>0.001)throw std::runtime_error("partial mismatch");
}

static void projection(int K,int type,int T) {
    int N=K==192?512:256,H=2;
    Buffer<unsigned char> w(H*N*(K/32)*(type==14?210:type==12?144:272)/8);
    Buffer<float> x(H*T*K),y(H*T*N);
    for(auto& z:x.h)z=rnd();
    for(auto& z:w.h)z=gen();
    for(size_t i=0;i<w.h.size();i+=type==14?210:type==12?144:34) {
        half scale=__float2half(type==14?0.000007f:type==12?0.00003f:0.0003f);
        memcpy(&w[i+(type==14?208:0)],&scale,2);
        if(type==12) {
            half dmin=__float2half(0.0002f);
            memcpy(&w[i+2],&dmin,2);
        }
    }
    w.put();x.put();
    if(!product(w.p,type,x.p,y.p,K,N,H,T,nullptr))throw std::runtime_error("BMM fallback");
    y.get();
    double worst=0;
    for(int h=0;h<H;++h)for(int t:{0,T/2,T-1})for(int r=0;r<N;++r) {
        double ref=0;
        for(int k=0;k<K;++k) {
            int i=(h*N+r)*K+k;
            half d;
            int v;
            if(type==14) {
                auto b=&w[(i/256)*210];
                int j=i%128,u=i%256/128;
                int low=(b[u*64+j%64]>>(4*(j/64)))&15;
                int hi=(b[128+u*32+j%32]>>(2*(j/32)))&3;
                v=(low+16*hi-32)*(signed char)b[192+i%256/16];memcpy(&d,b+208,2);
            } else if(type==12) {
                auto b=&w[(i/256)*144];
                half dm;memcpy(&d,b,2);memcpy(&dm,b+2,2);
                int group=i%256/32;
                int sc=group<4?b[4+group]%64:b[8+group]%16+16*(b[group]/64);
                int mn=group<4?b[8+group]%64:b[8+group]/16+16*(b[4+group]/64);
                int packed=b[16+(i%256/64)*32+i%32];
                v=sc*(group%2?packed/16:packed%16);
                ref-=mn*double(__half2float(dm))*x[(h*T+t)*K+k];
            } else {
                auto b=&w[(i/32)*34];v=(signed char)b[2+i%32];memcpy(&d,b,2);
            }
            ref+=v*double(__half2float(d))*x[(h*T+t)*K+k];
        }
        float o=y[(h*T+t)*N+r];
        if(!std::isfinite(o))throw std::runtime_error("BMM nonfinite");
        worst=std::max(worst,fabs(ref-o));
    }
    printf("BMM K=%d type=%d T=%d max_abs=%.7g\n",K,type,T,worst);
    if(worst>0.002)throw std::runtime_error("BMM mismatch");
}
int main(int argc,char**) {
    setenv("STRATA_HY41_FLASH_MLA","1",1);
    setenv("STRATA_HY41_FLASH_VERIFY","1",1);
    setenv("STRATA_HY41_FLASH_BMM","3",1);
    if(argc>1) {
        for(int n:{65536,262144})for(int T:{8,512,1024,2048})
            for(bool sparse:{false,true})run(n,T,sparse,true,true);
        return 0;
    }
    for(int n:{16,129,4096,4136,32768,65536,262144})
        for(bool sparse:{false,true})run(n,16,sparse,true,false);
    for(bool sparse:{false,true})run(4136,16,sparse,false,false);
    for(int t=1;t<=8;++t) {
        run(4136,t,false,true,false);
        run(32768,t,true,true,false);
    }
    run(4102,8,false,true,false,true,true);
    run(4136,8,false,true,false,false,false,4096);
    // Pre-filtered physical slots can exceed q_pos, including after a branch.
    run(4096,8,true,true,false,false,false,0,true);
    for(int T:{2,8,16,129,512,4096}) {
        projection(192,8,T); projection(512,14,T); projection(512,12,T); projection(512,8,T);
    }
}
