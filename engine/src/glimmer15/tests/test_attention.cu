// Compare 8-bit attention with a double-precision reference, and check that
// every batch size returns the same bits.
#include "glimmer/kernels/attn_int8.cuh"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>
using namespace glimmer::target;
static void check(cudaError_t e){if(e)throw std::runtime_error(cudaGetErrorString(e));}
template<class T> T* device(size_t n){T* p;check(cudaMalloc(&p,n*sizeof(T)));check(cudaMemset(p,0,n*sizeof(T)));return p;}
struct Rig {
    int heads,capacity,total,groups;
    bool global,packed;
    std::vector<B> q,k,v,gate;
    B *dq,*dk,*dv,*dg,*out;
    int *pos,*error;
    char* kv;
    char *host=nullptr,*mapped=nullptr,*staging=nullptr;
    int gpu_positions=0;
    Mean* sums;
    static constexpr int cells=(48<<20)/sizeof(Mean);
    size_t block()const{return packed?sizeof(KVPacked):sizeof(KVBlock);}
    Rig(int h,bool g,int n,bool p=false,int keep=0):heads(h),capacity(n),total(n),groups(h==32?2:1),global(g),packed(p){
        std::mt19937 rng(5);std::normal_distribution<float> nd;
        auto fill=[&](std::vector<B>& x,size_t n,float s){x.resize(n);for(auto& a:x)a=B(nd(rng)*s);};
        fill(q,size_t(n)*heads*128,1.f);fill(k,size_t(n)*groups*128,2.f);
        fill(v,size_t(n)*groups*128,.3f);fill(gate,size_t(n)*heads*128,1.f);
        // Correlated keys give peaked distributions, as in the model.
        for(int t=0;t<n;t++)for(int i=0;i<groups*128;i++){
            size_t at=size_t(t)*groups*128+i;
            k[at]=B(float(k[at])*.8f+2.f*float(q[size_t(t/7*5)*heads*128+i%128]));
        }
        dq=device<B>(512*heads*128);dk=device<B>(512*groups*128);dv=device<B>(512*groups*128);
        dg=device<B>(512*heads*128);out=device<B>(512*heads*128);
        pos=device<int>(1);error=device<int>(1);sums=device<Mean>(cells);
        int positions=global?(n+63)/64*64:ring8;
        gpu_positions=keep;
        kv=device<char>(size_t((keep?keep:positions)/32)*groups*block());
        if(keep){
            check(cudaHostAlloc(&host,size_t((positions-keep)/32)*groups*block(),cudaHostAllocMapped));
            std::memset(host,0,size_t((positions-keep)/32)*groups*block());
            check(cudaHostGetDevicePointer(&mapped,host,0));
        }
    }
    ~Rig(){for(void* p:{(void*)dq,(void*)dk,(void*)dv,(void*)dg,(void*)out,(void*)pos,(void*)error,(void*)sums,(void*)kv})cudaFree(p);if(staging)cudaFree(staging);if(host)cudaFreeHost(host);}
    Attention view(){
        int unit=256;
        if(global)while(unit*128<capacity)unit*=2;
        Attention a{kv,pos,error,heads,capacity,unit,global,packed};
        a.host_kv=mapped;a.gpu_positions=gpu_positions;a.staging=staging;return a;
    }
    // Queries may come from other rows than the keys.
    void step(int at,int m,int query=-1){
        if(query<0)query=at;
        size_t w=size_t(heads)*128,u=size_t(groups)*128;
        check(cudaMemcpy(dq,&q[query*w],m*w*2,cudaMemcpyHostToDevice));
        check(cudaMemcpy(dg,&gate[at*w],m*w*2,cudaMemcpyHostToDevice));
        check(cudaMemcpy(dk,&k[at*u],m*u*2,cudaMemcpyHostToDevice));
        check(cudaMemcpy(dv,&v[at*u],m*u*2,cudaMemcpyHostToDevice));
        check(cudaMemcpy(pos,&at,4,cudaMemcpyHostToDevice));
        attention8(view(),m,dq,dk,dv,dg,out,sums,cells,nullptr);
    }
    std::vector<B> run(const std::vector<int>& widths){
        std::vector<B> all(size_t(total)*heads*128);
        for(int at=0,i=0;at<total;i++){
            int m=std::min(widths[i%widths.size()],total-at);
            step(at,m);
            check(cudaMemcpy(&all[size_t(at)*heads*128],out,size_t(m)*heads*256,cudaMemcpyDeviceToHost));
            at+=m;
        }
        return all;
    }
    // Only the first of sixteen rows still sees the oldest tile of its window.
    // The others must not notice it, however rarely that would change a bit.
    void window_edge(int tries){
        // That tile must not be the last of its split.
        const int at=window+9*64-2,m=16;
        size_t w=size_t(heads)*128;
        std::vector<B> x(m*w),y(m*w);
        for(int i=0;i<tries;i++){
            int query=i*37%(total-m);
            step(at,m,query);
            check(cudaMemcpy(x.data(),out,m*w*2,cudaMemcpyDeviceToHost));
            for(int r=0;r<m;r++){
                step(at+r,1,query+r);
                check(cudaMemcpy(&y[r*w],out,w*2,cudaMemcpyDeviceToHost));
            }
            if(memcmp(x.data(),y.data(),m*w*2))throw std::runtime_error("attention depends on the batch at the window edge");
        }
    }
    // Largest relative error of some rows. With codes the reference rounds
    // like the cache, which leaves the error of the kernel and of ties: BF16
    // inputs often lie halfway between two codes.
    double error_of(const std::vector<B>& got,bool codes){
        auto code=[&](std::vector<double>& y,bool four){
            double m=0;for(double a:y)m=std::max(m,std::abs(a)/(four?112:127));
            for(int i=0;i<128;i+=8){
                double p=0;for(int j=0;j<8;j++)p=std::max(p,std::abs(y[i+j])/m);
                double s=four?m*std::clamp(std::ceil(p/7-1e-4),1.,16.):m;
                for(int j=0;j<8;j++)y[i+j]=std::nearbyint(y[i+j]/s)*s;
            }
        };
        double worst=0;
        #pragma omp parallel for reduction(max:worst) schedule(dynamic)
        for(int row=0;row<total;row+=std::max(1,total/61))for(int h=0;h<heads;h+=5){
            int g=h/(heads/groups);
            auto unit=[&](const B* x,int t,bool query,std::vector<double>& y){
                double s=0;for(int i=0;i<128;i++)s+=double(float(x[i]))*float(x[i]);
                s=(query?3.87:1)/std::sqrt(s/128+1e-5);
                for(int i=0;i<128;i++)y[i]=float(x[i])*s;
                if(!global)for(int i=0;i<64;i++){
                    double a=t/std::pow(500000.,i/64.),c=std::cos(a),n=std::sin(a),u=y[i],w=y[i+64];
                    y[i]=u*c-w*n;y[i+64]=w*c+u*n;
                }
                if(codes)code(y,false);
            };
            std::vector<double> x(128),z(128),y(128),p;
            unit(&q[(size_t(row)*heads+h)*128],row,true,x);
            double peak=-1e9,mass=0;
            int from=global?0:std::max(0,row-2047);
            for(int t=from;t<=row;t++){
                unit(&k[(size_t(t)*groups+g)*128],t,false,z);
                double d=0;for(int i=0;i<128;i++)d+=x[i]*z[i];
                p.push_back(d/std::sqrt(128.));peak=std::max(peak,p.back());
            }
            for(auto& a:p){a=std::exp(a-peak);mass+=a;}
            for(int t=from;t<=row;t++){
                for(int i=0;i<128;i++)z[i]=float(v[(size_t(t)*groups+g)*128+i]);
                if(codes)code(z,packed);
                for(int i=0;i<128;i++)y[i]+=p[t-from]/mass*z[i];
            }
            double e=0,n=0;
            for(int i=0;i<128;i++){
                size_t at=(size_t(row)*heads+h)*128+i;
                double r=y[i]/(1+std::exp(-double(float(gate[at]))));
                e+=std::pow(float(got[at])-r,2);n+=r*r;
            }
            worst=std::max(worst,std::sqrt(e/n));
        }
        return worst;
    }
};
int main(int c,char** v)try{
    if(c>1 && !std::strcmp(v[1],"offload")){
        for(bool packed:{false,true}){
            Rig gpu(32,true,192,packed),host(32,true,192,packed,64),staged(32,true,192,packed,64);
            staged.staging=device<char>(size_t((192-64)/32)*staged.groups*staged.block());
            size_t row=32*128;
            auto compare=[&](int at,int width){
                gpu.step(at,width);host.step(at,width);staged.step(at,width);
                std::vector<B> a(width*row),b(width*row),c(width*row);
                check(cudaMemcpy(a.data(),gpu.out,a.size()*sizeof(B),cudaMemcpyDeviceToHost));
                check(cudaMemcpy(b.data(),host.out,b.size()*sizeof(B),cudaMemcpyDeviceToHost));
                check(cudaMemcpy(c.data(),staged.out,c.size()*sizeof(B),cudaMemcpyDeviceToHost));
                if(std::memcmp(a.data(),b.data(),a.size()*sizeof(B)))throw std::runtime_error("offloaded attention differs");
                if(std::memcmp(a.data(),c.data(),a.size()*sizeof(B)))throw std::runtime_error("staged attention differs");
            };
            compare(0,64);compare(64,64);compare(128,16);
            // Rejected rows are overwritten after a partial speculative commit.
            compare(133,16);compare(149,16);
            // Replay the same attention graph with a dynamically updated position.
            for(Rig* target:{&host,&staged}){
                cudaGraph_t graph;cudaGraphExec_t exec;cudaStream_t st;
                check(cudaStreamCreate(&st));
                check(cudaStreamBeginCapture(st,cudaStreamCaptureModeGlobal));
                attention8(target->view(),1,target->dq,target->dk,target->dv,target->dg,target->out,target->sums,Rig::cells,st);
                check(cudaStreamEndCapture(st,&graph));check(cudaGraphInstantiate(&exec,graph,nullptr,nullptr,0));
                for(int at:{63,64,65,159}){
                    gpu.step(at,1);target->step(at,1);
                    // step quantizes q in place; reload input before replay.
                    check(cudaMemcpy(target->dq,&target->q[size_t(at)*row],row*sizeof(B),cudaMemcpyHostToDevice));
                    check(cudaGraphLaunch(exec,st));check(cudaStreamSynchronize(st));
                    std::vector<B> a(row),b(row);
                    check(cudaMemcpy(a.data(),gpu.out,row*sizeof(B),cudaMemcpyDeviceToHost));
                    check(cudaMemcpy(b.data(),target->out,row*sizeof(B),cudaMemcpyDeviceToHost));
                    if(std::memcmp(a.data(),b.data(),row*sizeof(B)))throw std::runtime_error("offloaded graph differs");
                }
                cudaGraphExecDestroy(exec);cudaGraphDestroy(graph);cudaStreamDestroy(st);
            }
            std::printf("offload parity %s passed\n",packed?"q4":"int8");
        }
        return 0;
    }
    if(c>1 && !std::strcmp(v[1],"offload-bench")){
        const int n=131072,keep=32768,at=100000;
        for(int rows:{16,256}){
            Rig a(32,true,4096,true);cudaFree(a.kv);
            a.capacity=n;a.gpu_positions=keep;
            a.kv=device<char>(size_t(keep/32)*a.groups*a.block());
            size_t bytes=size_t((n-keep)/32)*a.groups*a.block();
            check(cudaHostAlloc(&a.host,bytes,cudaHostAllocMapped));std::memset(a.host,0,bytes);
            check(cudaHostGetDevicePointer(&a.mapped,a.host,0));
            char* stage=device<char>(bytes);
            a.step(0,rows);check(cudaMemcpy(a.pos,&at,4,cudaMemcpyHostToDevice));
            cudaStream_t st;check(cudaStreamCreate(&st));
            cudaEvent_t x,y;check(cudaEventCreate(&x));check(cudaEventCreate(&y));
            for(bool staging:{false,true}){
                a.staging=staging?stage:nullptr;
                for(int i=0;i<5;i++)attention8(a.view(),rows,a.dq,a.dk,a.dv,a.dg,a.out,a.sums,Rig::cells,st);
                check(cudaStreamSynchronize(st));
                check(cudaEventRecord(x,st));
                for(int i=0;i<10;i++)attention8(a.view(),rows,a.dq,a.dk,a.dv,a.dg,a.out,a.sums,Rig::cells,st);
                check(cudaEventRecord(y,st));check(cudaEventSynchronize(y));float ms;
                check(cudaEventElapsedTime(&ms,x,y));
                std::printf("offload-bench rows=%d position=%d staged=%d ms=%.3f\n",rows,at,int(staging),ms/10);
            }
            a.staging=nullptr;cudaFree(stage);cudaEventDestroy(x);cudaEventDestroy(y);cudaStreamDestroy(st);
        }
        return 0;
    }
    if(c>1){
        // timing: heads global capacity rows position [packed]
        int h=atoi(v[1]),g=atoi(v[2]),n=atoi(v[3]),m=atoi(v[4]),at=atoi(v[5]);
        Rig a(h,g,std::min(n,4096),c>6);a.capacity=n;
        if(g){cudaFree(a.kv);a.kv=device<char>(size_t(n/32)*a.groups*a.block());}
        a.step(0,std::min(m,512));
        check(cudaMemcpy(a.pos,&at,4,cudaMemcpyHostToDevice));
        cudaStream_t st;check(cudaStreamCreate(&st));
        cudaEvent_t x,y;check(cudaEventCreate(&x));check(cudaEventCreate(&y));float ms;
        int reps=g&&n>65536?20:200;
        // Reach the working clock first.
        for(auto from=std::chrono::steady_clock::now();std::chrono::steady_clock::now()-from<std::chrono::milliseconds(700);){
            for(int i=0;i<20;i++)attention8(a.view(),m,a.dq,a.dk,a.dv,a.dg,a.out,a.sums,a.cells,st);
            check(cudaStreamSynchronize(st));
        }
        for(int k=0;k<2;k++){
            check(cudaEventRecord(x,st));
            for(int i=0;i<reps;i++)attention8(a.view(),m,a.dq,a.dk,a.dv,a.dg,a.out,a.sums,a.cells,st);
            check(cudaEventRecord(y,st));check(cudaEventSynchronize(y));check(cudaEventElapsedTime(&ms,x,y));
        }
        double pairs=double(m)*h*(g?at:2048);
        std::printf("heads %d %s capacity %d rows %d at %d: %.1f us, %.1f TMAC/s, %.0f GB/s of KV\n",h,g?"global":"local",n,m,at,
                    ms*1e3/reps,pairs*256*reps/ms*1e-9,double(g?at:2048)*a.groups*(a.block()/32.)*reps/ms*1e-6);
        return 0;
    }
    for(int heads:{32,16,8})for(int kind:{0,1,2}){
        bool global=kind<2,packed=kind==1;
        Rig a(heads,global,3000,packed);
        auto wide=a.run({512,512,64,16});
        double e=a.error_of(wide,true),all=a.error_of(wide,false);
        std::printf("heads %d %s error %.4f, with that of the codes %.4f\n",heads,packed?"4-bit":global?"global":"local",e,all);
        if(!(e<(packed?.2:.02)&&all<(packed?1.:.15)))throw std::runtime_error("attention error");
        for(auto widths:{std::vector<int>{1,16,3,7},std::vector<int>{64,128,5,256,9}}){
            auto other=a.run(widths);
            if(memcmp(other.data(),wide.data(),wide.size()*2))throw std::runtime_error("attention depends on the batch");
        }
        if(!global)a.window_edge(2000);
    }
    return 0;
}catch(const std::exception& e){std::fprintf(stderr,"FAIL %s\n",e.what());return 1;}
