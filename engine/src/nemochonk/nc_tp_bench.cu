#include "nc_tp_transport.cuh"
#include <cstdio>
#include <algorithm>
using namespace strata::nemochonk::tp;
#define C(x) do{cudaError_t e=x;if(e){fprintf(stderr,"%d: %s\n",__LINE__,cudaGetErrorString(e));exit(2);}}while(0)
constexpr int max_n=60*1024/2;
template<class W> __global__ void convert(const float* in,W* out,int n){
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)out[i]=W(in[i]);
}
template<class W> __global__ void add(const W* in,const W* recv,float* out,int n,bool rev){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n)out[i]=rev?float(recv[i])+float(in[i]):float(in[i])+float(recv[i]);
}
struct Bench{
    cudaStream_t s[4];cudaEvent_t ev[4];
    float *a[4],*b[4],*tmp[4],*wire[4],*other[4];
    Fabric f;
    void init(bool peer){
        if(!f.init({0,1,2,3},max_n,peer))exit(7);
        for(int r=0;r<4;r++){
            C(cudaSetDevice(r));C(cudaStreamCreateWithFlags(&s[r],cudaStreamNonBlocking));
            C(cudaEventCreateWithFlags(&ev[r],cudaEventDisableTiming));
            for(auto p:{a,b,tmp,wire,other}){C(cudaMalloc(p+r,4*max_n));}
            float x[max_n];
            for(int i=0;i<max_n;i++)x[i]=(i%32)+r;
            C(cudaMemcpy(a[r],x,sizeof(x),cudaMemcpyHostToDevice));
        }
    }
    void sync(){
        for(int r=0;r<4;r++){C(cudaSetDevice(r));C(cudaStreamSynchronize(s[r]));}
    }
    void barrier(int mask){
        for(int r=0;r<4;r++){C(cudaSetDevice(r));C(cudaEventRecord(ev[r],s[r]));}
        for(int r=0;r<4;r++){C(cudaSetDevice(r));C(cudaStreamWaitEvent(s[r],ev[r^mask]));}
    }
    template<class W> void copy(int n){
        for(int h=0;h<2;h++){
            for(int r=0;r<4;r++){
                C(cudaSetDevice(r));
                convert<<<(n+255)/256,256,0,s[r]>>>(h?tmp[r]:a[r],(W*)wire[r],n);
            }
            barrier(1<<h);
            for(int r=0;r<4;r++){
                C(cudaSetDevice(r));int j=r^(1<<h);
                C(cudaMemcpyPeerAsync(other[r],r,wire[j],j,n*sizeof(W),s[r]));
            }
            barrier(1<<h);
            for(int r=0;r<4;r++){
                C(cudaSetDevice(r));
                add<<<(n+255)/256,256,0,s[r]>>>((W*)wire[r],(W*)other[r],h?b[r]:tmp[r],n,r&(1<<h));
            }
        }
    }
    template<class W> void run(int bytes,int threads,int blocks,int batch){
        using Clock=std::chrono::steady_clock;
        int n=bytes/sizeof(W);
        cudaGraphExec_t g[4];
        if(threads)for(int r=0;r<4;r++){
            C(cudaSetDevice(r));cudaGraph_t graph;
            C(cudaStreamBeginCapture(s[r],cudaStreamCaptureModeThreadLocal));
            for(int k=0;k<batch;k++)butterfly<W><<<blocks,threads,0,s[r]>>>(f.link[r],a[r],b[r],n,{});
            C(cudaStreamEndCapture(s[r],&graph));C(cudaGraphInstantiate(g+r,graph,nullptr,nullptr,0));C(cudaGraphDestroy(graph));
        }
        double d[51];
        for(int rep=-5;rep<51;rep++){
            auto t=Clock::now();
            if(!threads)copy<W>(n);
            else for(int r=0;r<4;r++){C(cudaSetDevice(r));C(cudaGraphLaunch(g[r],s[r]));}
            sync();
            if(rep>=0)d[rep]=std::chrono::duration<double,std::micro>(Clock::now()-t).count()/batch;
        }
        for(int r=0;r<4;r++){
            C(cudaSetDevice(r));float y[max_n];Local status;
            C(cudaMemcpy(&status,f.state[r],sizeof(Local),cudaMemcpyDeviceToHost));
            if(status.fault)exit(8);
            C(cudaMemcpy(y,b[r],n*4,cudaMemcpyDeviceToHost));
            for(int i=0;i<n;i++)if(y[i]!=4*(i%32)+6){fprintf(stderr,"incorrect %d %d %f\n",r,i,y[i]);exit(5);}
            if(threads)C(cudaGraphExecDestroy(g[r]));
        }
        std::sort(d,d+51);
        printf("%s,%d,%d,%s,%d,%d,%.3f,%.3f\n",!threads?"copy":f.direct?"post":"host",blocks,threads,sizeof(W)==2?"bf16":"fp32",bytes,batch,d[25],d[48]);
        fflush(stdout);
    }
};
int main(int argc,char**){
    Bench b;
    bool ok=probe({0,1,2,3},argc>1?0:15000);
    b.init(ok);
    puts("backend,blocks,threads,wire,bytes,batch,p50_us,p95_us");
    for(int bytes:{6144,7680,12288,15360,24576,30720,61440})
        for(int t:{32,256,0}){
            if(!ok&&t!=256)continue;
            for(int blocks:{1,2,4,8})for(int batch:{1,32}){
                if((t!=256 && blocks!=1) || (!t && batch!=1))continue;
                b.run<__nv_bfloat16>(bytes,t,blocks,batch);b.run<float>(bytes,t,blocks,batch);
            }
        }
}
