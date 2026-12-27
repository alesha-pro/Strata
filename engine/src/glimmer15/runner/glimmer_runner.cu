#include "glimmer/kernels/attn_int8.cuh"
#include "glimmer/target/target_engine.hpp"
#include "glimmer/draft/proposal.hpp"
#include "glimmer/tp/norm_exchange.hpp"
#include "glimmer/tp/tp.hpp"
#include "glimmer/kernels/linear.cuh"
#include "glimmer/prefill/linear.hpp"
#include "glimmer/prefill/transport.hpp"
#include "glimmer/weights/weights.hpp"
#ifdef GLIMMER_GGUF
#include "glimmer/kernels/gguf.cuh"
#include "glimmer/weights/gguf_tile.hpp"
#endif
#include "control.hpp"
#include "request.hpp"
#include <iostream>
#include <cstring>
#ifdef _WIN32
#include <cstdlib>
// POSIX setenv shim: MSVC has _putenv_s; honour the overwrite flag like glibc.
static int setenv(const char* name,const char* value,int overwrite){
    if(!overwrite&&getenv(name))return 0;
    return _putenv_s(name,value);
}
#endif
#include <algorithm>
#include <numeric>
#include <chrono>
#include <sstream>
#include <fstream>
#include <memory>
#include <map>
#include <vector>
#include <string>
#include <cmath>
#include <climits>
#include <omp.h>
#include <exception>
#include <cstdlib>

namespace {
using namespace glimmer;
namespace d=glimmer::draft;
namespace t=glimmer::target;
namespace l=glimmer::linear;
namespace c=glimmer::comm;
using std::string;
using std::vector;
using std::cerr;
using std::cout;
using d::B;
constexpr int H=6656,I=19968,V=202048;
static_assert(sizeof(l::Hit)==sizeof(d::Candidate));
void ck(cudaError_t rc,int line){
    if(rc)throw std::runtime_error("CUDA line "+std::to_string(line)+" "+cudaGetErrorString(rc));
}
#define CU(x) ck((x),__LINE__)
void require(bool ok,string why){if(!ok)throw std::runtime_error(why);}
double now(){return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();}
int env(const char* key,int fallback){return getenv(key)?std::stoi(getenv(key)):fallback;}

__global__ void lookup(l::Weight w,const int *ids,B *out,const t::State *from,bool raw=false){
    int r=blockIdx.x,token=ids[(from?from->pos:0)+r];
    if(unsigned(token)>=V)return;
    float sum=0;
    B v[13];
    #pragma unroll
    for(int j=0;j<13;++j){
        int col=j*512+threadIdx.x;
        if(w.l.ggml==30)v[j]=reinterpret_cast<const B*>(w.codes)[token*H+col];
        else{
            auto h=w.meta[w.l.param(token,col)];
            int q=(w.codes[w.l.code(token,col)]>>((col&1)*4))&15;
            v[j]=B((q+__half2float(__ushort_as_half(h.offset)))*__half2float(__ushort_as_half(h.scale)));
        }
        sum+=float(v[j])*float(v[j]);
    }
    if(raw){
        for(int j=0;j<13;j++)out[r*H+512*j+threadIdx.x]=v[j];
        return;
    }
    __shared__ float tmp[16];
    for(int k=16;k;k/=2)sum+=__shfl_xor_sync(~0u,sum,k);
    if(!(threadIdx.x%32))tmp[threadIdx.x/32]=sum;
    __syncthreads();
    sum=tmp[threadIdx.x%16];
    for(int k=8;k;k/=2)sum+=__shfl_xor_sync(~0u,sum,k);
    float inv=1.f/sqrtf(sum/H+1e-5f);
    #pragma unroll
    for(int j=0;j<13;++j)out[r*H+512*j+threadIdx.x]=B(float(v[j])*inv);
}
// lookup skips negative IDs. Do not apply the text embedding norm again.
__global__ void scatter_image(const int* ids,const t::State* state,const B* image,B* out){
    int row=blockIdx.x, token=ids[state->pos+row];
    if(token>=0)return;
    for(int i=threadIdx.x;i<H;i+=blockDim.x)out[row*H+i]=image[(-1-token)*H+i];
}
__global__ void unpack(B *src,B *a,B *b,B *v,B *gate,int n,int k){
    int i=blockIdx.x*256+threadIdx.x,r=blockIdx.y;
    B z=src[r*(2*n+2*k)+i];
    if(i<n)a[r*n+i]=z;
    else if(i<n+k)b[r*k+i-n]=z;
    else if(i<n+2*k)v[r*k+i-n-k]=z;
    else gate[r*n+i-n-2*k]=z;
}
__global__ void branch(const float *x,B *y){int i=blockIdx.x*256+threadIdx.x;y[i]=B(x[i]);}
__global__ void qdq(t::Quant z,B *x,int k){
    int i=blockIdx.y*k+blockIdx.x*128+threadIdx.x;
    x[i]=B(float(z.a[i])*float(z.scale[blockIdx.y]));
}
__global__ void get_ids(const d::Candidate *h,int *ids){ids[threadIdx.x]=h[threadIdx.x].id;}
__global__ void teacher_ids(const d::State *state,const int *sequence,int *target){
    target[threadIdx.x]=sequence[state->pos+1+threadIdx.x];
}
// Only used for short, non-wrapping prompts. Future rows cannot affect
// causal attention. Remove their draft KV slots and restore the real end.
__global__ void trim_prefix(d::State* s,d::Cache* cache,const t::State* target,int pad,bool draft){
    int i=blockIdx.x,layer=blockIdx.y;
    if(!i&&!layer&&!threadIdx.x)s->pos-=pad;
    if(!draft)return;
    for(int j=threadIdx.x;j<d::K;j+=blockDim.x){
        int idx=(target->pos+i)*d::K+j;
        cache[layer].key[idx]=B(0.f);cache[layer].value[idx]=B(0.f);
    }
}
__global__ void advance_prompt(d::State *state,int rows,const int *target){
    state->committed_count=rows;
    state->pos+=rows;
    if(target)state->anchor=target[min(16,rows)-1];
}
__global__ void advance_serial(d::State *s,const int *target,d::RoundOutput *out){
    int v=target[0];s->anchor=v;s->pos++;
    s->stopped=(--s->remaining<=0||v==200008||v==200001);
    s->committed_count=1;
    out->count=1;out->emitted_ids[0]=v;out->pos=s->pos;out->stop_flag=s->stopped;
}
__device__ d::Candidate win(d::Candidate x,d::Candidate y){
    return (x.score>y.score||(x.score==y.score&&x.id<y.id))?x:y;
}
__global__ void softcap(float* x,int n){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n)x[i]=20.f*tanhf((float(B(x[i]))*0.19611613513818404f)/20.f);
}
__global__ void greedy(const float *x,d::Candidate *hits,int n,int offset){
    int t=threadIdx.x;
    d::Candidate a{-INFINITY,INT_MAX};
    __shared__ d::Candidate tmp[32];
    for(int i=t;i<n;i+=1024){
        float v=float(B(x[blockIdx.x*n+i]))*0.19611613513818404f;
        a=win(a,{20.f*tanhf(v/20.f),offset+i});
    }
    for(int j=16;j;j/=2)a=win(a,{__shfl_xor_sync(~0u,a.score,j),__shfl_xor_sync(~0u,a.id,j)});
    if(t%32==0)tmp[t/32]=a;
    __syncthreads();
    if(t<32){
        a=tmp[t];
        for(int j=16;j;j/=2)a=win(a,{__shfl_xor_sync(~0u,a.score,j),__shfl_xor_sync(~0u,a.id,j)});
        if(!t)hits[blockIdx.x]=a;
    }
}
// Diagnostic single-device simulation of the posted butterfly wire.
// Match both the local and remote casts in tp_collectives.cu at each stage.
__global__ void fold_shards(const float *xs,B *out,int count,int ranks,bool narrow){
    int i=blockIdx.x*256+threadIdx.x;
    auto cast=[=](float x){return narrow?float(B(x)):x;};
    float a=cast(xs[i])+cast(xs[count+i]);
    if(ranks==4){
        float b=cast(xs[2*count+i])+cast(xs[3*count+i]);
        a=cast(a)+cast(b);
    }
    out[i]=B(a);
}
Control control;
struct Arena {
    vector<void*> ptr;
#ifdef GLIMMER_GGUF
    std::unique_ptr<gguf::Compute> native;
#endif
    void *pinned=nullptr;
    size_t bytes=0;
    template<class T> T *alloc(size_t n,const T *src=nullptr){
        T *q=nullptr;CU(cudaMalloc(&q,n*sizeof(T)));ptr.push_back(q);
        if(src)CU(cudaMemcpy(q,src,n*sizeof(T),cudaMemcpyHostToDevice));
        bytes+=n*sizeof(T);return q;
    }
    B *tensor(const Weights& w,string key){
        const auto& h=w.at(key);
        return alloc<B>(h.bytes/2,(const B*)h.data);
    }
    l::Weight weight(Matrix w,Slice slice){
        if(w.ggml){
            auto [row,n,col,k]=slice;
            require(row>=0&&n>0&&row+n<=w.n&&col>=0&&k>0&&col+k<=w.k&&
                    !(col%128)&&!(k%128),"invalid GGUF slice");
            Layout layout{n,k,col%256,w.ggml};
            // TP4 down projections split 19968 at 4992, midway through a block.
            // Retain both boundary blocks and address only the local columns.
            if(w.ggml==30){
                auto dst=alloc<uint8_t>(size_t(n)*k*2);
                CU(cudaMemcpy2D(dst,k*2,w.codes+(size_t(row)*w.k+col)*2,w.k*2,k*2,n,cudaMemcpyHostToDevice));
                return {layout,dst,nullptr};
            }
            size_t pitch=w.k/256*w.bytes256,bytes=size_t(n)/8*layout.groups()*gguf::tile_bytes(w.ggml);
            vector<int> order;
            if(w.interleaved){
                require(!(row%128)&&!(n%128),"partial GGUF RoPE head");
                for(int i=0;i<n;i++)order.push_back(i/128*128+(i%64)*2+(i%128)/64);
            }
            std::unique_ptr<uint8_t[]> tiles(new uint8_t[bytes]);
            gguf::pack_tiles(w.ggml,w.codes+row*pitch+(col/256)*w.bytes256,pitch,n,layout.groups(),
                             order.empty()?nullptr:order.data(),tiles.get());
            l::Weight packed{layout,alloc<uint8_t>(bytes,tiles.get()),nullptr};
#ifdef GLIMMER_GGUF
            auto norm=alloc<float>(n);
            native->measure(packed,norm,nullptr);
            packed.norm=norm;
#endif
            return packed;
        }
        auto p=pack(w,slice);
        return {p.layout,alloc<uint8_t>(p.layout.bytes(),p.codes.get()),alloc<Params>(p.layout.entries(),p.params.get())};
    }
    l::Weight weight(Matrix w){return weight(w,{0,w.n,0,w.k});}
    l::Weight embed(Matrix a){
        if(a.ggml!=30||env("GLIMMER_GPU_EMBED",0))return weight(a);
        size_t size=size_t(a.n)*a.k*2;
        CU(cudaHostAlloc(&pinned,size,cudaHostAllocMapped|cudaHostAllocPortable));
        std::memcpy(pinned,a.codes,size);
        uint8_t *device=nullptr;
        CU(cudaHostGetDevicePointer(&device,pinned,0));
        return {{a.n,a.k,0,30},device,nullptr};
    }
    ~Arena(){for(auto p:ptr)cudaFree(p);if(pinned)cudaFreeHost(pinned);}
};
struct Mesh {
    int nr,na;
    bool paired=false;
    c::Group all,pairs[2];
    prefill::Group large;
    Mesh(int n,bool hybrid):nr(n),na(hybrid?2:n){
        if(n==1)return;
        vector<int> ids;for(int i=0;i<n;++i)ids.push_back(i);
        bool peer=c::probe(ids);
        require(all.init(ids,peer),"TP init");
        if(all.direct()&&env("GLIMMER_PP_RSAG",1)&&env("GLIMMER_PREFILL",512)>128)
            large.init(n);
        paired=n==4&&(hybrid||env("GLIMMER_DRAFT_TP",1)==2);
        if(paired)for(int i=0;i<2;++i)require(pairs[i].init({2*i,2*i+1},peer),"TP pair init");
        cerr<<"tp="<<nr<<" attn="<<na<<" peer="<<all.direct()<<"\n";
    }
    void verify(){
        if(nr>1)require(all.healthy()&&large.healthy(),"TP fault");
        if(paired)require(pairs[0].healthy()&&pairs[1].healthy(),"TP pair fault");
    }
};
struct Layer {l::Weight q,k,v,gate,o,g,u,down;};
struct Rank: t::Linear {
    int id,n,na,split=1,subgroup=8,tile=64,blocks=8;
    int head_rows=0;
    bool collect_logits=false;
    // Absolute prompt rows, layer-major inside each host page. Global
    // attention already has linear storage on the device. The two local
    // rings wrap independently and decode can overwrite both completely.
    vector<std::unique_ptr<char[]>> history;
    void transfer(int from,int to,bool restore){
        // Blocks of 32 positions for 8-bit attention, else rows of K and V.
        const int groups=cfg.heads==32?2:1,unit=w.split8?32:1,ring=w.split8?t::ring8/32:t::ring;
        const int bytes=groups*(w.split8?int(sizeof(t::KVBlock)):256),arrays=w.split8?39:78;
        constexpr int draft_bytes=d::K*sizeof(B);
        while(from<to){
            int page=from/d::W,off=from%d::W;
            int count=std::min(to-from,d::W-off);
            if(int(history.size())<=page){
                require(!restore&&page==int(history.size()),"missing prompt page");
                history.emplace_back(new char[size_t(d::W)*(arrays*(bytes/unit)+10*draft_bytes)]);
            }
            char* base=history[page].get();
            // All units that hold any of the rows.
            auto copy=[&](void* device,int ring,int bytes,int unit){
                int end=(from+count+unit-1)/unit;
                for(int i=from/unit,n;i<end;i+=n){
                    n=std::min(end-i,ring-i%ring);
                    auto gpu=static_cast<char*>(device)+size_t(i%ring)*bytes;
                    auto cpu=base+size_t(i%(d::W/unit))*bytes;
                    if(restore)CU(cudaMemcpy(gpu,cpu,size_t(n)*bytes,cudaMemcpyHostToDevice));
                    else CU(cudaMemcpy(cpu,gpu,size_t(n)*bytes,cudaMemcpyDeviceToHost));
                }
                base+=size_t(d::W/unit)*bytes;
            };
            for(int i=0;i<52;i++)if(i%4!=3){
                copy(w.keys[i],ring,bytes,unit);
                if(!w.split8)copy(w.values[i],ring,bytes,unit);
            }
            if(cache)for(int i=0;i<5;i++){
                copy(cache[i].key,d::W,draft_bytes,1);
                copy(cache[i].value,d::W,draft_bytes,1);
            }
            from+=count;
        }
    }
    bool skip_head=false,rsag=false,tune=false,canonical=true;
    int batch=16,dp=1,allocation=0;
    bool fast_draft=env("GLIMMER_FAST_DRAFT",1);
    int proposal=0;
    bool fuse_sum=false;
    std::string pp_rows=getenv("GLIMMER_PP_ROWS")?getenv("GLIMMER_PP_ROWS"):"exact";
    std::unique_ptr<prefill::Linear> row_lt;
    c::Rank full{},attn{},draft_group{};
    prefill::Link link{};
    c::Wire wire=c::Wire::FP32;
    enum Mode {int8,mixed,bf16,qad} mode=int8;
    Arena mem;
    std::unique_ptr<Arena> image_mem;
    B* image=nullptr;
    Layer layers[52];
    int sim=env("GLIMMER_SIM_TP",0),sim_attn=env("GLIMMER_SIM_ATTN",sim);
    std::unique_ptr<prefill::Linear> wide;
    const char* save=getenv("GLIMMER_PP_SAVE");
    bool teacher=getenv("GLIMMER_TEACHER")!=nullptr;
    bool directed=env("GLIMMER_REPLAY_ACCEPTANCE",0);
    l::Weight simulated[52][2][4]{};
    float *partial_rows=nullptr;
    l::Weight head,embedding;
    std::map<string,l::Weight> draft_weights;
    cudaStream_t stream{};
    t::Config cfg{};
    t::Workspace w{};
    d::Model model{};
    d::Ops ops{};
    d::Scratch *buf=nullptr;
    d::State *state=nullptr;
    d::Cache *cache=nullptr;
    d::RoundOutput *out=nullptr,*host=nullptr;
    B *concat;
    float *sum,*tmp,*logits;
    d::Candidate *hits;
    int *prompt,*halves;
    size_t size;
    void *scratch;
    std::unique_ptr<t::Engine> engine;
    std::unique_ptr<Graph> pre,early,tail,decode;
    void use(){CU(cudaSetDevice(id));}
    // External events are diagnostic only. Do not time throughput with them.
    bool profiling=false;
    vector<std::pair<const char*,cudaEvent_t>> trace;
    void clear_trace(){
        for(auto e:trace)cudaEventDestroy(e.second);
        trace.clear();
    }
    void mark(const char* next) override {
        if(!profiling)return;
        cudaEvent_t e;
        CU(cudaEventCreate(&e));
        trace.emplace_back(next,e);
        cudaStreamCaptureStatus status;
        CU(cudaStreamIsCapturing(stream,&status));
        CU(cudaEventRecordWithFlags(e,stream,status==cudaStreamCaptureStatusActive?
                                    cudaEventRecordExternal:cudaEventRecordDefault));
    }
    void stages(){
        std::map<string,float> times;
        for(size_t i=1;i<trace.size();i++){
            float ms;
            CU(cudaEventElapsedTime(&ms,trace[i-1].second,trace[i].second));
            times[trace[i-1].first]+=ms;
        }
        if(!times.empty()){
            cerr<<"stages";
            for(auto& t:times)cerr<<" "<<t.first<<"="<<t.second;
            cerr<<"\n";
        }
    }
    ~Rank(){cudaSetDevice(id);clear_trace();cudaStreamDestroy(stream);cudaFreeHost(host);}
    Rank(Mesh& mesh,int i,const Weights& wt,const Weights& dr,int capacity):id(i),n(mesh.nr),na(mesh.na){
        use();CU(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
        CU(cudaHostAlloc(&host,sizeof(*host),cudaHostAllocDefault));
        subgroup=env("GLIMMER_SG",8);split=env("GLIMMER_SPLIT",1);tile=env("GLIMMER_TILE",0);
        tune=env("GLIMMER_TUNE",1);canonical=env("GLIMMER_CANONICAL",1);blocks=env("GLIMMER_BLOCKS",8);rsag=env("GLIMMER_RSAG",0);
        fuse_sum=n>1&&mesh.all.direct()&&env("GLIMMER_SUM_NORM",1)&&!getenv("GLIMMER_STRICT_FP32");
        // All exchanges sharing an epoch must use the same CTA geometry.
        if(fuse_sum)blocks=16;
        proposal=env("GLIMMER_PROPOSAL",n==1?3:n==2?5:7);
        require(proposal>=-1&&proposal<=15,"invalid proposal mask");
        link=mesh.large.links[id];
        full=mesh.all[id];attn=na<n?mesh.pairs[id/2][id%2]:full;
        batch=((teacher&&!env("GLIMMER_TF_WIDE",0))||sim||directed||getenv("GLIMMER_AUDIT"))?16:env("GLIMMER_PREFILL",512);
        require(batch==16||batch==64||batch==128||batch==256||batch==512,"invalid prefill width");
        if(batch>128){
            string method=getenv("GLIMMER_PP_METHOD")?getenv("GLIMMER_PP_METHOD"):"exact";
            select_method(method,env("GLIMMER_PP_TILE",0));
            w.cursor=mem.alloc<int>(1);
        }
        dp=n==1?1:env("GLIMMER_DRAFT_TP",1);
        require(dp==1||dp==2,"invalid draft TP");
        if(dp==2)draft_group=n==2?full:mesh.pairs[id/2][id%2];
        if(!control.directions.empty()){
            cfg.directions=mem.alloc<float>(control.directions.size(),control.directions.data());
            cfg.first=control.first;
            cfg.last=control.last;
            cfg.scale=control.scale;
        }
        cfg.fused=env("GLIMMER_FUSED",1);
        require(!sim||(n==1&&(sim==2||sim==4)&&(sim_attn==2||sim_attn==sim)),"invalid simulated topology");
        if(sim)partial_rows=mem.alloc<float>(sim*16*H);
        const bool tiles=wt.matrices().at("lm_head").ggml!=0;
        int ar=id%na,q=4096/na,kv=na==1?256:128,ff=I/n;
        // Four-bit global KV costs more accuracy than the IQ weights' own
        // arithmetic. GGUF runs default to 8 bits, --kv-type q4 packs the values.
        w.wide_kv=getenv("GLIMMER_KV")?string(getenv("GLIMMER_KV"))=="int8":tiles;
        if(tiles){
            w.packed=!w.wide_kv;
            w.split8=256;
            while(w.split8*128<capacity)w.split8*=2;
        }
        if(batch>128&&capacity<=32768&&!w.split8){
            w.decoded_k=mem.alloc<B>(size_t(capacity)*kv);
            w.decoded_v=mem.alloc<B>(size_t(capacity)*kv);
        }
        cfg.heads=32/na;cfg.ffn=ff;cfg.phase=(id*ff)%256;
        allocation=cfg.bucket=capacity;cfg.chunk=env("GLIMMER_CHUNK",256);
        w.fine=tiles;
#ifdef GLIMMER_GGUF
        if(tiles||(!dr.matrices().empty()&&dr.matrices().at("fc").ggml))
            mem.native=std::make_unique<gguf::Compute>(nullptr);
#endif
        embedding=mem.embed(wt.matrices().at("model.language_model.embed_tokens"));
        if(tiles)cfg.fused=false;
        head=mem.weight(wt.matrices().at("lm_head"),{id*(V/n),V/n,0,H});
        cfg.final=mem.tensor(wt,"model.language_model.norm.weight");
        for(int j=0;j<52;++j){
            string root="model.language_model.layers."+std::to_string(j)+".";
            auto proj=[&](string p,int r,int rows,int col,int k){
                return mem.weight(wt.matrices().at(root+p+"_proj"),{r,rows,col,k});
            };
            int kr=ar*2/na;
            auto& a=layers[j];
            a.q=proj("self_attn.q",ar*q,q,0,H);
            a.gate=proj("self_attn.gate",ar*q,q,0,H);
            a.k=proj("self_attn.k",kr*128,kv,0,H);
            a.v=proj("self_attn.v",kr*128,kv,0,H);
            if(sim){
                for(int r=0;r<sim_attn;r++)simulated[j][0][r]=proj("self_attn.o",0,H,r*q/sim_attn,q/sim_attn);
                for(int r=0;r<sim;r++)simulated[j][1][r]=proj("mlp.down",0,H,r*ff/sim,ff/sim);
            }else{
                a.o=proj("self_attn.o",0,H,ar*q,q);
                a.down=proj("mlp.down",0,H,id*ff,ff);
            }
            a.g=proj("mlp.gate",id*ff,ff,0,H);
            a.u=proj("mlp.up",id*ff,ff,0,H);
            auto norm=[&](string p){return mem.tensor(wt,root+p+"_layernorm.weight");};
            cfg.layers[j]={norm("input"),norm("post_attention"),norm("pre_feedforward"),norm("post_feedforward")};
            if(w.split8){
                int positions=j%4==3?(capacity+63)/64*64:t::ring8;
                size_t blocks=size_t(positions/32)*(kv/128);
                w.keys[j]=j%4==3&&w.packed?(void*)mem.alloc<t::KVPacked>(blocks):mem.alloc<t::KVBlock>(blocks);
                continue;
            }
            size_t bytes=(j%4==3?size_t(capacity)*(w.wide_kv?144:80):t::ring*256)*kv/128;
            w.keys[j]=mem.alloc<char>(bytes);w.values[j]=mem.alloc<char>(bytes);
        }
        auto b=[&](int k){return mem.alloc<B>(batch*k);};
        w.state=mem.alloc<t::State>(1);w.res=b(H);w.branch=b(H);w.x=b(std::max(ff,H));
        w.q=b(q);w.k=b(kv);w.v=b(kv);w.gate=b(q);w.g=b(ff);w.up=b(ff);w.taps=b(5*H);
        // GGUF projections quantize inside the kernels.
        w.z={mem.alloc<signed char>(tiles?1:batch*I),mem.alloc<half>(batch),mem.alloc<int>(batch*80),mem.alloc<float>(batch),0};

        concat=b(tiles?(dr.matrices().empty()?1:5*H):std::max({ff*2,q*2+kv*2,5*H}));
        const int sums=tiles&&n==1?1:batch*H;
        sum=mem.alloc<float>(sums);tmp=mem.alloc<float>(sums);
        logits=mem.alloc<float>(16*V/n);hits=mem.alloc<d::Candidate>(16);
        prompt=mem.alloc<int>(capacity);halves=mem.alloc<int>(batch*4);
        buf=mem.alloc<d::Scratch>(1);state=mem.alloc<d::State>(1);
        cache=dr.matrices().empty()?nullptr:mem.alloc<d::Cache>(5);out=mem.alloc<d::RoundOutput>(1);
        size=(tiles?24ULL:batch>128?132ULL:80ULL)<<20;
        scratch=mem.alloc<char>(size);
        CU(cudaMemset(hits,0,sizeof(*hits)*16));CU(cudaMemset(w.z.amax,0,64));
        if(!dr.matrices().empty())init_draft(dr);
        require(cfg.chunk==128||cfg.chunk==256||cfg.chunk==512||cfg.chunk==1024,"attention chunk");
        int splits=(std::max(capacity,t::ring+cfg.chunk)+cfg.chunk-1)/cfg.chunk;
        size_t partials=size_t(batch)*cfg.heads*splits;
        // GGUF runs and very long contexts bound the workspace and fold the
        // splits in waves. Local attention at M128 needs all of its splits.
        const size_t limit=size_t(env("GLIMMER_ATTN_MB",48))*(1<<20)/sizeof(t::Partial);
        if((tiles||capacity>65536)&&partials>limit){
            partials=std::max(limit,size_t(128*cfg.heads*((t::ring+cfg.chunk)/cfg.chunk+1)));
            w.cells=int(partials);
        }
        if(w.split8){
            const size_t vectors=size_t(batch)*cfg.heads;
            w.cells=int(std::min(vectors*std::max((capacity+w.split8-1)/w.split8,t::window/256+2),
                                 (size_t(env("GLIMMER_ATTN_MB",48))<<20)/sizeof(t::Mean)));
            require(w.cells>=int(4*vectors),"attention workspace");
            partials=(w.cells*sizeof(t::Mean)+sizeof(t::Partial)-1)/sizeof(t::Partial);
        }
        if(capacity>32768){
            // Check each rank after packing, before allocating the large
            // split workspace. Leave room for graph instantiation.
            size_t available,total;
            CU(cudaMemGetInfo(&available,&total));
            require(available>=partials*sizeof(t::Partial)+(256ULL<<20),
                    "insufficient free VRAM on rank "+std::to_string(id)+", lower --max-context");
        }
        w.partial=mem.alloc<t::Partial>(partials);
        cerr<<"rank "<<id<<" device bytes "<<mem.bytes<<"\n";
    }
    void select_method(string method,int width){
        using Method=prefill::Method;
        const std::map<string,Method> methods={{"exact",Method::Exact},{"blocks",Method::Blocks},
            {"bf16",Method::LtBF16},{"fp16",Method::LtHalf},{"fp16f",Method::LtHalfFloat}};
        wide=std::make_unique<prefill::Linear>(methods.at(method),width);
        if(pp_rows!="exact"&&pp_rows!="a8"){
            require(pp_rows=="bf16"||pp_rows=="fp16"||pp_rows=="fp16f","invalid mix prefill");
            row_lt=std::make_unique<prefill::Linear>(methods.at(pp_rows),width);
        }
    }
    void init_draft(const Weights& dr){
        model.parts=dp;
        for(auto& [k,v]:dr.matrices()){
            if(dp==1||k=="fc")draft_weights[k]=mem.weight(v);
            else if(k.find(".o_proj")!=string::npos||k.find(".down_proj")!=string::npos)
                draft_weights[k]=mem.weight(v,{0,v.n,(id%2)*(v.k/2),v.k/2});
            else draft_weights[k]=mem.weight(v,{(id%2)*(v.n/2),v.n/2,0,v.k});
        }
        model.fc=&draft_weights.at("fc");
        auto get=[&](string k){return mem.tensor(dr,k);};
        model.hidden_norm=get("hidden_norm.weight");model.norm=get("norm.weight");
        model.selector={get("candidate_selector.hidden_projection.weight"),get("candidate_selector.predecessor_codebook"),get("candidate_selector.successor_codebook")};
        for(int j=0;j<5;++j){
            string root="layers."+std::to_string(j)+".";
            auto proj=[&](string p){return &draft_weights.at(root+p+"_proj");};
            auto norm=[&](string p){return get(root+p+".weight");};
            auto conv=[&](string p){return d::Conv{get(root+p+".kernel_projection.weight"),get(root+p+".base_kernel")};};
            model.layers[j]={proj("self_attn.q"),proj("self_attn.k"),proj("self_attn.v"),proj("self_attn.o"),
                proj("mlp.gate"),proj("mlp.up"),proj("mlp.down"),norm("input_layernorm"),norm("post_attention_layernorm"),
                norm("self_attn.q_norm"),norm("self_attn.k_norm"),conv("attention_conv"),conv("mlp_conv")};
        }
        ops={this,dlinear,embed,dhead,verify,publish,l::conv_projection};
#ifdef GLIMMER_GGUF
        if(draft_weights.at("fc").l.ggml){
            // Joint K/V, split FC and split convolutions read packed INT4.
            proposal=proposal<0?-1:2;
            ops.project_pair=project_gguf;
            ops.context_kv=context_kv;
        }else
#endif
        if(env("GLIMMER_DRAFT_FUSE",1))ops.project_pair=project_pair;
    }

    void run(l::Job& j,cudaStream_t st,bool draft=false){
#ifdef GLIMMER_GGUF
        if(j.w[0].l.ggml)return mem.native->run(j,scratch,size,logits,st);
#endif
        j.subgroup=subgroup;
        if(j.head==l::Head::none){
            j.tile=tile;
            if(j.w[0].l.n<=6656)j.split=std::min(split,j.w[0].l.groups());
            if(tune){
                int width=0;for(int i=0;i<j.count;i++)width+=j.w[i].l.n;
                j.split=std::min(j.w[0].l.groups(),width>=16000?1:width>=8000?4:width>=3600&&j.w[0].l.k==H?4:8);
                // Keep the panel kernel for full A8 down. Compact K quarters
                // preserve the same reduction tree across TP sizes.
                if(!tile&&j.a.a&&j.m==16&&j.w[0].l.k==I)j.tile=16;
                if(!j.a.a&&width==H&&j.w[0].l.k>=4992&&j.w[0].l.k<=I)j.split=2;
                if(fast_draft&&draft&&((width==H&&j.w[0].l.k==4096/dp)||width==I/2))
                    j.split=2;
                if(canonical&&j.a.a){
                    if(j.count==4)j.split=4;
                    if(j.count==2)j.split=1;
                    if(j.count==1&&j.w[0].l.n==H){
                        int k=j.w[0].l.k;
                        j.split=k>=4992?k/4992:k/1024;
                        j.quarters=j.split>1;j.half_sums=halves;
                    }
                }
                j.compact=j.a.a!=nullptr&&j.split>1;
            }
        }
        if(j.m>128){
            auto& path=row_lt&&!draft&&mode==mixed&&j.x?row_lt:wide;
            CU(path->run(j,scratch,size,st,draft));
        }
        else CU(l::launch(j,scratch,size,st));
    }
    bool fused(int m)const{return m==16&&fuse_sum&&wire==c::Wire::BF16;}
    bool sum_norm(t::Op op,int m,t::Workspace& z,const B* post,const B* pre,
                  t::Quant quant,bool final,cudaStream_t st)override{
        bool dbg=m==16&&getenv("GLIMMER_SDUMP5");
        if(dbg)d::probe_candidates(-1,100,buf->candidates,st);
        if((m==1||m==16)&&n==1&&mem.native&&head.l.ggml&&!sim&&!quant.a&&!quant.amax&&!cfg.directions){
            mem.native->norm(m,z.res,z.branch,post,pre,z.x,final,scratch,st);
            if(dbg)d::probe_candidates(-1,101,buf->candidates,st);
            return true;
        }
        if(!fused(m))return false;
        mark("comm");
        CU(c::sum_norm(op==t::Op::o?attn:full,tmp,{z.res,z.x,post,pre,quant,final},st));
        if(dbg)d::probe_candidates(-1,102,buf->candidates,st);
        mark("verify");
        return true;
    }
    bool gather(int m,t::Workspace& z,const t::Means& p,cudaStream_t st)override{
        if((m!=1&&m!=16)||!mem.native||!head.l.ggml||sim)return false;
        mem.native->gather(m,p,z.gate,z.x,scratch,st);
        if(m==16&&getenv("GLIMMER_SDUMP5"))d::probe_candidates(-1,103,buf->candidates,st);
        return true;
    }
    void maximum(t::Op op,int m,float *a,cudaStream_t st)override{
        mark("comm");
        for(int i=0;i<m;i+=128)c::amax(op==t::Op::o?attn:full,a+i,a+i,st,std::min(m,128));
        if(m==16&&getenv("GLIMMER_SDUMP5"))d::probe_candidates(-1,104,buf->candidates,st);
        mark("verify");
    }
    void project(t::Op op,int i,int m,int width,t::Workspace& z,cudaStream_t st)override{
        // [SAMPLED-DRAFT] SDUMP5: per-op probe of the candidate region (replayed).
        if(m==16&&op!=t::Op::head&&getenv("GLIMMER_SDUMP5"))
            d::probe_candidates(i,int(op),buf->candidates,st);
        bool row=op==t::Op::o||op==t::Op::down;
        if(m>128&&profiling)mark(op==t::Op::o?"o":op==t::Op::down?"down":op==t::Op::qkvg?"qkvg":op==t::Op::gate_up?"gate_up":"head");
        if(op==t::Op::head&&skip_head){
            if(mem.native)mem.native->forget();
            if(m==16&&getenv("GLIMMER_SDUMP5"))d::probe_candidates(-1,110,buf->candidates,st);
            return;
        }
        if(op==t::Op::head&&head_rows)m=head_rows;
        l::Job j;j.m=m;
        if(mode==int8||(mode==mixed&&(!row||(cfg.wide_a8&&m>128))))j.a={z.z.a,z.z.scale,z.z.sum};
        else{
            if(mode==qad)qdq<<<dim3(width/128,m),128,0,st>>>(z.z,z.x,width);
            j.x=z.x;
        }
        if(op==t::Op::head){
            if(m>16){
                if(j.a.a){
                    j.a.a+=(m-16)*H;
                    j.a.scale+=m-16;
                    j.a.sums+=(m-16)*(H/256);
                }else j.x+=(m-16)*H;
                j.m=m=16;
            }
            mark("head");j.w[0]=head;j.base_id=id*head.l.n;
            if(m>=3){
                // [SAMPLED-DRAFT] GLIMMER_NO_JOUT=1: bisect whether the target
                // head's full-logits write clobbers the draft pool.
                if(teacher||save||(collect_logits&&head_rows&&!env("GLIMMER_NO_JOUT",0)))j.out=logits;
                j.head=l::Head::greedy;j.top=reinterpret_cast<l::Hit*>(hits);
                run(j,st);
            }else{
                j.out=logits;run(j,st);
                greedy<<<m,1024,0,st>>>(logits,hits,head.l.n,j.base_id);
                if(collect_logits)softcap<<<(m*head.l.n+255)/256,256,0,st>>>(logits,m*head.l.n);
            }
            if(n>1){mark("comm");c::merge(full,hits,hits,false,st);}
            mark("commit");
            get_ids<<<1,m,0,st>>>(hits,buf->target);
            return;
        }
        auto& a=layers[i];
        if(row&&sim){
            int down=op==t::Op::down,ranks=down?sim:sim_attn,k=width/ranks;
            for(int r=0;r<ranks;r++){
                CU(cudaMemcpy2DAsync(concat,k*sizeof(B),z.x+r*k,width*sizeof(B),
                                     k*sizeof(B),m,cudaMemcpyDeviceToDevice,st));
                l::Job part;part.m=m;part.w[0]=simulated[i][down][r];part.x=concat;
                part.out=partial_rows+r*m*H;
                run(part,st);
            }
            fold_shards<<<m*H/256,256,0,st>>>(partial_rows,z.branch,m*H,ranks,wire==c::Wire::BF16);
        }else if(row){
            j.w[0]=op==t::Op::o?a.o:a.down;
            if(m<3&&mode==mixed){
                // Match the M16 BF16 MMA reduction order for the serial oracle.
                CU(cudaMemsetAsync(z.x+m*width,0,(16-m)*width*sizeof(B),st));
                j.m=16;
            }
            if(n==1){j.rounded=z.branch;run(j,st);}
            else{
                j.out=tmp;run(j,st);
                // The down branch must restore the x/g swap before sum_norm.
                if(fused(m))return;
                mark("comm");
                if(m>128&&link.size&&(op!=t::Op::o||n==na)){
                    CU(prefill::sum(link,tmp,sum,z.branch,m,wire==c::Wire::BF16,env("GLIMMER_PP_CTAS",12),st));
                    mark("verify");
                    return;
                }
                for(int r=0;r<m;r+=128)
                    CU(c::sum(op==t::Op::o?attn:full,tmp+r*H,sum+r*H,std::min(128,m)*H,wire,
                              m>128?env("GLIMMER_PP_RSAG",1):rsag,blocks,256,st));
                mark("verify");branch<<<m*H/256,256,0,st>>>(sum,z.branch);
            }
        }else if(op==t::Op::qkvg){
            j.count=4;j.w[0]=a.q;j.w[1]=a.k;j.w[2]=a.v;j.w[3]=a.gate;
            if(cfg.fused||a.q.l.ggml){
                j.direct[0]=z.q;j.direct[1]=z.k;j.direct[2]=z.v;j.direct[3]=z.gate;
                run(j,st);
            }else{
                j.rounded=concat;run(j,st);
                unpack<<<dim3((a.q.l.n+a.k.l.n)/128,m),256,0,st>>>(concat,z.q,z.k,z.v,z.gate,a.q.l.n,a.k.l.n);
            }
        }else if(cfg.fused&&m>=3){
            j.count=2;j.w[0]=a.g;j.w[1]=a.u;j.rounded=z.g;
            j.swiglu=true;j.single_silu=env("GLIMMER_SINGLE_SILU",1);
            run(j,st);
        }else{
            j.count=2;j.w[0]=a.g;j.w[1]=a.u;
            if(a.g.l.ggml){
                j.direct[0]=z.g;j.direct[1]=z.up;
                run(j,st);
                return;
            }
            j.rounded=concat;
            run(j,st);
            unpack<<<dim3(a.g.l.n/128,m),256,0,st>>>(concat,z.g,nullptr,nullptr,z.up,a.g.l.n,0);
        }
    }
    static cudaError_t project_pair(void* u,const d::Layer& layer,d::Scratch* b,bool qkv,cudaStream_t st){
        auto& r=*static_cast<Rank*>(u);
        auto weight=[](const void* h){return *static_cast<const l::Weight*>(h);};
        l::Job j;
        j.x=b->prepared;
        if(qkv){
            j.count=3;j.split=8;j.q_split=4*r.dp;
            j.w[0]=weight(layer.q);j.w[1]=weight(layer.k);j.w[2]=weight(layer.v);
            j.direct[0]=b->q;j.direct[1]=b->k;j.direct[2]=b->v;
        }else{
            j.count=2;j.split=r.dp;j.swiglu=true;j.single_silu=false;
            j.w[0]=weight(layer.gate);j.w[1]=weight(layer.up);j.rounded=b->gate;
        }
        return l::launch(j,r.scratch,r.size,st);
    }
#ifdef GLIMMER_GGUF
    static cudaError_t project_gguf(void* u,const d::Layer& layer,d::Scratch* b,bool qkv,cudaStream_t st){
        auto& r=*static_cast<Rank*>(u);
        auto weight=[](const void* h){return *static_cast<const l::Weight*>(h);};
        l::Job j;
        j.x=b->prepared;
        if(qkv){
            j.count=3;
            j.w[0]=weight(layer.q);j.w[1]=weight(layer.k);j.w[2]=weight(layer.v);
            j.direct[0]=b->q;j.direct[1]=b->k;j.direct[2]=b->v;
        }else{
            j.count=2;
            j.w[0]=weight(layer.gate);j.w[1]=weight(layer.up);
            j.direct[0]=b->gate;j.direct[1]=b->up;
        }
        r.mem.native->run(j,r.scratch,r.size,nullptr,st);
        // The drafter rounds SiLU to BF16 before the product.
        if(!qkv)t::swiglu(16,j.w[0].l.n,b->gate,b->up,b->gate,{},st,true);
        return cudaGetLastError();
    }
    static cudaError_t context_kv(void* u,const d::Model& m,const B* x,B*const* out,cudaStream_t st){
        auto& r=*static_cast<Rank*>(u);
        l::Weight w[10];
        for(int i=0;i<5;i++){
            w[2*i]=*static_cast<const l::Weight*>(m.layers[i].k);
            w[2*i+1]=*static_cast<const l::Weight*>(m.layers[i].v);
        }
        r.mem.native->run(x,16,w,out,10,r.scratch,r.size,st);
        return cudaGetLastError();
    }
#endif
    static cudaError_t dlinear(void *u,const void *wt,const B *x,B *y,int m,int n,int k,cudaStream_t st){
        auto& r=*(Rank*)u;
        l::Job j;j.x=x;j.rounded=y;j.m=m;j.w[0]=*(const l::Weight*)wt;
        if(j.w[0].l.n!=n||j.w[0].l.k!=k)return cudaErrorInvalidValue;
        // Split O and down over the two matching ranks. The tap
        // projection shares their output width but stays replicated.
        if(r.dp==2&&n==H&&k!=5*H){
            j.rounded=nullptr;j.out=r.tmp;
            r.run(j,st,true);
            r.mark("comm");CU(c::sum(r.draft_group,r.tmp,r.sum,m*H,r.wire,false,r.blocks,256,st));
            r.mark("draft");branch<<<m*H/256,256,0,st>>>(r.sum,y);
        }else r.run(j,st,true);
        return cudaGetLastError();
    }
    static cudaError_t embed(void *u,const int *ids,B *y,cudaStream_t st){
        lookup<<<16,512,0,st>>>(((Rank*)u)->embedding,ids,y,nullptr,env("GLIMMER_DRAFT_RAW",1));
        return cudaGetLastError();
    }
    static cudaError_t dhead(void *u,const B *x,d::Candidate *y,cudaStream_t st){
        auto& r=*(Rank*)u;
        r.mark("head");l::Job j;j.x=x+H;j.m=15;j.w[0]=r.head;j.head=l::Head::draft16;
        j.base_id=r.head.l.n*r.id;j.top=reinterpret_cast<l::Hit*>(y);
        r.run(j,st);
        if(r.n>1){r.mark("comm");c::merge(r.full,y,y,true,st);}
        r.mark("draft");
        return cudaGetLastError();
    }
    static cudaError_t verify(void *u,const d::State*,const int *ids,int*,B*,cudaStream_t st){
        auto& r=*(Rank*)u;
        d::watch_mirror(1,st); // [WATCH] mirror state at verify entry (in-graph)
        lookup<<<16,512,0,st>>>(r.embedding,ids,r.w.res,nullptr);
        // [SAMPLED-DRAFT] SDUMP4: skip the window head to bisect the
        // candidates clobber (head write vs layer forward).
        if(getenv("GLIMMER_SDUMP4")){
            static bool once=false;
            if(!once){once=true;
                fprintf(stderr,"[SDUMP4] logits=%p..%p hits=%p..%p buf=%p..%p scratch=%p..%p\n",
                        (void*)r.logits,(void*)(r.logits+16*V),(void*)r.hits,(void*)(r.hits+16),
                        (void*)r.buf,(void*)(r.buf+1),(void*)r.scratch,(void*)((char*)r.scratch+r.size));
                fprintf(stderr,"[RUNNER-TU] sizeof(Scratch)=%zu cand=%zu ids=%zu qd=%zu q_rows=%zu\n",
                        sizeof(d::Scratch),offsetof(d::Scratch,candidates),offsetof(d::Scratch,ids),
                        offsetof(d::Scratch,qd),offsetof(d::Scratch,q_rows));}
            r.skip_head=true;
        }
        r.engine->shadow(16,st);
        d::watch_mirror(2,st); // [WATCH] mirror state after the target forward (in-graph)
        if(getenv("GLIMMER_SDUMP4"))r.skip_head=false;
        return cudaGetLastError();
    }
    static cudaError_t publish(void *u,const d::State *s,cudaStream_t st){
        ((Rank*)u)->engine->commit(&s->commit_k,st);return cudaGetLastError();
    }
    void prefill(int rows,bool last,bool with_draft,int pad=0){
        lookup<<<rows,512,0,stream>>>(embedding,prompt,w.res,w.state);
        if(image)scatter_image<<<rows,512,0,stream>>>(prompt,w.state,image,w.res);
        skip_head=!last||directed;
        head_rows=rows-pad;
        engine->shadow(rows,stream,last);engine->commit(rows-pad-1,stream);
        head_rows=0;
        skip_head=false;
        if(directed&&last)teacher_ids<<<1,16,0,stream>>>(state,prompt,buf->target);
        advance_prompt<<<1,1,0,stream>>>(state,rows,last?buf->target:nullptr);
        mark("fc_kv");
        if(with_draft&&rows>16)
            CU(d::prefix(model,ops,state,w.taps,cache,rows,concat,w.branch,w.x,w.g,w.up,stream));
        else if(!last&&with_draft)CU(d::append(model,ops,state,w.taps,cache,buf,stream));
        if(pad)trim_prefix<<<dim3(pad,5),256,0,stream>>>(state,cache,w.state,pad,with_draft);
        CU(cudaGetLastError());
    }
    void round(bool serial){
        mark(serial?"verify":"draft");
        if(serial){
            lookup<<<1,512,0,stream>>>(embedding,&state->anchor,w.res,nullptr);
            engine->shadow(1,stream);engine->commit(0,stream);
            advance_serial<<<1,1,0,stream>>>(state,buf->target,out);
        }else{
            if(proposal<0){
                CU(d::append(model,ops,state,w.taps,cache,buf,stream));
                CU(d::draft16(model,ops,state,cache,buf,stream));
            }else{
                d::Proposal plan{static_cast<float*>(scratch),dp==2?&draft_group:nullptr,
                                 bool(proposal&1),bool(proposal&2),bool(proposal&4),bool(proposal&8)};
                CU(d::propose(model,ops,state,w.taps,cache,buf,plan,stream));
            }
            mark("verify");
            if(directed){
                // Acceptance on a fixed trajectory. Every row that can be
                // committed has the same input as the proposal. No LM head.
                lookup<<<16,512,0,stream>>>(embedding,prompt,w.res,w.state);
                skip_head=true;engine->shadow(16,stream);skip_head=false;
                teacher_ids<<<1,16,0,stream>>>(state,prompt,buf->target);
            }else CU(verify(this,state,buf->ids,buf->target,w.taps,stream));
            d::commit(state,buf->ids,buf->target,out,stream);
            CU(publish(this,state,stream));
        }
        CU(cudaGetLastError());
        CU(cudaMemcpyAsync(host,out,sizeof(*out),cudaMemcpyDeviceToHost,stream));
        mark("end");
    }
    // [SAMPLED-DRAFT] Draft + window verify only: the greedy commit and publish
    // are skipped. The host verifies exactly (speculative sampling against the
    // full per-row logits the head wrote), then launches commit_sampled and
    // publish outside the graph.
    void round_sampled(){
        mark("draft");
        if(getenv("GLIMMER_SDUMP5"))d::probe_reset(stream);
        if(proposal<0){
            CU(d::append(model,ops,state,w.taps,cache,buf,stream));
            CU(d::draft16(model,ops,state,cache,buf,stream));
        }else{
            d::Proposal plan{static_cast<float*>(scratch),dp==2?&draft_group:nullptr,
                             bool(proposal&1),bool(proposal&2),bool(proposal&4),bool(proposal&8)};
            CU(d::propose(model,ops,state,w.taps,cache,buf,plan,stream));
        }
        mark("verify");
        CU(verify(this,state,buf->ids,buf->target,w.taps,stream));
        CU(cudaGetLastError());
        mark("end");
    }
    void reset(const vector<int>& ids,int tokens,string precision,string wire_name,int cached=0){
        use();
        if(head.l.ggml)mode=bf16;
        else if(precision=="a8")mode=int8;
        else if(precision=="mix")mode=mixed;
        else if(precision=="a16")mode=bf16;
        else if(precision=="qad")mode=qad;
        else throw std::runtime_error("bad precision");
        require(wire_name=="fp32"||wire_name=="bf16","bad wire");
        wire=wire_name=="bf16"?c::Wire::BF16:c::Wire::FP32;
        require(!sim||mode==mixed||head.l.ggml,"simulated TP requires mix");
        cfg.bucket=allocation;
        if(!teacher&&env("GLIMMER_BUCKETS",1))
            cfg.bucket=std::min(allocation,int(ids.size())+tokens+16);
        cfg.wide_a8=mode==mixed&&pp_rows=="a8";
        cfg.no_quant=mode==bf16;cfg.no_row_quant=mode==mixed||mode==bf16;
        engine=std::make_unique<t::Engine>(cfg,w,*this);
        d::State init{0,cached,0,tokens-1,0,0};
        CU(cudaMemcpy(state,&init,sizeof(init),cudaMemcpyHostToDevice));
        t::State target{cached,0,0,0};
        CU(cudaMemcpy(w.state,&target,sizeof(target),cudaMemcpyHostToDevice));
        if(cached)transfer(std::max(0,cached-d::W),cached,true);
        if(save)CU(cudaMemset(cache,0,5*sizeof(d::Cache)));
        CU(cudaMemcpy(prompt+cached,ids.data()+cached,(ids.size()-cached)*4,cudaMemcpyHostToDevice));
        CU(cudaDeviceSynchronize());
        pre.reset();early.reset();tail.reset();decode.reset();clear_trace();
    }
    template<class Fn> void capture(std::unique_ptr<Graph>& g,Fn fn){
        use();g=std::make_unique<Graph>();
        CU(g->capture(stream,[&](cudaStream_t){fn();return cudaGetLastError();}));
    }
    void sync(){use();CU(cudaStreamSynchronize(stream));}
    int anchor(){
        use();int v;
        CU(cudaMemcpy(&v,&state->anchor,4,cudaMemcpyDeviceToHost));return v;
    }
    void validate(int expected){
        use();t::State a;d::State b;
        CU(cudaMemcpy(&a,w.state,sizeof(a),cudaMemcpyDeviceToHost));
        CU(cudaMemcpy(&b,state,sizeof(b),cudaMemcpyDeviceToHost));
        fprintf(stderr,"[VALIDATE] a.pos=%d b.pos=%d expected=%d a.error=%d a.pending=%d b.remaining=%d b.stopped=%d\n",
                a.pos,b.pos,expected,a.error,a.pending,b.remaining,b.stopped);
        require(!a.error&&!a.pending&&a.pos==b.pos&&b.pos==expected,"commit state mismatch");
    }
};
#include "prefill_bench.cuh"
struct Case {
    string topology,mode,precision,wire,path;
    int tokens;
    vector<int> ids;
    int width=0,pp_tile=0;
    string pp_method;
    void load(){
        require(tokens>=2&&tokens<=16384,"invalid output limit");
        require(topology=="1"||topology=="2"||topology=="4"||topology=="hybrid","invalid topology");
        require(mode=="serial"||mode=="graph"||(mode=="eager"&&topology=="1"),"invalid mode");
        std::ifstream f(path);require(bool(f),"missing prompt "+path);
        string text((std::istreambuf_iterator<char>(f)),{});
        for(char& c:text)if(c=='['||c==']'||c==',')c=' ';
        std::istringstream ss(text);int v;
        while(ss>>v){require(v>=0&&v<V,"invalid ID");ids.push_back(v);}
        require(ss.eof()&&!ids.empty()&&ids.size()+tokens+16<=262144,"invalid ID array");
    }
};
struct Session {
    Mesh mesh;
    vector<std::unique_ptr<Rank>> ranks;
    Session(int n,bool hybrid,const Weights& wt,const Weights& dr,int cap):mesh(n,hybrid){
        for(int r=0;r<n;r++)ranks.emplace_back(std::make_unique<Rank>(mesh,r,wt,dr,cap));
    }
    template<class F> void each(F fn){
        if(mesh.nr==1){ranks[0]->use();fn(*ranks[0]);return;}
        std::exception_ptr errors[4];
        int nr=mesh.nr;
        #pragma omp parallel for num_threads(nr) schedule(static,1)
        for(int i=0;i<nr;++i){
            try{ranks[i]->use();fn(*ranks[i]);}
            catch(...){errors[i]=std::current_exception();}
        }
        for(auto& e:errors)if(e)std::rethrow_exception(e);
    }
    void sync(){each([](Rank& r){r.sync();});}
    // Diagnostic capture only. Never insert host reads into a replay graph.
    template<class T> void dump(std::ofstream& f,const T *ptr,size_t n){
        vector<T> tmp(n);
        CU(cudaMemcpy(tmp.data(),ptr,sizeof(T)*n,cudaMemcpyDeviceToHost));
        f.write(reinterpret_cast<const char*>(tmp.data()),sizeof(T)*n);
    }
    void force(const Case& test){
        require(test.mode=="graph","teacher requires graph");
        auto& r=*ranks.front();
        int total=int(test.ids.size())-1,begin=total-test.tokens;
        require(begin>=0,"expected prompt plus continuation IDs");
        auto ids=test.ids;
        int prompt=begin+1,width=r.batch;
        while(width>128&&width>prompt)width/=2;
        int first=width>128?prompt:0;
        ids.resize(first+(total-first+15)/16*16,200018);
        each([&](Rank& a){a.reset(ids,test.tokens,test.precision,test.wire);});
        std::filesystem::path name=std::filesystem::path(test.path).stem();
        std::string tag=test.precision;
        if(mesh.nr>1)tag+="_"+test.topology+"_"+test.wire;
        if(r.sim)tag+=std::to_string(r.sim)+"a"+std::to_string(r.sim_attn)+test.wire;
        std::ofstream dst(std::filesystem::path(getenv("GLIMMER_TEACHER"))/
                          (name.string()+"."+tag+".f32"),std::ios::binary);
        require(dst.good(),"teacher output directory");
        each([](Rank& a){
            a.capture(a.pre,[&]{a.prefill(16,false,false);});
            a.capture(a.decode,[&]{a.prefill(16,true,false);});
        });
        std::vector<float> data(16*V);
        int written=0;
        auto write_rows=[&](int start,int count){
            each([&](Rank& a){
                int width=V/a.n;
                CU(cudaMemcpy2DAsync(data.data()+a.id*width,V*4,a.logits+start*width,width*4,
                                     width*4,count,cudaMemcpyDeviceToHost,a.stream));
                a.sync();
            });
            dst.write((char*)data.data(),count*V*4);
            written+=count;
        };
        if(first){
            // Mirror free prefill, including the final wide block on aligned
            // prompts. Causal shadow rows beyond prompt are never committed.
            int chunks=(prompt-1)/width,last=prompt-chunks*width;
            int pad=last>64&&last<128&&prompt+128-last<=std::min({d::W,r.allocation,int(ids.size())})
                    &&env("GLIMMER_PP_PAD",1)?128-last:0;
            int tail=last==width||pad?0:(last-1)/16;
            last-=16*tail;
            if(chunks)each([&](Rank& a){a.capture(a.early,[&]{a.prefill(width,false,false);});});
            for(int i=0;i<chunks+tail;i++)
                each([&](Rank& a){CU((i<chunks?a.early:a.pre)->replay(a.stream));});
            each([&](Rank& a){a.prefill(last+pad,true,false,pad);});
            write_rows(std::min(16,last)-1,1);
        }
        for(int i=first;i<total;i+=16){
            bool score=i+16>begin;
            each([&](Rank& a){CU((score?a.decode:a.pre)->replay(a.stream));});
            if(!score)continue;
            int start=std::max(0,begin-i);
            write_rows(start,std::min(16,total-i)-start);
        }
        dst.close();each([&](Rank& a){a.validate(ids.size());});mesh.verify();
        require(dst.good()&&written==test.tokens,"teacher output size");
        cout<<name<<" "<<tag<<" rows="<<written<<std::endl;
    }
    vector<int> previous;
    vector<uint16_t> previous_image;
    void run(const Case& test,Options* options=nullptr){
        bool resident=options!=nullptr;
        const bool drafts=ranks[0]->cache!=nullptr;
        bool sampling=resident&&options->temperature>0;
        const char* audit=resident?getenv("GLIMMER_STDIO_LOGITS"):nullptr;
        int cached=0;
        if(resident&&options->reuse){
            int limit=std::min(previous.size(),test.ids.size()-1);
            while(cached<limit&&previous[cached]==test.ids[cached]){
                int token=test.ids[cached];
                if(token<0){
                    size_t offset=size_t(-1-token)*H;
                    if(std::memcmp(previous_image.data()+offset,options->image.data()+offset,H*2))break;
                }
                ++cached;
            }
        }
        bool directed=ranks.front()->directed;
        require(!directed||(mesh.nr==1&&test.mode=="graph"&&!getenv("GLIMMER_TEACHER")&&
                int(test.ids.size())>test.tokens),"invalid acceptance replay");
        if(getenv("GLIMMER_TEACHER"))return force(test);
        require(!env("GLIMMER_PROFILE",0)||!env("GLIMMER_PP_PROFILE",0),"select one profiler");
        bool serial=test.mode=="serial",graph=test.mode!="eager";
        // [SAMPLED-DRAFT] temperature>0 rides the drafted window; the host
        // verifies exactly (same filters as Options::sample). Falls back to
        // serial when disabled or when the request ships no top_k (cost guard).
        bool sdraft=sampling&&!serial&&ranks.size()==1&&options->top_k>0
                    &&!getenv("GLIMMER_NO_SAMPLED_DRAFT");
        // [SAMPLED-DRAFT] Requests that sample but cannot ride the drafted
        // window (TP, no top_k, disabled) keep upstream's exact serial
        // sampling. 2026-12-23: fixes an unintended hybrid path where
        // top_k-less sampled requests ran greedy-draft rounds with one
        // sampled token spliced per round (wrong distribution at temp>0).
        if(sampling&&!sdraft)serial=true;
        int p=int(test.ids.size())-(directed?test.tokens:0),batch=ranks[0]->batch;
        if(!directed)batch=std::min(batch,test.width?test.width:env("GLIMMER_PP_LIMIT",batch));
        if(!test.pp_method.empty())each([&](Rank& r){
            require(batch>128,"method override needs wide batch");
            r.select_method(test.pp_method,test.pp_tile);
        });
        require(batch==16||batch==64||batch==128||batch==256||batch==512,"prefill limit");
        int suffix=p-cached;
        while(batch>128&&suffix<batch)batch/=2;
        int chunks=(suffix-1)/batch,last=suffix-chunks*batch;
        // Pack a short ragged tail into one causal 128-row block. Never
        // overwrite a live draft-ring slot by speculatively padding it.
        int pad=batch>128&&last>64&&last<128&&p+128-last<=std::min(d::W,ranks[0]->allocation)
                &&env("GLIMMER_PP_PAD",1)?128-last:0;
        int tail=last==batch||pad?0:(last-1)/16;
        last-=16*tail;
        int early=(!resident&&!serial&&!getenv("GLIMMER_AUDIT")&&!env("GLIMMER_NO_DRAFT_SKIP",0))?std::max(0,(p-d::W)/batch):0;
        auto input=test.ids;
        if(pad)input.resize(input.size()+pad,200018);
        if(directed)input.resize(input.size()+16,200018);
        cerr<<"case "<<test.topology<<" "<<test.mode<<" "<<test.precision<<" "<<test.wire<<" "<<test.path<<" p="<<p<<"\n";
        double origin=now();
        each([&](Rank& r){
            r.collect_logits=sampling||audit;
            {int z=0;CU(cudaMemcpyAsync(&r.buf->q_rows,&z,sizeof(int),cudaMemcpyHostToDevice,r.stream));}
            r.reset(input,test.tokens,test.precision,test.wire,cached);
            r.image_mem.reset();
            r.image=nullptr;
            if(resident&&options->image_rows){
                r.image_mem=std::make_unique<Arena>();
                r.image=r.image_mem->alloc<B>(options->image.size());
                CU(cudaMemcpy(r.image,options->image.data(),options->image.size()*2,cudaMemcpyHostToDevice));
            }
        });
        // Compile only the partitions reachable in the current interval.
        // Shrinking the grid does not change split boundaries or cache indices.
        int limit=ranks[0]->cfg.bucket;
        auto bucket=[&](int need){
            if(!graph||directed||!env("GLIMMER_BUCKETS",1))return limit;
            return std::min(limit,need<=512?512:need<=1024?1024:need<=2048?2048:limit);
        };
        int live=bucket(p+16);
        auto capture_decode=[&](Rank& r){
            r.cfg.bucket=live;
            r.engine=std::make_unique<t::Engine>(r.cfg,r.w,r);
            r.clear_trace();
            r.profiling=env("GLIMMER_PROFILE",0)>(r.id?1:0);
            if(sdraft)r.head_rows=16; // keep the window head's full per-row logits
            r.capture(r.decode,[&]{if(sdraft)r.round_sampled();else r.round(serial);});
            r.profiling=false;
        };
        // Empty splits still cost a CTA each. Follow a long prompt with a
        // growing grid instead of launching the final one for every chunk.
        const bool grow=ranks[0]->head.l.ggml&&graph&&limit>8192;
        auto level=[&](int need){
            if(!grow)return limit;
            int k=8192;
            while(k<need)k+=k/2;
            return std::min(limit,k);
        };
        int reach=level(cached+(chunks?batch:0)+16);
        auto capture_prompt=[&](Rank& r,int from){
            r.cfg.bucket=reach;
            r.engine=std::make_unique<t::Engine>(r.cfg,r.w,r);
            r.early.reset();r.pre.reset();r.tail.reset();
            if(from<early)r.capture(r.early,[&]{r.prefill(batch,false,false);});
            if(from<chunks&&chunks>early)r.capture(r.pre,[&]{r.prefill(batch,false,(resident&&drafts)||!serial);});
            if(tail)r.capture(r.tail,[&]{r.prefill(16,false,(resident&&drafts)||!serial);});
        };
        each([&](Rank& r){
            if(grow){
                capture_prompt(r,0);
                if(graph)capture_decode(r);
                return;
            }
            if(early)r.capture(r.early,[&]{r.prefill(batch,false,false);});
            if(chunks>early)r.capture(r.pre,[&]{r.prefill(batch,false,(resident&&drafts)||!serial);});
            if(tail)r.capture(r.tail,[&]{r.prefill(16,false,(resident&&drafts)||!serial);});
            if(graph)capture_decode(r);
        });
        std::ofstream trace;
        if(const char* path=getenv("GLIMMER_AUDIT")){
            require(mesh.nr==1&&!serial,"draft audit needs a single draft rank");
            trace.exceptions(std::ios::badbit|std::ios::failbit);
            trace.open(std::filesystem::path(path)/(std::filesystem::path(test.path).stem().string()+".bin"),std::ios::binary);
        }
        auto capture_taps=[&]{
            if(trace.is_open()){
                sync();
                dump(trace,ranks.front()->w.taps,5*16*H);
            }
        };
        double begin=now();
        if(mesh.nr>1)cerr<<"captured; prefill "<<chunks<<" full chunks + "<<last<<" rows\n";
        // All supported widths divide the draft window. Copy each
        // complete window before the next chunk can wrap over it.
        int saved=cached;
        auto snapshot=[&](int end){
            // Synchronize all ranks before any blocking host copy.
            sync();
            each([&](Rank& r){r.transfer(saved,end,false);});
            saved=end;
        };
        for(int i=0;i<chunks+tail;i++){
            int need=cached+std::min(i+1,chunks)*batch+std::max(0,i+1-chunks)*16;
            if(grow&&need>reach){
                reach=level(need);
                sync();
                each([&](Rank& r){capture_prompt(r,i);});
            }
            each([&](Rank& r){CU((i<early?r.early:i<chunks?r.pre:r.tail)->replay(r.stream));});
            capture_taps();
            int end=cached+std::min(i+1,chunks)*batch+std::max(0,i+1-chunks)*16;
            if(resident&&end-saved==d::W)snapshot(end);
            if(i==0||i%8==7){sync();if(!i)mesh.verify();}
        }
        sync();
        if(grow)each([&](Rank& r){
            r.cfg.bucket=live;
            r.engine=std::make_unique<t::Engine>(r.cfg,r.w,r);
        });
        each([&](Rank& r){
            r.profiling=!r.id&&env("GLIMMER_PP_PROFILE",0);
            r.mark("verify");r.prefill(last+pad,true,(resident&&drafts)||!serial,pad);
            // Short tails normally enter the draft ring only in the next
            // proposal. Materialize them even for a one-token response.
            if(resident&&drafts&&last+pad<=16)
                CU(d::append(r.model,r.ops,r.state,r.w.taps,r.cache,r.buf,r.stream));
            r.mark("end");
            if(r.profiling){r.sync();r.stages();r.clear_trace();}
            r.profiling=false;
        });
        sync();
        capture_taps();
        if(mesh.nr>1)cerr<<"prefill complete\n";
        if(resident){
            snapshot(p);
            previous=test.ids;
            previous_image=std::move(options->image);
        }
        int first=ranks[0]->anchor();
        each([&](Rank& r){require(r.anchor()==first,"TP anchor disagreement");});
        mesh.verify();
        double started=now();
        std::string path;
        if(const char *dir=ranks[0]->save){
            path=(std::filesystem::path(dir)/std::filesystem::path(test.path).stem()).string()
                 +"."+test.topology+"."+test.precision+"."+test.wire;
            if(test.width)path+="."+std::to_string(test.width)+test.pp_method+std::to_string(test.pp_tile);
            std::ofstream f(path+".f32",std::ios::binary);
            require(f.good(),"prefill save directory");
            for(auto& a:ranks){
                a->use();
                int width=V/a->n;
                dump(f,a->logits+(std::min(16,last)-1)*width,width);
            }
            f.close();require(f.good(),"prefill output");
        }
        vector<float> scores;
        auto select=[&](int row,int greedy_id){
            if(!sampling&&!(audit&&scores.empty()))return greedy_id;
            scores.resize(V);
            each([&](Rank& r){
                int width=V/r.n;
                CU(cudaMemcpy(scores.data()+r.id*width,r.logits+row*width,
                              width*sizeof(float),cudaMemcpyDeviceToHost));
            });
            if(env("GLIMMER_SDUMP",0)){
                static std::ofstream f("/tmp/glimmer_serial_rows.bin",std::ios::binary|std::ios::app);
                f.write(reinterpret_cast<char*>(scores.data()),V*sizeof(float));f.flush();
            }
            if(audit&&!sampling){
                std::ofstream f(audit,std::ios::binary|std::ios::app);
                f.write(reinterpret_cast<char*>(scores.data()),V*sizeof(float));
                require(f.good(),"logit output");
            }
            if(!sampling)return greedy_id;
            int selected=options->sample(scores);
            each([&](Rank& r){
                CU(cudaMemcpyAsync(&r.state->anchor,&selected,sizeof(int),cudaMemcpyHostToDevice,r.stream));
                r.sync();
            });
            return selected;
        };
        auto emit=[&](const int* data,int count){
            if(!resident||!options->stream)return true;
            cout<<"{\"delta\":[";
            for(int i=0;i<count;i++)cout<<(i?",":"")<<data[i];
            cout<<"]}"<<std::endl;
            if(!options->feedback)return true;
            string reply;
            return std::getline(std::cin,reply)&&reply=="next";
        };
        first=select(std::min(16,last)-1,first);
        vector<int> ids{first};int rounds=0;
        bool proceed=emit(&first,1);
        if(sdraft){
            // [SAMPLED-DRAFT] Exact speculative sampling loop. The graph drafts
            // and runs the 16-row window verify (full logits kept); the host
            // applies the accept/residual math with the same filter chain as
            // Options::sample, then commit_sampled does the bookkeeping.
            require(ranks.size()==1&&ranks[0]->n==1,"sampled drafting needs one full-vocab GPU");
            Rank& r0=*ranks[0];
            d::DraftDecision* ddec;CU(cudaMalloc(&ddec,sizeof(d::DraftDecision)));
            std::vector<float> row(V);
            std::vector<d::Candidate> cands(15*16);
            float q[15*16];int drafts[16];
            unsigned char watch[6*64]{}; // [WATCH] host copy of the mirror checkpoints
            auto better=[&](int a,int b){return row[a]==row[b]?a<b:row[a]>row[b];};
            while(proceed&&int(ids.size())<test.tokens&&ids.back()!=200001&&ids.back()!=200008){
                int need=p+int(ids.size())-1+16;
                if(need>live){
                    live=bucket(need);
                    require(live>=need,"decode capacity");
                    each(capture_decode);
                }
                float u[15];
                for(auto& x:u)x=(float)std::uniform_real_distribution<double>(0.0,1.0)(options->rng);
                int one=1;
                CU(cudaMemcpyAsync(r0.buf->u,u,sizeof(u),cudaMemcpyHostToDevice,r0.stream));
                CU(cudaMemcpyAsync(&r0.buf->q_rows,&one,sizeof(int),cudaMemcpyHostToDevice,r0.stream));
                if(graph)CU(r0.decode->replay(r0.stream));else r0.round(false);
                sync();
                // [SAMPLED-DRAFT] Read the walk-time snapshot instead of the live
                // buf fields: the candidate pool is clobbered by later graph work
                // before the host reads it (ids/qd happen to survive; the pool
                // does not). The mirror is written by draft16 each round.
                static d::WalkMirror wsnap;
                if(env("GLIMMER_HEADDUMP",0)){
                    d::watch_mirror(3,r0.stream); // [WATCH] post-graph, pre-read
                    CU(d::watch_snapshot(watch,r0.stream));
                }
                CU(d::walk_pool_snapshot(&wsnap,r0.stream));
                CU(cudaStreamSynchronize(r0.stream));
                memcpy(drafts,wsnap.ids,sizeof(drafts));
                // sizeof(cands) is the vector object (24B), not the data — copy
                // the full 240-Candidate pool (the "3 valid + zeros" ghost).
                memcpy(cands.data(),wsnap.c,cands.size()*sizeof(d::Candidate));
                memcpy(q,wsnap.qd,sizeof(q));
                if(env("GLIMMER_HEADDUMP",0)){
                    int* Wv=(int*)watch;
                    fprintf(stderr,"[WATCH] ep=%u st=%u | pt0 pool=%d,%d,%d,%d,%d,%d,%d,%d ch=%d,%d,%d | pt1 pool=%d,%d,%d,%d,%d,%d,%d,%d ch=%d,%d,%d | pt2 pool=%d,%d,%d,%d,%d,%d,%d,%d | pt3 pool=%d,%d,%d,%d,%d,%d,%d,%d ch=%d,%d,%d\n",
                        wsnap.epoch,wsnap.stage,
                        Wv[0],Wv[1],Wv[2],Wv[3],Wv[4],Wv[5],Wv[6],Wv[7], Wv[8],Wv[9],Wv[10],
                        Wv[16],Wv[17],Wv[18],Wv[19],Wv[20],Wv[21],Wv[22],Wv[23], Wv[24],Wv[25],Wv[26],
                        Wv[32],Wv[33],Wv[34],Wv[35],Wv[36],Wv[37],Wv[38],Wv[39],
                        Wv[48],Wv[49],Wv[50],Wv[51],Wv[52],Wv[53],Wv[54],Wv[55], Wv[56],Wv[57],Wv[58]);
                }
                if(env("GLIMMER_HEADDUMP",0)){
                    static std::ofstream f("/tmp/glimmer_head_cands.bin",std::ios::binary|std::ios::app);
                    d::Candidate hc[15*16];
                    CU(d::head_cands_snapshot(hc,r0.stream));
                    CU(cudaStreamSynchronize(r0.stream));
                    f.write(reinterpret_cast<char*>(hc),sizeof(hc));f.flush();
                    fprintf(stderr,"[HEADDUMP] epoch=%u stage=%u walk-c0..3=%d,%d,%d,%d head-c0..3=%d,%d,%d,%d\n",
                            wsnap.epoch,wsnap.stage,
                            wsnap.c[0].id,wsnap.c[1].id,wsnap.c[2].id,wsnap.c[3].id,
                            hc[0].id,hc[1].id,hc[2].id,hc[3].id);
                }
                if(env("GLIMMER_SDUMP2",0)){
                    static std::ofstream f("/tmp/glimmer_sdraft_meta.bin",std::ios::binary|std::ios::app);
                    f.write(reinterpret_cast<char*>(drafts),sizeof(drafts));
                    f.write(reinterpret_cast<char*>(q),sizeof(q));
                    f.write(reinterpret_cast<char*>(cands.data()),int(sizeof(d::Candidate)*15*16));f.flush();
                }
                if(env("GLIMMER_SDUMP3",0)){
                    // post-verify live Scratch, for the walk-time vs now diff
                    static std::vector<unsigned char> live(sizeof(d::Scratch));
                    CU(cudaMemcpy(live.data(),r0.buf,sizeof(d::Scratch),cudaMemcpyDeviceToHost));
                    CU(cudaStreamSynchronize(r0.stream));
                    static std::ofstream g("/tmp/glimmer_post_full.bin",std::ios::binary|std::ios::app);
                    g.write(reinterpret_cast<char*>(live.data()),int(sizeof(d::Scratch)));g.flush();
                }
                if(env("GLIMMER_SDUMP5",0)){
                    static std::vector<unsigned char> probes(1024*32);
                    CU(d::probe_snapshot(probes.data(),r0.stream));
                    CU(cudaStreamSynchronize(r0.stream));
                    static std::ofstream f("/tmp/glimmer_probe.bin",std::ios::binary|std::ios::app);
                    f.write(reinterpret_cast<char*>(probes.data()),int(probes.size()));f.flush();
                }
                if(env("GLIMMER_SDUMP3",0)){
                    // walk-time snapshot (capture-safe mirror written by generate())
                    static unsigned char snap[sizeof(d::WalkMirror)];
                    CU(d::walk_pool_snapshot(snap,r0.stream));
                    static std::vector<unsigned char> full(1<<22);
                    CU(d::full_scratch_snapshot(full.data(),r0.stream));
                    CU(cudaStreamSynchronize(r0.stream));
                    static std::ofstream f("/tmp/glimmer_pre.bin",std::ios::binary|std::ios::app);
                    f.write(reinterpret_cast<char*>(snap),sizeof(snap));
                    f.write(reinterpret_cast<char*>(full.data()),int(sizeof(d::Scratch)));f.flush();
                }
                d::DraftDecision dec{};dec.count=0;
                bool stop=false;
                for(int j=0;j<15&&int(ids.size())+dec.count<test.tokens;j++){
                    CU(cudaMemcpy(row.data(),r0.logits+(size_t)j*V,V*sizeof(float),cudaMemcpyDeviceToHost));
                    if(env("GLIMMER_SDUMP2",0)){
                        static std::ofstream f("/tmp/glimmer_sdraft_rows.bin",std::ios::binary|std::ios::app);
                        f.write(reinterpret_cast<char*>(row.data()),V*sizeof(float));f.flush();
                    }
                    // [PARITY] The window head emits RAW logits and the serial
                    // sampler feeds the SAME raw rows to Options::sample — no
                    // softcap anywhere on the sampling path. The old host cap
                    // (20*tanh) compressed p and biased every accept decision.
                    int d=drafts[j+1];
                    // Serial-exact support: replicate Options::sample — top_k,
                    // min_p, descending sort, boundary = first cdf >= total*top_p
                    // included with FULL mass, normalized by its cdf value.
                    std::vector<int> sur(V);std::iota(sur.begin(),sur.end(),0);
                    int tk=options->top_k;
                    if(tk>0&&size_t(tk)<sur.size()){
                        std::nth_element(sur.begin(),sur.begin()+tk,sur.end(),better);
                        sur.resize(tk);
                    }
                    double peak=row[*std::min_element(sur.begin(),sur.end(),better)];
                    if(options->min_p>0){
                        double cutoff=peak+options->temperature*std::log(options->min_p);
                        sur.erase(std::remove_if(sur.begin(),sur.end(),
                            [&](int i){return row[i]<cutoff;}),sur.end());
                    }
                    if(options->top_p<1)std::sort(sur.begin(),sur.end(),better);
                    std::vector<double> wts;wts.reserve(sur.size());
                    double total=0;
                    for(int i:sur){total+=std::exp((row[i]-peak)/options->temperature);wts.push_back(total);}
                    if(sur.empty()||options->temperature<=0){
                        // Greedy (temp 0): accept the drafted token iff it is the
                        // argmax of the filtered row; otherwise emit the argmax.
                        int am=sur.empty()?d:*std::max_element(sur.begin(),sur.end(),
                            [&](int a,int b){return row[a]==row[b]?a<b:row[a]<row[b];});
                        int pick=row[d]>=row[am]?d:am;
                        dec.emitted[dec.count++]=pick;
                        if(pick==200001||pick==200008)stop=true;
                        if(pick==d)continue;   // chain stays valid, keep accepting
                        break;
                    }
                    int bidx=int(std::lower_bound(wts.begin(),wts.end(),total*options->top_p)-wts.begin());
                    if(size_t(bidx)>=sur.size())bidx=int(sur.size())-1;
                    double Z=wts[bidx];
                    auto p_at=[&](int idx)->double{
                        if(idx<0||idx>bidx)return 0.0;
                        return (wts[idx]-(idx?wts[idx-1]:0.0))/Z;
                    };
                    // effective probability of the drafted token under the serial support
                    double pd=0;int di=-1;
                    for(size_t i=0;i<sur.size();i++)if(sur[i]==d){di=(int)i;break;}
                    pd=di>=0?p_at(di):0.0;
                    double qd=0;
                    for(int i=0;i<16;i++)if(cands[j*16+i].id==d)qd=q[j*16+i];
                    double u1=std::uniform_real_distribution<double>(0.0,1.0)(options->rng);
                    if(u1<std::min(1.0,pd/std::max(qd,1e-300))){
                        dec.emitted[dec.count++]=d;
                        if(d==200001||d==200008){stop=true;break;}
                        continue;
                    }
                    // residual (p − q)+ restricted to the serial support
                    std::vector<int> rsur;std::vector<double> rw;
                    double rtot=0;
                    for(int idx=0;idx<=bidx&&idx<int(sur.size());idx++){
                        double qq=0;int t=sur[idx];
                        for(int k=0;k<16;k++)if(cands[j*16+k].id==t)qq=q[j*16+k];
                        double rr=p_at(idx)-qq;if(rr>0){rsur.push_back(t);rw.push_back(rr);rtot+=rr;}
                    }
                    if(rsur.empty()){
                        // (p−q)+ empty ⇒ P(reject)=0 in exact arithmetic; this
                        // only happens through float rounding. Re-accept the
                        // drafted token (exact fallback) so the round keeps its
                        // commit+publish bookkeeping (a dec.count==0 exit leaks
                        // the target's 16 pending KV rows -> commit state
                        // mismatch at validate).
                        dec.emitted[dec.count++]=d;
                        if(d==200001||d==200008)stop=true;
                        continue;
                    }
                    double u2=std::uniform_real_distribution<double>(0.0,rtot)(options->rng);
                    double acc=0;int pick=rsur.back();
                    for(size_t i=0;i<rsur.size();i++){acc+=rw[i];if(u2<=acc){pick=rsur[i];break;}}
                    dec.emitted[dec.count++]=pick;
                    if(pick==200001||pick==200008)stop=true;
                    break;
                }
                if(dec.count==0)break;
                dec.stop=stop?1:0;
                CU(cudaMemcpyAsync(ddec,&dec,sizeof(dec),cudaMemcpyHostToDevice,r0.stream));
                d::commit_sampled(r0.state,ddec,r0.out,r0.stream);
                CU(Rank::publish(&r0,r0.state,r0.stream));
                CU(cudaMemcpyAsync(r0.host,r0.out,sizeof(*r0.out),cudaMemcpyDeviceToHost,r0.stream));
                sync();
                auto& a=*r0.host;
                ids.insert(ids.end(),a.emitted_ids,a.emitted_ids+a.count);
                proceed=emit(a.emitted_ids,a.count);
                ++rounds;if(a.stop_flag)break;
            }
            CU(cudaFree(ddec));
        }
        while(!sdraft&&proceed&&int(ids.size())<test.tokens&&ids.back()!=200001&&ids.back()!=200008){
            int need=p+int(ids.size())-1+(serial?1:16);
            if(need>live){
                live=bucket(need);
                require(live>=need,"decode capacity");
                each(capture_decode);
            }
            each([&](Rank& r){if(graph)CU(r.decode->replay(r.stream));else r.round(false);});
            sync();
            if(env("GLIMMER_SDUMP2",0)&&!serial){
                // [SAMPLED-DRAFT] greedy-drafted rounds: mirror of the pool the
                // walk consumed (same snapshot the sdraft verifier uses).
                static std::ofstream f("/tmp/glimmer_greedy_mirror.bin",std::ios::binary|std::ios::app);
                unsigned char snap[sizeof(d::WalkMirror)];
                CU(d::walk_pool_snapshot(snap,ranks[0]->stream));
                CU(cudaStreamSynchronize(ranks[0]->stream));
                f.write(reinterpret_cast<char*>(snap),sizeof(snap));f.flush();
            }
            if(!rounds&&!path.empty()&&!serial&&!env("GLIMMER_PP_NO_KV",0)){
                for(auto& r:ranks){
                    r->use();
                    std::ofstream f(path+"."+std::to_string(r->id)+".kv",std::ios::binary);
                    dump(f,r->cache,5);
                    f.close();require(f.good(),"draft KV output");
                }
            }
            if(!rounds&&trace.is_open()){
                auto &r=*ranks[0];
                dump(trace,r.cache,5);
                dump(trace,r.buf,1);
                trace.close();
            }
            if(!ranks[0]->trace.empty())ranks[0]->stages();
            auto& a=*ranks[0]->host;
            for(auto& r:ranks){
                auto& b=*r->host;
                require(a.count>0&&a.count<=16&&a.count==b.count&&a.pos==b.pos&&
                       std::equal(a.emitted_ids,a.emitted_ids+a.count,b.emitted_ids),"TP result mismatch");
            }
            if(sampling)a.emitted_ids[0]=select(0,a.emitted_ids[0]);
            ids.insert(ids.end(),a.emitted_ids,a.emitted_ids+a.count);
            proceed=emit(a.emitted_ids,a.count);
            ++rounds;if(!sampling&&a.stop_flag)break;
        }
        double end=now();
        each([&](Rank& r){r.validate(p+ids.size()-1);});mesh.verify();
        if(directed){
            require(int(ids.size())==test.tokens&&std::equal(ids.begin(),ids.end(),test.ids.begin()+p),
                    "wrong teacher continuation");
            cout<<"acceptance-only "<<test.path<<" steps="<<rounds<<" n="<<ids.size()
                <<" tau="<<double(ids.size()-1)/rounds<<std::endl;
            return;
        }
        double sec=end-started;
        cout<<"{\"tp\":\""<<test.topology<<"\",\"mode\":\""<<test.mode<<"\",\"precision\":\""<<test.precision
            <<"\",\"wire\":\""<<test.wire<<"\",\"prompt\":\""<<std::filesystem::path(test.path).filename().string()
            <<"\",\"n\":"<<p<<",\"cached_tokens\":"<<cached<<",\"draft_tp\":"<<ranks[0]->dp<<",\"prefill\":"<<batch<<",\"pp_s\":"<<(started-begin)<<",\"setup_s\":"<<(begin-origin)<<",\"wall_s\":"<<(end-origin)<<",\"seconds\":"<<sec
            <<",\"tok_s\":"<<(sec>0?(ids.size()-1)/sec:0)<<",\"rounds\":"<<rounds<<",\"tau\":"<<double(ids.size()-1)/std::max(rounds,1)
            <<",\"ms\":"<<sec*1000/std::max(rounds,1)<<",\"ids\":[";
        for(size_t i=0;i<ids.size();++i)cout<<(i?",":"")<<ids[i];
        cout<<"]}"<<std::endl;
    }
};
}
#ifdef GLIMMER_GGUF
// Pick the best global KV and prefill width that keep the process below
// 96% of the budget. The constant is the CUDA context, kernels and graphs as
// nvidia-smi counts them.
void fit_memory(const Weights& wt,const Weights& dr,int devices,int capacity,const vector<Case>& tests,double budget){
    for(auto& t:tests)devices=std::max(devices,t.topology=="hybrid"?4:std::stoi(t.topology));
    if(!budget){
        // --kv-type auto without a budget: what is free now on GPU 0.
        size_t available,total;
        CU(cudaMemGetInfo(&available,&total));
        budget=available/1048576.;
    }
    const double usable=budget*.96;
    double weights=0;
    for(auto* w:{&wt,&dr}){
        for(auto& [name,m]:w->matrices())if(m.ggml!=30)weights+=double(m.n)*(m.k/256)*m.bytes256;
        for(auto& [name,t]:w->views())weights+=double(t.bytes)*devices;
    }
    const bool draft=!dr.matrices().empty(),forced=getenv("GLIMMER_KV")&&string(getenv("GLIMMER_KV"))!="auto";
    auto need=[&](bool wide,int batch){
        double kv=double(capacity)*(wide?6968:5512)+39.*t::ring8*536;
        double rows=double(batch)*(2.*(2*H+3*I+2*4096+2*256+5*H)+(draft?10.*H:0)+(devices>1?8.*H:0));
        double fixed=(24+48+16+14)*1048576.+(draft?48.*1048576:0);
        return ((weights+kv)/devices+rows+fixed)/1048576+(draft?755:685);
    };
    for(int batch:{512,256,128})for(bool wide:{true,false}){
        if(forced&&wide!=(string(getenv("GLIMMER_KV"))=="int8"))continue;
        if(need(wide,batch)>usable)continue;
        setenv("GLIMMER_KV",wide?"int8":"q4",1);
        setenv("GLIMMER_PREFILL",std::to_string(batch).c_str(),0);
        cerr<<"vram budget "<<int(budget)<<" MiB: context "<<capacity<<", global KV "<<(wide?"int8":"q4")
            <<", prefill "<<batch<<", estimated "<<int(need(wide,batch))<<" MiB\n";
        return;
    }
    throw std::runtime_error("needs about "+std::to_string(int(need(false,128)))+" MiB per GPU for context "+
                             std::to_string(capacity)+", lower --max-ctx or use a smaller quantization");
}
#endif
int main(int argc,char** argv){
    try{
        auto setting=[](const char* name,const char* fallback){
            return string(getenv(name)?getenv(name):fallback);
        };
        string path=setting("GLIMMER_CVEC",""),scale=setting("GLIMMER_CVEC_SCALE","1.0");
        string layers=setting("GLIMMER_CVEC_LAYERS","1:51");
        string gguf_path,draft_path;
        bool serve=false,no_draft=false;
        double budget=0; // MiB for the whole process on each GPU
        int devices=1,capacity=12288;
        int pos=1;
        for(int i=1;i<argc;i++){
            string key=argv[i];
            if(key=="--serve-stdio")serve=true;
#ifdef GLIMMER_GGUF
            else if(key=="--gguf"||key=="--draft-gguf"){
                require(++i<argc&&std::filesystem::path(argv[i]).extension()==".gguf","expected .gguf path");
                (key=="--gguf"?gguf_path:draft_path)=argv[i];
            }else if(key=="--no-draft")no_draft=true;
            else if(key=="--kv-type"){
                require(++i<argc,"missing --kv-type value");
                string kind=argv[i];
                require(kind=="q4"||kind=="int8"||kind=="auto","--kv-type is q4, int8 or auto");
                setenv("GLIMMER_KV",kind.c_str(),1);
            }else if(key=="--vram-budget"){
                require(++i<argc,"missing --vram-budget value");
                size_t used=0;
                budget=std::stod(argv[i],&used);
                string unit=argv[i]+used;
                require(budget>0&&(unit=="G"||unit=="M"),"--vram-budget takes a size such as 12G or 11800M");
                if(unit=="G")budget*=1024;
            }else if(key=="--gpu-embed")setenv("GLIMMER_GPU_EMBED","1",1);
#endif
            else if(key=="--gpus"||key=="--capacity"||key=="--max-context"||key=="--max-ctx"){
                require(++i<argc,"missing "+key+" value");
                size_t used=0;
                int value=std::stoi(argv[i],&used);
                require(used==strlen(argv[i]),"invalid "+key);
                (key=="--gpus"?devices:capacity)=value;
            }else if(key=="--cvec"||key=="--cvec-scale"||key=="--cvec-layers"){
                require(++i<argc && *argv[i],"missing "+key+" value");
                (key=="--cvec"?path:key=="--cvec-scale"?scale:layers)=argv[i];
            }else argv[pos++]=argv[i];
        }
        argc=pos;
        control.load(path,scale,layers);
        if(serve?argc!=2:(argc!=3&&argc!=8)){
            cerr<<"glimmer_runner MODEL_ROOT PLAN.txt | MODEL_ROOT 1|2|4|hybrid serial|graph|eager a8|mix|qad|a16 fp32|bf16 TOKENS IDS.json\n"
                <<"glimmer_runner MODEL_ROOT --serve-stdio [--gpus 1|2|4] [--capacity N]\n"
                <<"GGUF: --gguf FILE [--draft-gguf FILE | --no-draft] [--max-ctx N] [--kv-type q4|int8|auto] [--vram-budget 12G]\n"
                <<"Options: [--cvec FILE.gguf] [--cvec-scale S] [--cvec-layers FIRST:LAST]\n";
            return 2;
        }
        vector<Case> tests;int cap=32;
        if(serve){
            require(devices==1||devices==2||devices==4,"invalid device count");
            require(capacity>=32&&capacity<=262144,
                    "capacity must be in [32,262144]; TP1 global KV uses 4160 bytes/token");
            require(!getenv("GLIMMER_TEACHER")&&!getenv("GLIMMER_AUDIT")&&!getenv("GLIMMER_PP_SAVE")
                    &&!env("GLIMMER_REPLAY_ACCEPTANCE",0),"disable diagnostics for stdio");
            if(devices>1)setenv("GLIMMER_DRAFT_TP","2",0);
        }else if(argc==3){
            std::ifstream f(argv[2]);string line;
            while(std::getline(f,line)){
                if(line.empty()||line[0]=='#')continue;
                Case row;std::istringstream ss(line);
                require(bool(ss>>row.topology>>row.mode>>row.precision>>row.wire>>row.tokens>>row.path),"bad plan row");
                // Optional per-case width, method and tile for same-session A/B sweeps.
                if(ss>>row.width)ss>>row.pp_method>>row.pp_tile;
                tests.push_back(row);
            }
        }else tests.push_back({argv[2],argv[3],argv[4],argv[5],argv[7],std::stoi(argv[6])});
        require(serve||!tests.empty(),"no tests");
        for(auto& t:tests){t.load();cap=std::max(cap,int(t.ids.size())+t.tokens+16);}
        double started=now();
        bool need_draft=(serve&&!no_draft)||std::any_of(tests.begin(),tests.end(),[](const Case& t){
            return t.mode!="serial"&&!getenv("GLIMMER_TEACHER");
        });
        Weights wt(gguf_path.empty()?string(argv[1])+"/packed-int4":gguf_path,false);
        Weights dr=need_draft?Weights(draft_path.empty()?string(argv[1])+"/packed-int4-assistant":draft_path,true):Weights{};
        if(!gguf_path.empty())for(auto& t:tests)t.precision="a16";
        cerr<<"verified weights in "<<now()-started<<" s\n";
#ifdef GLIMMER_GGUF
        if(budget>0||(getenv("GLIMMER_KV")&&string(getenv("GLIMMER_KV"))=="auto"))
            fit_memory(wt,dr,serve?devices:0,serve?capacity:cap,tests,budget);
#endif
        if(serve){
            Session session(devices,false,wt,dr,capacity);
            cout<<"{\"ready\":true,\"capacity\":"<<capacity<<"}"<<std::endl;
            string line;
            while(std::getline(std::cin,line)){
                if(line=="QUIT")break;
                Case request{std::to_string(devices),"graph",!gguf_path.empty()?"a16":devices==1?"a8":"mix",
                             devices==1?"fp32":"bf16","stdio",0};
                Options options;
                if(!parse_request(line,capacity,V,request.ids,request.tokens,&options)){
                    cout<<"{\"error\":\"invalid ids, output budget, capacity or sampling options\"}"<<std::endl;
                    continue;
                }
                if(options.image_rows){
                    // Acknowledge only validated requests before reading binary
                    // data so rejected requests cannot desynchronize the pipe.
                    options.image.resize(size_t(options.image_rows)*H);
                    size_t bytes=options.image.size()*2;
                    cout<<"{\"image_bytes\":"<<bytes<<"}"<<std::endl;
                    if(!std::cin.read(reinterpret_cast<char*>(options.image.data()),bytes))break;
                }
                // [SAMPLED-DRAFT] temperature>0 keeps the drafted window; the
                // host verifies exactly. GLIMMER_NO_SAMPLED_DRAFT=1 restores the
                // old serial behavior; TP and top_k-less requests fall back in
                // Session::run.
                if(no_draft||(options.temperature>0&&getenv("GLIMMER_NO_SAMPLED_DRAFT")))request.mode="serial";
                session.run(request,&options);
            }
            return 0;
        }
        string prev;std::unique_ptr<Session> active;
        for(auto& t:tests){
            if(prev!=t.topology){
                active.reset();double load=now();
                bool hybrid=t.topology=="hybrid";
                active=std::make_unique<Session>(hybrid?4:std::stoi(t.topology),hybrid,wt,dr,cap);
                cerr<<"load "<<now()-load<<" s\n";prev=t.topology;
            }
            if(env("GLIMMER_PP_BENCH",0)){bench_wide(*active->ranks[0]);return 0;}
            active->run(t);
        }
        return 0;
    }catch(const std::exception& e){cerr<<"FAIL "<<e.what()<<"\n";return 1;}
}
