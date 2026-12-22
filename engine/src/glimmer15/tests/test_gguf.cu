#include "glimmer/kernels/gguf.cuh"
#include "glimmer/weights/gguf_tile.hpp"
#include "glimmer/tp/norm_exchange.hpp"
#include <ggml.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <memory>
#include <random>
#include <stdexcept>
#include <vector>

using namespace glimmer;
using namespace glimmer::linear;
static void check(cudaError_t e){
    if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));
}
// Every launch must return the same bits for a row, whatever the number of
// input rows, the split of the columns and the matrices that share it.
struct Same {
    std::vector<float> first;
    std::vector<char> known;
    explicit Same(size_t n):first(n),known(n){}
    void operator()(size_t i,float x){
        if(!known[i]){known[i]=1;first[i]=x;}
        else if(memcmp(&first[i],&x,4))throw std::runtime_error("result depends on the launch");
    }
};
// Rows that end inside the last group of the narrow kernels, as in a quarter
// of the head, and enough columns to split K. Guard the end of the output.
static double tall(gguf::Compute& compute,int id,std::mt19937& rng){
    constexpr int N=304,K=54*256,M=16,guard=64;
    auto tr=ggml_get_type_traits(ggml_type(id));
    int step=int(tr->blck_size),bytes=int(tr->type_size);
    std::vector<uint8_t> buf(size_t(N)*K/step*bytes),tiles(buf.size());
    std::vector<float> ref(size_t(N)*K),got(M*N+guard);
    for(size_t r=0;r<ref.size();r+=step){
        auto block=buf.data()+r/step*bytes;
        do{
            for(int j=0;j<bytes;j++)block[j]=rng();
            tr->to_float(block,ref.data()+r,step);
        }while(!std::all_of(ref.begin()+r,ref.begin()+r+step,
                   [](float f){return std::isfinite(f)&&fabsf(f)<32.f;}));
    }
    gguf::pack_tiles(id,buf.data(),size_t(K)/step*bytes,N,K/256,nullptr,tiles.data());
    std::vector<bf> input(M*K);
    for(int i=0;i<M*K;i++)input[i]=bf(ldexpf(i%256?int(rng()%255)-127:127,-7));
    constexpr size_t scratch=32<<20;
    uint8_t* codes;bf* x;float *out,*tmp,*norm;
    check(cudaMalloc(&norm,N*4));check(cudaMalloc(&codes,tiles.size()));check(cudaMalloc(&x,M*K*2));
    check(cudaMalloc(&out,got.size()*4));check(cudaMalloc(&tmp,scratch));
    check(cudaMemcpy(codes,tiles.data(),tiles.size(),cudaMemcpyHostToDevice));
    check(cudaMemcpy(x,input.data(),M*K*2,cudaMemcpyHostToDevice));
    double err=0;
    compute.measure({{N,K,0,id},codes,nullptr},norm,nullptr);
    Same same(M*N);
    for(int m:{1,2,15,16}){
        check(cudaMemset(out,0,got.size()*4));
        Job j;j.x=x;j.m=m;j.out=out;j.w[0]={{N,K,0,id},codes,nullptr,norm};
        compute.run(j,tmp,scratch,nullptr,nullptr);
        check(cudaMemcpy(got.data(),out,got.size()*4,cudaMemcpyDeviceToHost));
        for(int i=m*N;i<m*N+guard;i++)if(got[i])throw std::runtime_error("write past the last row");
        for(int i=0;i<m*N;i++)same(i,got[i]);
        #pragma omp parallel for reduction(max:err)
        for(int i=0;i<m*N;i++){
            double dot=0,xx=0,ww=0;
            for(int k=0;k<K;k++){
                double v=float(input[i/N*K+k]),w=ref[size_t(i%N)*K+k];
                dot+=v*w;xx+=v*v;ww+=w*w;
            }
            err=std::max(err,std::isfinite(got[i])?std::abs(got[i]-dot)/std::sqrt(xx*ww):1e9);
        }
    }
    cudaFree(codes);cudaFree(x);cudaFree(out);cudaFree(tmp);cudaFree(norm);
    return err;
}
// Four ranks on the visible devices, which they share if there are fewer.
struct Four {
    static constexpr int H=6656,rows=128;
    comm::Group group;
    int dev[4];
    cudaStream_t stream[4];
    Four(){
        int count;check(cudaGetDeviceCount(&count));
        bool peer=true;
        for(int r=0;r<4;r++){
            dev[r]=r%count;
            int ok=1;
            if(dev[r])check(cudaDeviceCanAccessPeer(&ok,0,dev[r]));
            peer&=ok!=0;
        }
        if(!group.init({dev[0],dev[1],dev[2],dev[3]},peer,true))throw std::runtime_error("four ranks");
        for(int r=0;r<4;r++){check(cudaSetDevice(dev[r]));check(cudaStreamCreate(stream+r));}
        std::printf("tp4 on %d device(s), %s\n",std::min(count,4),group.direct()?"peer to peer":"host memory");
    }
    ~Four(){for(int r=0;r<4;r++){cudaSetDevice(dev[r]);cudaStreamDestroy(stream[r]);}cudaSetDevice(0);}
    template<class T> T* room(int r,size_t n){T* p;check(cudaSetDevice(dev[r]));check(cudaMalloc(&p,n*sizeof(T)));return p;}
    template<class F> void each(F f){for(int r=0;r<4;r++){check(cudaSetDevice(dev[r]));f(r);}}
    void wait(){
        each([&](int r){check(cudaStreamSynchronize(stream[r]));});
        if(!group.healthy())throw std::runtime_error("tp4 exchange");
        check(cudaSetDevice(0));
    }
};
// Partial sums of four ranks. All ranks must hold the bits of the same tree.
static void allreduce(Four& t,std::mt19937& rng){
    constexpr int H=Four::H,most=Four::rows*H;
    std::normal_distribution<float> nd;
    std::vector<float> part[4];
    std::vector<bf> res(16*H),post(H),pre(H);
    for(auto& p:part){p.resize(most);for(auto& x:p)x=nd(rng)*3.f;}
    for(auto& x:res)x=bf(nd(rng));
    for(auto& x:post)x=bf(nd(rng)*.1f);
    for(auto& x:pre)x=bf(nd(rng)*.1f);
    float *in[4],*out[4];bf *r0[4],*x0[4],*b0[4],*c0[4];
    t.each([&](int r){
        in[r]=t.room<float>(r,most);out[r]=t.room<float>(r,most);
        r0[r]=t.room<bf>(r,16*H);x0[r]=t.room<bf>(r,16*H);b0[r]=t.room<bf>(r,H);c0[r]=t.room<bf>(r,H);
        check(cudaMemcpy(in[r],part[r].data(),most*4,cudaMemcpyHostToDevice));
        check(cudaMemcpy(b0[r],post.data(),H*2,cudaMemcpyHostToDevice));
        check(cudaMemcpy(c0[r],pre.data(),H*2,cudaMemcpyHostToDevice));
    });
    std::vector<float> got(most);
    // Three rounds use both banks of the exchange.
    for(int round=0;round<3;round++)for(int kind=0;kind<4;kind++){
        const bool wide=kind==3,wire=kind>0;
        const int n=(wide?Four::rows:kind==1?1:16)*H;
        t.each([&](int r){
            check(comm::sum(t.group[r],in[r],out[r],n,wire?comm::Wire::BF16:comm::Wire::FP32,wide,16,256,t.stream[r]));
        });
        t.wait();
        t.each([&](int r){
            check(cudaMemcpy(got.data(),out[r],size_t(n)*4,cudaMemcpyDeviceToHost));
            for(int i=0;i<n;i++){
                float a[4];
                for(int j=0;j<4;j++)a[j]=wire?float(bf(part[j][i])):part[j][i];
                float u=a[0]+a[1],v=a[2]+a[3];
                if(wire){u=float(bf(u));v=float(bf(v));}
                float want=wide?float(bf(u+v)):u+v;
                if(memcmp(&want,&got[i],4))throw std::runtime_error("tp4 sum");
            }
        });
    }
    // The sum fused with the norm against the norm of one GPU.
    check(cudaSetDevice(0));
    gguf::Compute compute(nullptr);
    std::vector<bf> branch(16*H),want[2],have(16*H);
    for(int i=0;i<16*H;i++){
        auto pair=[&](int j){return float(bf(float(bf(part[j][i]))+float(bf(part[j+1][i]))));};
        branch[i]=bf(pair(0)+pair(2));
    }
    bf *b,*y;char* tmp;
    check(cudaMalloc(&b,16*H*2));check(cudaMalloc(&y,16*H*2));check(cudaMalloc(&tmp,8<<20));
    check(cudaMemcpy(b,branch.data(),16*H*2,cudaMemcpyHostToDevice));
    check(cudaMemcpy(r0[0],res.data(),16*H*2,cudaMemcpyHostToDevice));
    compute.norm(16,r0[0],b,b0[0],c0[0],y,false,tmp,nullptr);
    for(auto& w:want)w.resize(16*H);
    check(cudaMemcpy(want[0].data(),r0[0],16*H*2,cudaMemcpyDeviceToHost));
    check(cudaMemcpy(want[1].data(),y,16*H*2,cudaMemcpyDeviceToHost));
    t.each([&](int r){check(cudaMemcpy(r0[r],res.data(),16*H*2,cudaMemcpyHostToDevice));});
    t.each([&](int r){check(comm::sum_norm(t.group[r],in[r],{r0[r],x0[r],b0[r],c0[r],{},false},t.stream[r]));});
    t.wait();
    t.each([&](int r){
        for(int k=0;k<2;k++){
            check(cudaMemcpy(have.data(),k?x0[r]:r0[r],16*H*2,cudaMemcpyDeviceToHost));
            if(memcmp(have.data(),want[k].data(),16*H*2))throw std::runtime_error("tp4 norm");
        }
        for(void* p:{(void*)in[r],(void*)out[r],(void*)r0[r],(void*)x0[r],(void*)b0[r],(void*)c0[r]})cudaFree(p);
    });
    check(cudaSetDevice(0));
    cudaFree(b);cudaFree(y);cudaFree(tmp);
    std::printf("tp4 allreduce and norm: same bits on all ranks\n");
}
// The LM head of 202048 rows as four shards of 50512, 16 rows short of a
// multiple of 64. Merged candidates must be the best ones of the whole head.
static void quarter_heads(Four& t,int id,std::mt19937& rng){
    constexpr int N=50512,K=512,M=16,guard=64;
    auto tr=ggml_get_type_traits(ggml_type(id));
    const int step=int(tr->blck_size),bytes=int(tr->type_size);
    const size_t size=size_t(N)*K/step*bytes;
    std::vector<float> ref(size_t(4)*N*K),all(size_t(4)*N*M),got(size_t(M)*N+guard);
    std::vector<bf> input(M*K);
    for(int i=0;i<M*K;i++)input[i]=bf(ldexpf(i%256?int(rng()%255)-127:127,-7));
    uint8_t* codes[4];bf* x[4];float *out[4],*norm[4],*tmp[4];Hit* hits[4];
    std::vector<std::unique_ptr<gguf::Compute>> compute(4);
    constexpr size_t scratch=32<<20;
    t.each([&](int r){
        std::vector<uint8_t> buf(size),tiles(size);
        float* rows=ref.data()+size_t(r)*N*K;
        for(size_t i=0;i<size_t(N)*K;i+=step){
            auto block=buf.data()+i/step*bytes;
            do{
                for(int j=0;j<bytes;j++)block[j]=rng();
                tr->to_float(block,rows+i,step);
            }while(!std::all_of(rows+i,rows+i+step,[](float f){return std::isfinite(f)&&fabsf(f)<32.f;}));
        }
        gguf::pack_tiles(id,buf.data(),size_t(K)/step*bytes,N,K/256,nullptr,tiles.data());
        codes[r]=t.room<uint8_t>(r,size);x[r]=t.room<bf>(r,M*K);out[r]=t.room<float>(r,got.size());
        norm[r]=t.room<float>(r,N);tmp[r]=reinterpret_cast<float*>(t.room<char>(r,scratch));hits[r]=t.room<Hit>(r,16*16);
        check(cudaMemcpy(codes[r],tiles.data(),size,cudaMemcpyHostToDevice));
        check(cudaMemcpy(x[r],input.data(),M*K*2,cudaMemcpyHostToDevice));
        compute[r]=std::make_unique<gguf::Compute>(nullptr);
        compute[r]->measure({{N,K,0,id},codes[r],nullptr},norm[r],nullptr);
        check(cudaDeviceSynchronize());
    });
    #pragma omp parallel for
    for(int n=0;n<4*N;n++)for(int m=0;m<M;m++){
        double dot=0;
        for(int k=0;k<K;k++)dot+=double(float(input[m*K+k]))*ref[size_t(n)*K+k];
        all[size_t(m)*4*N+n]=float(dot);
    }
    double err=0;
    for(int m:{16,15,1}){
        const int top=m==15?16:1;
        t.each([&](int r){check(cudaMemset(out[r],0,got.size()*4));check(cudaDeviceSynchronize());});
        // From here on the default stream would wait for the other ranks.
        t.each([&](int r){
            Job j;j.x=x[r];j.m=m;j.base_id=r*N;j.w[0]={{N,K,0,id},codes[r],nullptr,norm[r]};
            if(m>1){j.head=m==15?Head::draft16:Head::greedy;j.top=hits[r];}
            else j.out=out[r];
            compute[r]->run(j,tmp[r],scratch,out[r],t.stream[r]);
            if(m>1)comm::merge(t.group[r],reinterpret_cast<comm::Candidate*>(hits[r]),
                               reinterpret_cast<comm::Candidate*>(hits[r]),m==15,t.stream[r]);
        });
        t.wait();
        std::vector<Hit> best(16*16),mine(16*16);
        t.each([&](int r){
            check(cudaMemcpy(got.data(),out[r],got.size()*4,cudaMemcpyDeviceToHost));
            for(int i=m*N;i<m*N+guard;i++)if(got[i])throw std::runtime_error("write past the last row of the head");
            // Heads round and cap their logits in place.
            if(m==1)for(int n=0;n<N;n++)err=std::max(err,double(fabsf(got[n]-all[size_t(r)*N+n])));
            if(m==1)return;
            check(cudaMemcpy(mine.data(),hits[r],m*top*sizeof(Hit),cudaMemcpyDeviceToHost));
            if(!r)best=mine;
            else if(memcmp(best.data(),mine.data(),m*top*sizeof(Hit)))throw std::runtime_error("ranks disagree on the best tokens");
        });
        if(m>1)for(int a=0;a<m;a++){
            std::vector<float> row(all.begin()+size_t(a)*4*N,all.begin()+size_t(a+1)*4*N);
            auto sorted=row;
            std::partial_sort(sorted.begin(),sorted.begin()+top,sorted.end(),std::greater<float>());
            for(int k=0;k<top;k++){
                int n=best[a*top+k].id;
                // Scores are compared after rounding to BF16.
                if(n<0||n>=4*N||row[n]<sorted[k]-fabsf(sorted[k])/64-1e-3f)throw std::runtime_error("best token of the head");
                for(int q=0;q<k;q++)if(best[a*top+q].id==n)throw std::runtime_error("repeated token");
            }
        }
    }
    double scale=0;
    for(int n=0;n<4*N;n++)scale=std::max(scale,double(fabsf(all[n])));
    t.each([&](int r){for(void* p:{(void*)codes[r],(void*)x[r],(void*)out[r],(void*)norm[r],(void*)tmp[r],(void*)hits[r]})cudaFree(p);compute[r].reset();});
    check(cudaSetDevice(0));
    std::printf("tp4 head %s, 4 x %d rows: largest error %.2g of %.3g\n",tr->type_name,N,err,scale);
    if(err>1e-4*scale)throw std::runtime_error("tp4 head");
}
// Pack random finite GGML blocks into tiles and compare every projection
// width with ggml's own dequantized rows. Each 256-column activation block
// peaks at 127 steps of a power of two, so the 8-bit input is exact and
// the comparison isolates the weight decoder and the kernels. Errors are
// relative to the norms of the two vectors.
int main()try{
    std::mt19937 rng(187);
    constexpr int N=256,K=768,M=128,R=N+64;
    uint8_t *codes;
    float *out,*tmp,*norm,*other_norm;
    bf *x;
    constexpr size_t scratch=32<<20;
    check(cudaMalloc(&codes,R*K*2));
    check(cudaMalloc(&out,M*R*4));
    check(cudaMalloc(&norm,R*4));
    check(cudaMalloc(&other_norm,R*4));
    check(cudaMalloc(&tmp,scratch));
    check(cudaMalloc(&x,M*K*2));
    std::vector<bf> input(M*K);
    gguf::Compute compute(nullptr);
    // Tiles, reference and row order of the previous format, for launches
    // that mix two of them.
    uint8_t* other;
    check(cudaMalloc(&other,R*K*2));
    std::vector<float> other_ref;
    std::vector<int> other_order;
    int other_id=0;
    std::vector<float> ref(R*K),got(M*R);
    for(int id:{8,10,11,12,13,14,16,17,18,19,21,22,23,29,42}){
        auto type=ggml_type(id);
        auto tr=ggml_get_type_traits(type);
        int step=int(tr->blck_size),bytes=int(tr->type_size);
        ggml_quantize_init(type);
        std::vector<uint8_t> buf(R*K/step*bytes),tiles(size_t(R)/8*(K/256)*gguf::tile_bytes(id));
        if(tiles.size()!=buf.size())throw std::runtime_error("tile size");
        for(int r=0;r<R*K;r+=step){
            auto block=buf.data()+r/step*bytes;
            do{
                for(int j=0;j<bytes;j++)block[j]=rng();
                tr->to_float(block,ref.data()+r,step);
            }while(!std::all_of(ref.begin()+r,ref.begin()+r+step,
                       [](float f){return std::isfinite(f)&&fabsf(f)<32.f;}));
        }
        // An arbitrary row order, as used for the RoPE halves.
        std::vector<int> order(R);
        for(int i=0;i<R;i++)order[i]=i;
        std::shuffle(order.begin(),order.end(),rng);
        size_t pitch=K/step*bytes;
        gguf::pack_tiles(id,buf.data(),pitch,R,K/256,order.data(),tiles.data());
        check(cudaMemcpy(codes,tiles.data(),tiles.size(),cudaMemcpyHostToDevice));
        compute.measure({{R,K,0,id},codes,nullptr},norm,nullptr);
        double err=0;
        // Shards may start or end halfway through a superblock.
        for(int cut:{0,1,2}){
            int phase=cut==1?128:0,k=cut?K-128:K;
            for(int a=0;a<M;a++)for(int i=0;i<k;i++){
                int q=int(rng()%255)-127;
                if((i+phase)%256==0||i==0)q=127;
                input[a*k+i]=bf(ldexpf(q,-7+((a+(i+phase)/256)%5)-2));
            }
            check(cudaMemcpy(x,input.data(),M*k*2,cudaMemcpyHostToDevice));
            Same same(M*R),mixed(M*R);
            for(int m=1;m<=M;m=m==16?64:m<16?m+1:2*m)for(int joint=0;joint<(other_id&&m<=16?3:2);joint++){
                Job j;j.x=x;j.m=m;
                // Two row ranges of one format share a launch.
                int split=joint?64:R;
                j.w[0]={{split,k,phase,id},codes,nullptr,norm};
                j.direct[0]=nullptr;j.out=out;
                if(joint){
                    j.count=2;
                    j.w[1]={{R-split,k,phase,id},codes+tiles.size()/R*split,nullptr,norm+split};
                }
                // Alternate the formats along the launch, 64 rows each.
                if(joint==2){
                    j.count=4;
                    for(int i=0;i<4;i++){
                        bool old=i%2;
                        size_t bytes=size_t(gguf::tile_bytes(old?other_id:id))*(K/256)*8;
                        j.w[i]={{64,k,phase,old?other_id:id},(old?other:codes)+i*bytes,nullptr,(old?other_norm:norm)+64*i};
                    }
                }
                const int rows=joint==2?256:R;
                compute.run(j,tmp,scratch,nullptr,nullptr);
                check(cudaMemcpy(got.data(),out,m*rows*4,cudaMemcpyDeviceToHost));
                for(int i=0;i<m*rows;i++)(joint==2?mixed:same)(i,got[i]);
                std::vector<double> worst(m);
                #pragma omp parallel for
                for(int a=0;a<m;a++)for(int n=0;n<rows;n++){
                    const bool old=joint==2&&(n/64)%2;
                    const auto& values=old?other_ref:ref;
                    const int row=(old?other_order:order)[n];
                    double dot=0,xx=0,ww=0;
                    for(int i=0;i<k;i++){
                        double v=float(input[a*k+i]),w=values[size_t(row)*K+phase+i];
                        dot+=v*w;xx+=v*v;ww+=w*w;
                    }
                    double e=std::abs(got[a*rows+n]-dot)/std::sqrt(xx*ww);
                    worst[a]=std::max(worst[a],std::isfinite(got[a*rows+n])?e:1e9);
                }
                for(double e:worst)err=std::max(err,e);
            }
        }
        err=std::max(err,tall(compute,id,rng));
        std::printf("%s dot_max_scaled=%.3g\n",tr->type_name,err);
        // The kernels round sums down and add the mean loss back. The products
        // of Q2_0 with these inputs are often exact, so they keep that bias.
        if(err>(id==42?3e-4:3e-5))throw std::runtime_error(tr->type_name);
        std::swap(codes,other);std::swap(norm,other_norm);
        other_ref=ref;other_order=order;other_id=id;
    }
    cudaFree(x);cudaFree(tmp);cudaFree(out);cudaFree(codes);
    Four ranks;
    allreduce(ranks,rng);
    for(int id:{23,21,12})quarter_heads(ranks,id,rng);
    return 0;
}catch(const std::exception& e){std::fprintf(stderr,"FAIL %s\n",e.what());return 1;}
