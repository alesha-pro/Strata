#include "gguf.cuh"
#include "float_norm.cuh"
#include "attn_mean.cuh"
#include <algorithm>
#include <stdexcept>
#include <type_traits>
#include "gguf_tile.cuh"

// All kernels compute the same function bit for bit, whatever the number of
// input rows and however they split the columns:
// - inputs are quantized to 8 bits with one scale per 256 columns,
// - sums within a block are exact integers (FP32 per step for Q8_0, Q2_0),
// - block sums enter an FP32 accumulator that starts at 3*2^22 units and
//   rounds down. It stays in one binade, so every addition rounds to a whole
//   number of units and the order of the blocks does not matter.
// A unit is 2^-22 of a bound on |x|*|w|, a power of two per output.
namespace glimmer::gguf {
namespace {
#define D __device__ __forceinline__
template<class F> __host__ __device__ __forceinline__ bool dispatch(int type,F&& fn){
#define BLOCK(id) case id: fn(std::integral_constant<int,id>{}); return true
    switch(type){
        BLOCK(8); BLOCK(10); BLOCK(11); BLOCK(12); BLOCK(13); BLOCK(14);
        BLOCK(16); BLOCK(17); BLOCK(18); BLOCK(19); BLOCK(21); BLOCK(22);
        BLOCK(23); BLOCK(29); BLOCK(42);
    }
#undef BLOCK
    return false;
}
D float low(U x){return __uint_as_float(x<<16);}
D float high(U x){return __uint_as_float(x&0xffff0000);}
D float bf_at(const uint4& v,int i){U x=word(v,i/2);return i%2?high(x):low(x);}
D void mma8(int (&d)[4],const uint4& a,const uint2& b){
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        :"+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3])
        :"r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"r"(b.x),"r"(b.y));
}
// The same without an input accumulator.
D void mma8_new(int (&d)[4],const uint4& a,const uint2& b){
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%10,%10,%10};"
        :"=r"(d[0]),"=r"(d[1]),"=r"(d[2]),"=r"(d[3])
        :"r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"r"(b.x),"r"(b.y),"r"(0));
}
// Smallest power of two that is not below x.
D float power2(float x){return __uint_as_float((__float_as_uint(x)+0x7fffff)&0x7f800000);}
D float add(float x,float a,float b){return __fmaf_rd(a,b,x);}
// Undo the mean of rounding down, half a unit per addition.
D float settle(float x,float bound,int half){return x+bound*(float(half)*0x1p-22f);}

// The rows of a launch with M=1..16 come in groups, and the blocks of all
// groups form one sequence. Every CTA takes an equal share of it, so that all
// SMs finish together. A share may begin and end inside a group. Such pieces
// go to global memory, and the CTA that completes the last one adds them.
constexpr int max_shares=1024;
struct Shares {
    int done[max_shares]; // completed pieces of the group that share i begins
};
D void clear(Shares* q){
    int n=gridDim.x*blockDim.x;
    for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<max_shares;i+=n)q->done[i]=0;
}
struct Panel {
    float *bound; // [rows], power of two above the norm of each input row
    uint4 *a;     // [panels,blocks,8,32], fragments of m16n8k32 for M>1
    float *scale; // [panels,blocks,16]
    // Sums of every 16 columns as 128*high+low, for formats with a minimum.
    // They form one more block step of [digit,half,step] columns: IMMA
    // fragments [panels,blocks,8,4] for M>1, or bytes [blocks,32].
    uint4 *sum;
    static constexpr size_t head=2048,bytes=4672; // plus bytes per block and 16 rows
};
// One warp owns one block and each lane eight columns of it. M=1 stores
// the steps of a lane contiguously.
template<bool One> struct Quantizer {
    static constexpr bool one=One;
    Panel p;
    int blocks;
    // Returns the sum of squares of the block.
    D float operator()(const uint4& v,int row,int g)const{
        int l=threadIdx.x%32,s=l/4,t=l%4;
        float peak=0,sum=0;
        #pragma unroll
        for(int i=0;i<8;i++){float x=bf_at(v,i);peak=fmaxf(peak,fabsf(x));sum=fmaf(x,x,sum);}
        #pragma unroll
        for(int i=16;i;i/=2){
            peak=fmaxf(peak,__shfl_xor_sync(~0u,peak,i));
            sum+=__shfl_xor_sync(~0u,sum,i);
        }
        float scale=fmaxf(peak,1e-20f)*(1.f/127.f),inv=1.f/scale;
        uint2 q={};
        #pragma unroll
        for(int i=0;i<4;i++){
            q.x|=(U(__float2int_rn(bf_at(v,i)*inv))&255)<<(8*i);
            q.y|=(U(__float2int_rn(bf_at(v,i+4)*inv))&255)<<(8*i);
        }
        int all=dot4(q.y,0x01010101,dot4(q.x,0x01010101,0));
        all+=__shfl_xor_sync(~0u,all,1);
        // Even lanes store the low digit and odd lanes the high one.
        int digit=((all+64)&127)-64,column=t%2*16+t/2*8+s;
        if(t%2)digit=(all-digit)>>7;
        if constexpr(One){
            reinterpret_cast<uint2*>(p.a)[(g*4+t)*8+s]=q;
            if(!l)p.scale[g]=scale;
            reinterpret_cast<signed char*>(p.sum)[g*32+column]=digit;
        }else{
            size_t at=size_t(row/16)*blocks+g;
            auto z=reinterpret_cast<U*>(p.a+at*256+s*32+row%8*4+t)+row%16/8;
            z[0]=q.x;z[2]=q.y;
            if(!l)p.scale[at*16+row%16]=scale;
            reinterpret_cast<signed char*>(p.sum+at*32+row%8*4+column/8)[row%16/8*4+s/4*8+s%4]=digit;
        }
        return sum;
    }
    // The same reduction tree for every caller. sum is per warp.
    D void finish(float sum,int row)const{
        __shared__ float part[32];
        int warps=blockDim.x/32;
        if(threadIdx.x%32==0)part[threadIdx.x/32]=sum;
        __syncthreads();
        if(threadIdx.x)return;
        sum=0;
        for(int i=0;i<warps;i++)sum+=part[i];
        p.bound[row]=power2(sqrtf(sum));
    }
};
// One CTA per input row. The K panel is padded to whole blocks, which lets a
// TP shard begin or end halfway through a superblock.
template<bool One> __global__ void panel(const bf* x,int m,int k,int phase,Quantizer<One> q,Shares* shares){
    int row=blockIdx.x,l=threadIdx.x%32;
    float sum=0;
    for(int g=threadIdx.x/32;g<q.blocks;g+=blockDim.x/32){
        int col=g*256+8*(One?(l/4)*4+l%4:l)-phase;
        uint4 v={};
        if(row<m&&col>=0&&col<k)v=*reinterpret_cast<const uint4*>(x+size_t(row)*k+col);
        sum+=q(v,row,g);
    }
    q.finish(sum,row);
    if(shares)clear(shares);
}
// The same for a thread of float_norm, which holds column 8*threadIdx.x.
template<bool One> struct Tail {
    Quantizer<One> q;
    Shares* shares;
    D void operator()(const uint4& v)const{
        q.finish(q(v,blockIdx.x,threadIdx.x/32),blockIdx.x);
        clear(shares);
    }
};
// Gated output of attention with its panel, two heads per warp.
template<bool One> __global__ void attention_panel(target::Means a,const bf* gate,bf* out,Tail<One> next){
    int i=threadIdx.x;
    uint4 v=target::gated_mean(a,size_t(blockIdx.x)*a.heads+i/16,i%16*8,gate);
    reinterpret_cast<uint4*>(out+size_t(blockIdx.x)*a.heads*128)[i]=v;
    next(v);
}
struct Part {
    const uint8_t* codes;
    const float* norm;  // power of two above the norm of each weight row
    int type,first;     // first eight-row tile in the launch
    bf* out;
    float* wide;
    int ld,half;        // half of the additions per output
};
struct Plan {
    Part part[10];
    int count,blocks,m,tiles;
    U cost[10],inverse[10]; // of one block of each part, and 2^32 over it
    U each,rest;        // cost of a share, and how many have one more
    Panel panel;
    Shares* shares;
    float* partial; // [shares,2,Kernel::floats], first and last piece of each
};
D void put(const Part& w,int m,int n,float x){
    if(w.wide)w.wide[size_t(m)*w.ld+n]=x;
    else w.out[size_t(m)*w.ld+n]=bf(x);
}
D int choose(const Plan& p,int& tile){
    int i=0;
    while(i+1<p.count&&tile>=p.part[i+1].first)i++;
    tile-=p.part[i].first;
    return i;
}
// Two row tiles alternate in memory, see pack_tiles. Tile y of the pair at
// block g lies at (2*g+y)*tile_bytes.
D const uint8_t* locate(const Part& w,int type_bytes,int blocks,int tile){
    return w.codes+(size_t(tile/2)*blocks*2+tile%2)*type_bytes;
}

// Integer step scales of one row tile for all IMMA lanes. A lane reads the
// entry of its two output rows. The sums run on in one IMMA accumulator,
// whose value after step s is S(s). Summation by parts then needs no reset:
// sum (S(s)-S(s-1))*w(s) = sum S(s)*(w(s)-w(s+1)), exact modulo 2^32.
template<int T> struct Steps {
    static constexpr int width=step_width(T);
    int w[has_steps(T)?8:1][4][width];
    D void decode(const Header<T>& h){
        if constexpr(has_steps(T)){
            int l=threadIdx.x%32,r=l/4,t=l%4;
            if constexpr(kind(T)==floats){
                w[2*t][r/2][r%2]=__float_as_int(h.factor(2*t));
                w[2*t+1][r/2][r%2]=__float_as_int(h.factor(2*t+1));
            }else{
                auto store=[&](int a,int b,int at){
                    int next=__shfl_sync(~0u,a,l+1);
                    w[2*t][r/2][at+r%2]=a-b;
                    w[2*t+1][r/2][at+r%2]=t==3?b:b-next;
                };
                constexpr bool two=kind(T)==halves;
                int a=h.weight(2*t,two),b=h.weight(2*t+1,two);
                store(a,b,0);
                if constexpr(two)store(h.weight(2*t,0)-a,h.weight(2*t+1,0)-b,2);
            }
        }
    }
};
// Integer state of one block for the four outputs of a lane, rows 2t and
// 2t+1 of the tile for each of two input rows.
template<int T> struct Sums {
    static constexpr int P=planes(T);
    int d[P][4],total[has_steps(T)&&kind(T)!=floats?4:1];
    D void reset(){
        #pragma unroll
        for(int z=0;z<4;z++){
            #pragma unroll
            for(int i=0;i<P;i++)d[i][z]=0;
            if constexpr(has_steps(T)&&kind(T)!=floats)total[z]=0;
        }
    }
    D void multiply(const uint4& a,const uint2 (&q)[planes(T)]){
        #pragma unroll
        for(int i=0;i<P;i++)mma8(d[i],a,q[i]);
    }
    // w is the table entry of this step. scale holds the activation scales.
    template<class W> D void step(int s,const W& w,const float (&scale)[2],float (&acc)[4]){
        if constexpr(kind(T)==floats){
            if(T==42&&s%2==0)return;
            #pragma unroll
            for(int z=0;z<4;z++){
                acc[z]=add(acc[z],float(d[0][z]),__int_as_float(z%2?w.y:w.x)*scale[z/2]);
                d[0][z]=0;
            }
        }else if constexpr(kind(T)==halves){
            #pragma unroll
            for(int z=0;z<4;z++)total[z]+=d[0][z]*(z%2?w.y:w.x)+d[1][z]*(z%2?w.w:w.z);
        }else if constexpr(has_steps(T)){
            #pragma unroll
            for(int z=0;z<4;z++)total[z]+=d[0][z]*(z%2?w.y:w.x);
        }
    }
    // low and offset hold the column sums and the minimum of each step.
    D void finish(const float2 (&f)[2],const float (&scale)[2],float (&acc)[4],const uint4& low,const uint2& offset)const{
        int l[4],h[4];
        if constexpr(terms(T)==2&&kind(T)!=floats){
            mma8_new(l,low,threadIdx.x%4<2?offset:uint2{});
            mma8_new(h,low,threadIdx.x%4<2?uint2{}:offset);
        }
        if constexpr(kind(T)!=floats)
            #pragma unroll
            for(int z=0;z<4;z++){
                int x=kind(T)==digits?d[0][z]*128+d[1][z]:has_steps(T)?total[z]:d[0][z];
                // The table of Q3_K is negated, 4*32 does not fit a byte.
                float c=f[z%2].x*scale[z/2];
                acc[z]=add(acc[z],float(x),T==11?-c:c);
                if constexpr(terms(T)==2)acc[z]=add(acc[z],float(h[z]*128+l[z]),f[z%2].y*scale[z/2]);
            }
    }
};
template<int W> using Entry=std::conditional_t<W==4,int4,int2>;

D int sum4(int x){
    x+=__shfl_xor_sync(~0u,x,1);
    return x+__shfl_xor_sync(~0u,x,2);
}
// M=1. A lane owns eight columns of one row in each of two tiles.
template<int T> D void rows1(const uint8_t* at,int from,int to,const uint2* x,const float* scales,
                             const U* sums,const char* lut,float (&acc)[2]){
    int l=threadIdx.x%32,r=l/4,t=l%4;
    constexpr bool minimum=terms(T)==2&&kind(T)!=floats;
    at+=size_t(from)*2*tile_bytes(T);
    auto a=reinterpret_cast<const uint4*>(x+(from*4+t)*8);
    #pragma unroll 1
    for(int g=from;g<to;g++,at+=2*tile_bytes(T),a+=16){
        Codes<T> c[2];
        Header<T> h[2];
        uint4 v[4];
        #pragma unroll
        for(int y=0;y<2;y++){c[y].load(at+y*tile_bytes(T),l);h[y].load(at+y*tile_bytes(T),r,t/2);}
        #pragma unroll
        for(int i=0;i<4;i++)v[i]=a[i];
        float scale=scales[g];
        int sum[2]={},part[2]={};
        #pragma unroll
        for(int s=0;s<8;s++){
            U x0=word(v[s/2],2*(s%2)),x1=word(v[s/2],2*(s%2)+1);
            #pragma unroll
            for(int y=0;y<2;y++){
                uint2 q=c[y].step(s,lut,h[y].delta(s));
                if constexpr(kind(T)==floats){
                    part[y]=dot4(q.y,x1,dot4(q.x,x0,part[y]));
                    if(T==8||s%2){
                        acc[y]=add(acc[y],float(sum4(part[y])),h[y].factor(s)*scale);
                        part[y]=0;
                    }
                }else sum[y]+=dot4(q.y,x1,dot4(q.x,x0,0))*h[y].weight(s,t/2);
            }
        }
        if constexpr(kind(T)!=floats)
            #pragma unroll
            for(int y=0;y<2;y++){
                float2 f=Header<T>::factors(at+y*tile_bytes(T),r);
                acc[y]=add(acc[y],float(sum4(sum[y])),f.x*scale);
                if constexpr(minimum){
                    U o=h[y].offsets(t%2);
                    int low=dot4(sums[g*8+t],o,0)+(dot4(sums[g*8+4+t],o,0)<<7);
                    acc[y]=add(acc[y],float(sum4(low)),f.y*scale);
                }
            }
    }
}
// Four warps split K and merge in shared memory, so narrow and wide
// matrices both keep every SM occupied. A CTA owns sixteen output columns.
template<int T> struct Local1 {
    float part[4][16];
    alignas(16) char lut[table_bytes(T)?table_bytes(T):16];
};
struct Narrow1 {
    static constexpr int tiles=2,floats=16;
    template<int T> static D char* lut(void* heap){return static_cast<Local1<T>*>(heap)->lut;}
    template<int T> D void run(const Plan& p,const Part& w,int,int tile,int from,int to,float* partial,void* heap){
        auto& local=*static_cast<Local1<T>*>(heap);
        int warp=threadIdx.x/32,i=threadIdx.x,r=i%32/4,n=to-from;
        if constexpr(table_bytes(T)!=0){
            asm volatile("cp.async.commit_group; cp.async.wait_all;":::"memory");
            __syncthreads();
        }
        float bound[2],acc[2];
        #pragma unroll
        for(int y=0;y<2;y++){bound[y]=p.panel.bound[0]*w.norm[(tile+y)*8+r];acc[y]=3.f*bound[y];}
        rows1<T>(locate(w,tile_bytes(T),p.blocks,tile),from+n*warp/4,from+n*(warp+1)/4,
                 reinterpret_cast<const uint2*>(p.panel.a),p.panel.scale,
                 reinterpret_cast<const U*>(p.panel.sum),local.lut,acc);
        if(i%4==0){local.part[warp][r]=acc[0]-3.f*bound[0];local.part[warp][8+r]=acc[1]-3.f*bound[1];}
        __syncthreads();
        if(i<16){
            float x=(local.part[0][i]+local.part[1][i])+(local.part[2][i]+local.part[3][i]);
            if(partial)partial[i]=x;
            else put(w,0,tile*8+i,settle(x,p.panel.bound[0]*w.norm[tile*8+i],w.half));
        }
    }
    template<class F> D void finish(const Plan& p,const Part& w,int,int tile,int pieces,F at){
        int i=threadIdx.x;
        if(i>=16)return;
        float x=0;
        for(int k=0;k<pieces;k++)x+=__ldcv(at(k)+i);
        put(w,0,tile*8+i,settle(x,p.panel.bound[0]*w.norm[tile*8+i],w.half));
    }
};
// First block of share i, counted over all groups.
D int border(const Plan& p,int groups,int tiles,int i){
    if(i>=int(gridDim.x))return groups*p.blocks;
    U at=p.each*i+min(U(i),p.rest);
    int k=0,first=0;
    for(;k+1<p.count;k++){
        int next=p.part[k+1].first/tiles;
        U size=U(next-first)*p.blocks*p.cost[k];
        if(at<size)break;
        at-=size;first=next;
    }
    // Rounding does not matter as long as neighbors agree.
    return first*p.blocks+int(__umulhi(at,p.inverse[k]));
}
// Common loop of the narrow kernels. Kernel gives the row tiles per group,
// the floats per piece, one piece and the final sum of a group.
template<int T,class Kernel> D void share(const Plan& p,Kernel kernel){
    extern __shared__ uint4 heap[];
    __shared__ int last[2];
    __shared__ int2 pieces[2];
    int loaded=0,self=blockIdx.x,groups=(p.tiles+Kernel::tiles-1)/Kernel::tiles;
    auto edge=[&](int i){return border(p,groups,Kernel::tiles,i);};
    const int begin=edge(self),end=edge(self+1);
    const int top=begin/p.blocks,count=(end-1)/p.blocks-top+1;
    // Shares a..z hold pieces of a group. The first of them counts.
    auto join=[&](int group){
        int a=self,z=self,low=group*p.blocks,high=low+p.blocks;
        while(edge(a)>low)a--;
        while(edge(z+1)<high)z++;
        return make_int2(a,z);
    };
    int open=0; // groups with a piece that is not reported yet, bit 0 for the first
    // Both ends come first, so that nobody waits for their sums at the end.
    for(int i=0;i<count;i++){
        int group=top+(i==0?0:i==1?count-1:i-1),tile=group*Kernel::tiles;
        int from=max(begin-group*p.blocks,0),to=min(end-group*p.blocks,p.blocks);
        const bool whole=to-from==p.blocks;
        float* sums=whole?nullptr:p.partial+(size_t(self)*2+(group!=top))*Kernel::floats;
        auto& w=p.part[choose(p,tile)];
        auto go=[&](auto t){
            constexpr int F=decltype(t)::value;
            if(loaded!=F){
                // Formats differ in layout, so each switch reloads the codebook.
                if constexpr(table_bytes(F)!=0)fill<F>(kernel.template lut<F>(heap));
                loaded=F;
            }
            kernel.template run<F>(p,w,group,tile,from,to,sums,heap);
        };
        // T=0 selects the format per group, for launches that mix formats.
        if constexpr(T!=0)go(std::integral_constant<int,T>{});
        else dispatch(w.type,go);
        if(!whole)open|=1<<i;
        __syncthreads();
        if(!open)continue;
        // One fence covers both pieces.
        __threadfence();
        __syncthreads();
        if(int k=threadIdx.x;k<2){
            last[k]=0;
            if(open>>k&1){
                int2 q=pieces[k]=join(k?top+count-1:top);
                last[k]=atomicAdd(&p.shares->done[q.x],1)==q.y-q.x;
            }
        }
        __syncthreads();
        #pragma unroll 1
        for(int k=0;k<2;k++)if(last[k]){
            int group=k?top+count-1:top,tile=group*Kernel::tiles;
            auto& w=p.part[choose(p,tile)];
            int2 q=pieces[k];
            int late=edge(q.x)<group*p.blocks;
            __threadfence();
            kernel.finish(p,w,group,tile,q.y-q.x+1,[&](int i){
                return p.partial+(size_t(q.x+i)*2+(i?0:late))*Kernel::floats;
            });
        }
        open=0;
        __syncthreads();
    }
}
template<int T> __global__ void product1(Plan p){share<T>(p,Narrow1{});}
// One CTA per group. The hardware scheduler balances short ones as well.
template<int T> __global__ void direct1(Plan p){
    extern __shared__ uint4 heap[];
    int tile=blockIdx.x*Narrow1::tiles;
    auto& w=p.part[choose(p,tile)];
    auto go=[&](auto t){
        constexpr int F=decltype(t)::value;
        if constexpr(table_bytes(F)!=0)fill<F>(Narrow1::lut<F>(heap));
        Narrow1{}.template run<F>(p,w,0,tile,0,p.blocks,nullptr,heap);
    };
    if constexpr(T!=0)go(std::integral_constant<int,T>{});
    else dispatch(w.type,go);
}
// What an IMMA lane needs from block g of R row tiles.
template<int T,int R> struct Block {
    static constexpr int words=T==8||T==14?24:20;
    Codes<T> c[R];
    Header<T> h[R];
    float2 f[R][2];
    uint2 offset[R];
    template<class F> D void load(F& a,int y,const uint8_t* p){
        int l=threadIdx.x%32,r=l/4,t=l%4;
        c[y].load(a,p,l);
        h[y].load(a,p,r,t/2);
        if constexpr(terms(T)==2&&kind(T)!=floats){
            Header<T> o=h[y];
            if constexpr(T==10)o.load(a,p,r,t%2);
            offset[y]={o.offsets(0),o.offsets(1)};
        }else offset[y]={};
        f[y][0]=Header<T>::factors(a,p,2*t);
        f[y][1]=Header<T>::factors(a,p,2*t+1);
    }
};
constexpr int R16=2,Y16=4; // row tiles per warp, warps per CTA
// Two blocks of activations per CTA. Each warp reads its IMMA fragments
// from shared memory, so L2 sees one copy per CTA.
template<int T> struct Local16 {
    uint4 a[2][256];
    uint4 sum[2][terms(T)==2?32:1];
    float scale[2][16];
    alignas(16) Steps<T> steps[Y16*R16];
    float4 bound[Y16*R16][32];
    alignas(16) char lut[table_bytes(T)?table_bytes(T):16];
};
struct Narrow16 {
    static constexpr int tiles=R16*Y16,floats=1024;
    template<int T> static D char* lut(void* heap){return static_cast<Local16<T>*>(heap)->lut;}
    template<int T> D void run(const Plan& p,const Part&,int group,int,int from,int to,float* partial,void* heap){
        constexpr int R=R16,B=tile_bytes(T);
        auto& local=*static_cast<Local16<T>*>(heap);
        int i=threadIdx.x,warp=i/32,l=i%32,r=l/4,t=l%4;
        // A TP slice of the head may leave spare warps, which repeat the last rows.
        int tile=min((group*Y16+warp)*R,p.tiles-R);
        auto& w=p.part[choose(p,tile)];
        auto at=locate(w,B,p.blocks,tile)+size_t(from)*2*B;
        auto src=p.panel.a+from*256+i;
        auto scales=reinterpret_cast<const uint4*>(p.panel.scale)+from*4+l;
        auto sums=p.panel.sum+from*32+l;
        constexpr bool minimum=terms(T)==2&&kind(T)!=floats;
        auto fetch=[&](int k){
            copy16(local.a[k]+i,src);copy16(local.a[k]+i+128,src+128);
            if(i<4)copy16(reinterpret_cast<uint4*>(local.scale[k])+i,scales);
            if(minimum&&i<32)copy16(local.sum[k]+i,sums);
            src+=256;scales+=4;sums+=32;
        };
        fetch(0);
        asm volatile("cp.async.commit_group;":::"memory");
        Ahead<Block<T,R>::words> ahead[R];
        auto start=[&](const uint8_t* p){
            #pragma unroll
            for(int y=0;y<R;y++){
                Block<T,R> b;
                ahead[y].n=0;ahead[y].ready=false;
                b.load(ahead[y],y,p+y*B);
            }
        };
        start(at);
        const U left=t<2?~0u:0;
        float acc[R][4];
        #pragma unroll
        for(int y=0;y<R;y++)
            #pragma unroll
            for(int z=0;z<4;z++){
                float b=p.panel.bound[r+8*(z/2)]*w.norm[(tile+y)*8+2*t+z%2];
                reinterpret_cast<float*>(&local.bound[warp*R+y][l])[z]=b;
                acc[y][z]=3.f*b;
            }
        #pragma unroll 1
        for(int g=from,k=0;g<to;g++,k^=1,at+=2*B){
            // The loads of the next block run during this one.
            Block<T,R> b;
            #pragma unroll
            for(int y=0;y<R;y++){ahead[y].n=0;ahead[y].ready=true;b.load(ahead[y],y,at+y*B);}
            auto& c=b.c;auto& h=b.h;auto& f=b.f;auto& offset=b.offset;
            if(g+1<to)start(at+2*B);
            if(g+1<to)fetch(k^1);
            asm volatile("cp.async.commit_group;":::"memory");
            #pragma unroll
            for(int y=0;y<R;y++)local.steps[warp*R+y].decode(h[y]);
            asm volatile("cp.async.wait_group 1;":::"memory");
            __syncthreads();
            float scale[2]={local.scale[k][r],local.scale[k][r+8]};
            Sums<T> sum[R];
            #pragma unroll
            for(int y=0;y<R;y++)sum[y].reset();
            #pragma unroll
            for(int s=0;s<8;s++){
                uint4 a=local.a[k][s*32+l];
                #pragma unroll
                for(int y=0;y<R;y++){
                    uint2 q[planes(T)];
                    operands<T>(c[y],h[y],s,local.lut,left,q);
                    sum[y].multiply(a,q);
                    Entry<Steps<T>::width> e={};
                    if constexpr(has_steps(T))e=*reinterpret_cast<const Entry<Steps<T>::width>*>(local.steps[warp*R+y].w[s][t]);
                    sum[y].step(s,e,scale,acc[y]);
                }
            }
            #pragma unroll
            for(int y=0;y<R;y++)sum[y].finish(f[y],scale,acc[y],minimum?local.sum[k][l]:uint4{},offset[y]);
            __syncthreads();
        }
        #pragma unroll
        for(int y=0;y<R;y++)
            #pragma unroll
            for(int z=0;z<4;z+=2){
                float2 b=reinterpret_cast<const float2*>(&local.bound[warp*R+y][l])[z/2];
                float2 x={acc[y][z]-3.f*b.x,acc[y][z+1]-3.f*b.y};
                int m=r+4*z;
                if(partial)reinterpret_cast<float2*>(partial)[((warp*R+y)*16+m)*4+t]=x;
                else if(m<p.m){
                    put(w,m,(tile+y)*8+2*t,settle(x.x,b.x,w.half));
                    put(w,m,(tile+y)*8+2*t+1,settle(x.y,b.y,w.half));
                }
            }
    }
    // A thread adds the eight columns of one tile and input row.
    template<class F> D void finish(const Plan& p,const Part& w,int group,int tile,int pieces,F at){
        int i=threadIdx.x,m=i%16;
        // The last group may be short, see run().
        if(m>=p.m||group*tiles+i/16>=p.tiles)return;
        tile+=i/16;
        // Start all loads before the first of them arrives.
        constexpr int batch=4;
        float4 v[batch][2]={},x[2]={},b[2];
        float bound=p.panel.bound[m];
        #pragma unroll
        for(int j=0;j<2;j++)b[j]=reinterpret_cast<const float4*>(w.norm+tile*8)[j];
        #pragma unroll 1
        for(int k=0;k<pieces;k+=batch){
            #pragma unroll
            for(int l=0;l<batch;l++)if(k+l<pieces)
                #pragma unroll
                for(int j=0;j<2;j++)v[l][j]=__ldcv(reinterpret_cast<const float4*>(at(k+l))+2*i+j);
            #pragma unroll
            for(int l=0;l<batch;l++)if(k+l<pieces)
                #pragma unroll
                for(int j=0;j<2;j++)x[j]={x[j].x+v[l][j].x,x[j].y+v[l][j].y,x[j].z+v[l][j].z,x[j].w+v[l][j].w};
        }
        #pragma unroll
        for(int j=0;j<2;j++){
            put(w,m,tile*8+4*j,settle(x[j].x,bound*b[j].x,w.half));
            put(w,m,tile*8+4*j+1,settle(x[j].y,bound*b[j].y,w.half));
            put(w,m,tile*8+4*j+2,settle(x[j].z,bound*b[j].z,w.half));
            put(w,m,tile*8+4*j+3,settle(x[j].w,bound*b[j].w,w.half));
        }
    }
};
template<int T> __global__ __launch_bounds__(32*Y16) void product16(Plan p){share<T>(p,Narrow16{});}
// M=64..512. A CTA covers M128 x N128, one or two share an SM. Each of its
// eight warps decodes two row tiles to 8-bit columns in shared memory, then
// multiplies four tiles by four 16-row panels. An IMMA takes four cycles of an
// SM and shared memory delivers 128 bytes per cycle, so every operand has to
// serve several IMMAs. The codes of the next block arrive during the product.
template<int T> struct Wide {
    static constexpr int tiles=8,panels=8,X=2,Y=4,warps=panels/X*tiles/Y,each=tiles/warps;
    static constexpr int planes=kind(T)==digits?2:1;
    static constexpr bool minimum=terms(T)==2&&kind(T)!=floats;
    // The largest codebooks stay in global memory.
    static constexpr bool table=table_bytes(T)>0&&table_bytes(T)<=4352;
    uint2 code[tiles][8][planes][32];
    int2 weight[tiles][8][4];   // per step and row pair
    int2 half[kind(T)==halves?tiles:1][8][4]; // the same for columns 16-31
    float2 factor[tiles][8];
    uint2 offset[minimum?tiles:1][8][2]; // minimum of each step, two halves
    alignas(16) uint8_t raw[warps][each*tile_bytes(T)];
    alignas(16) char lut[table?table_bytes(T):16];
    // Two groups per SM leave 128 registers per thread. Q4_K and Q5_K need
    // more and run one group at a time. For Q6_K and IQ2_XXS it is enough to
    // keep the input scales of two blocks here.
    static constexpr int residents=T==12||T==13?1:2;
    static constexpr bool parked=T==14||T==16;
    alignas(16) float scale[parked?2:1][parked?warps:1][X][16];
};
template<int T> __global__ __launch_bounds__(32*Wide<T>::warps,Wide<T>::residents) void product128(Plan p){
    using Shared=Wide<T>;
    constexpr int B=tile_bytes(T),X=Shared::X,Y=Shared::Y,each=Shared::each;
    constexpr bool minimum=Shared::minimum;
    extern __shared__ uint4 heap[];
    auto& shared=*reinterpret_cast<Shared*>(heap);
    const char* lut=Shared::table?shared.lut:reinterpret_cast<const char*>(tables[table_slot(T)]);
    int warp=threadIdx.x/32,l=threadIdx.x%32,r=l/4,t=l%4;
    int row=(blockIdx.x*8+warp%(8/X)*X)*16,mine=warp/(8/X)*Y,first=blockIdx.y*Shared::tiles;
    // A short last group repeats its last rows.
    int source=min(first+each*warp,p.tiles-each),dest=min(first+mine,p.tiles-Y);
    auto at=[&]{int i=source;auto& w=p.part[choose(p,i)];return locate(w,B,p.blocks,i);}();
    const size_t panel=size_t(row/16)*p.blocks,next=size_t(p.blocks);
    auto a=p.panel.a+panel*256+l;
    auto scales=p.panel.scale+panel*16+r;
    auto sums=p.panel.sum+panel*32+l;
    auto raw=shared.raw[warp];
    auto fetch=[&](int g){
        for(int i=l;i<each*B/16;i+=32)copy16(reinterpret_cast<uint4*>(raw)+i,at+16*i);
        if constexpr(Shared::parked)
            if(r<X)copy16(reinterpret_cast<uint4*>(shared.scale[g%2][warp][r])+t,
                          p.panel.scale+(size_t(row/16+r)*p.blocks+g)*16+4*t);
        asm volatile("cp.async.commit_group;":::"memory");
        at+=2*B;
    };
    fetch(0);
    float acc[X][Y][4];
    {
        int local=dest;
        auto& w=p.part[choose(p,local)];
        #pragma unroll
        for(int x=0;x<X;x++)
            #pragma unroll
            for(int y=0;y<Y;y++)
                #pragma unroll
                for(int z=0;z<4;z++)
                    acc[x][y][z]=3.f*(p.panel.bound[row+16*x+r+8*(z/2)]*w.norm[(local+y)*8+2*t+z%2]);
    }
    if constexpr(Shared::table)fill<T>(shared.lut);
    asm volatile("cp.async.commit_group; cp.async.wait_all;":::"memory");
    __syncthreads();
    // Inputs are loaded one step early if there are registers for that.
    constexpr bool early=T!=42;
    uint4 v[X],ahead[early?X:1];
    if constexpr(early)
        #pragma unroll
        for(int x=0;x<X;x++)ahead[x]=a[x*next*256];
    #pragma unroll 1
    for(int g=0;g<p.blocks;g++){
        asm volatile("cp.async.wait_all;":::"memory");
        __syncwarp();
        #pragma unroll
        for(int y=0;y<each;y++){
            Codes<T> c;
            Header<T> h;
            int o=each*warp+y;
            c.load(raw+y*B,l);h.load(raw+y*B,r,t/2);
            #pragma unroll
            for(int s=0;s<8;s++){
                uint2 q[planes(T)];
                operands<T>(c,h,s,lut,~0u,q);
                #pragma unroll
                for(int i=0;i<Shared::planes;i++)shared.code[o][s][i][l]=q[i];
            }
            if constexpr(has_steps(T))
                #pragma unroll
                for(int i=0;i<2;i++){
                    int s=2*t+i;
                    auto put=[&](int2* e,int x){reinterpret_cast<int*>(e)[r]=x;};
                    if constexpr(kind(T)==floats)put(shared.weight[o][s],__float_as_int(h.factor(s)));
                    else put(shared.weight[o][s],h.weight(s,0));
                    if constexpr(kind(T)==halves)put(shared.half[o][s],h.weight(s,1));
                }
            if constexpr(minimum)reinterpret_cast<U*>(&shared.offset[o][r][t/2])[t%2]=h.offsets(t%2);
            if(!t)shared.factor[o][r]=Header<T>::factors(raw+y*B,r);
        }
        if(g+1<p.blocks)fetch(g+1);
        __syncthreads();
        float scale[X][2];
        if constexpr(!Shared::parked)
            #pragma unroll
            for(int x=0;x<X;x++)
                #pragma unroll
                for(int i=0;i<2;i++)scale[x][i]=scales[x*next*16+8*i];
        int total[X][Y][4];
        #pragma unroll
        for(int s=0;s<8;s++){
            #pragma unroll
            for(int x=0;x<X;x++){
                if constexpr(early){v[x]=ahead[x];ahead[x]=a[x*next*256+(s+1)*32];}
                else v[x]=a[x*next*256+s*32];
            }
            #pragma unroll
            for(int y=0;y<Y;y++){
                uint2 q[Shared::planes];
                #pragma unroll
                for(int i=0;i<Shared::planes;i++)q[i]=shared.code[mine+y][s][i][l];
                int d[X][4],e[X][4];
                if constexpr(T==42){
                    // One scale spans two steps.
                    #pragma unroll
                    for(int x=0;x<X;x++){
                        if(s%2)mma8(total[x][y],v[x],q[0]);
                        else mma8_new(total[x][y],v[x],q[0]);
                    }
                    if(s%2==0)continue;
                    int2 f=shared.weight[mine+y][s][t];
                    #pragma unroll
                    for(int x=0;x<X;x++)
                        #pragma unroll
                        for(int z=0;z<4;z++)
                            acc[x][y][z]=add(acc[x][y][z],float(total[x][y][z]),__int_as_float(z%2?f.y:f.x)*scale[x][z/2]);
                }else if constexpr(kind(T)==single||kind(T)==pair||kind(T)==digits){
                    constexpr int last=Shared::planes-1;
                    #pragma unroll
                    for(int x=0;x<X;x++){
                        if(s)mma8(total[x][y],v[x],q[last]);
                        else mma8_new(total[x][y],v[x],q[last]);
                    }
                    if constexpr(kind(T)==digits){
                        #pragma unroll
                        for(int x=0;x<X;x++)mma8_new(d[x],v[x],q[0]);
                        #pragma unroll
                        for(int x=0;x<X;x++)
                            #pragma unroll
                            for(int z=0;z<4;z++)total[x][y][z]+=d[x][z]<<7;
                    }
                }else{
                    int2 f=shared.weight[mine+y][s][t],h;
                    if constexpr(kind(T)==halves){
                        h=shared.half[mine+y][s][t];
                        const U left=t<2?~0u:0;
                        uint2 u={q[0].x&left,q[0].y&left};
                        q[0]={q[0].x&~left,q[0].y&~left};
                        #pragma unroll
                        for(int x=0;x<X;x++)mma8_new(e[x],v[x],q[0]);
                        q[0]=u;
                    }
                    #pragma unroll
                    for(int x=0;x<X;x++)mma8_new(d[x],v[x],q[0]);
                    #pragma unroll
                    for(int x=0;x<X;x++)
                        #pragma unroll
                        for(int z=0;z<4;z++){
                            int m=z%2?f.y:f.x;
                            if constexpr(kind(T)==floats)
                                acc[x][y][z]=add(acc[x][y][z],float(d[x][z]),__int_as_float(m)*scale[x][z/2]);
                            else{
                                total[x][y][z]=s?total[x][y][z]+d[x][z]*m:d[x][z]*m;
                                if constexpr(kind(T)==halves)total[x][y][z]+=e[x][z]*(z%2?h.y:h.x);
                            }
                        }
                }
            }
        }
        if constexpr(Shared::parked)
            #pragma unroll
            for(int x=0;x<X;x++)
                #pragma unroll
                for(int i=0;i<2;i++)scale[x][i]=shared.scale[g%2][warp][x][r+8*i];
        if constexpr(kind(T)!=floats)
            #pragma unroll
            for(int x=0;x<X;x++){
                uint4 low;
                if constexpr(minimum&&Shared::parked)low=p.panel.sum[(size_t(row/16+x)*p.blocks+g)*32+l];
                else if constexpr(minimum)low=sums[x*next*32];
                #pragma unroll
                for(int y=0;y<Y;y++){
                    float2 f[2]={shared.factor[mine+y][2*t],shared.factor[mine+y][2*t+1]};
                    #pragma unroll
                    for(int z=0;z<4;z++){
                        // The table of Q3_K is negated, 4*32 does not fit a byte.
                        float c=f[z%2].x*scale[x][z/2];
                        acc[x][y][z]=add(acc[x][y][z],float(total[x][y][z]),T==11?-c:c);
                    }
                    if constexpr(minimum){
                        uint2 o=shared.offset[mine+y][r][t%2];
                        int d[4],e[4];
                        mma8_new(d,low,t<2?o:uint2{});
                        mma8_new(e,low,t<2?uint2{}:o);
                        #pragma unroll
                        for(int z=0;z<4;z++)
                            acc[x][y][z]=add(acc[x][y][z],float(e[z]*128+d[z]),f[z%2].y*scale[x][z/2]);
                    }
                }
            }
        a+=256;
        if constexpr(!Shared::parked){scales+=16;sums+=32;}
        __syncthreads();
    }
    // Not kept in registers during the loop.
    warp=threadIdx.x/32;
    int local=min(int(blockIdx.y)*Shared::tiles+warp/(8/X)*Y,p.tiles-Y);
    auto& w=p.part[choose(p,local)];
    row=(blockIdx.x*8+warp%(8/X)*X)*16;
    #pragma unroll
    for(int x=0;x<X;x++)
        #pragma unroll
        for(int y=0;y<Y;y++)
            #pragma unroll
            for(int z=0;z<4;z++){
                int m=row+16*x+r+8*(z/2),n=(local+y)*8+2*t+z%2;
                float b=p.panel.bound[m]*w.norm[n];
                if(m<p.m)put(w,m,n,settle(acc[x][y][z]-3.f*b,b,w.half));
            }
}
// Entry i of each table, from the original codebook. Grids become nibble
// codes in column order and sign fields become PRMT selector bits.
__global__ void build_tables(){
    for(int i=threadIdx.x;i<2048;i+=blockDim.x){
        auto put=[&](int type,int at,U value){reinterpret_cast<U*>(tables[table_slot(type)])[at]=value;};
        auto levels=[&](uint64_t g){
            U x=0;
            for(int j=0;j<8;j++)x|=U((g>>(8*j+4))&3)<<(4*j);
            return x;
        };
        auto signs=[&](int k){
            U x=0;
            for(int j=0;j<8;j++)x|=U((ksigns64[k]>>(8*j+7))&1)<<(4*j+2);
            return x;
        };
        U g=iq1s_grid_gpu[i],x=0;
        for(int j=0;j<8;j++)x|=((g>>(8*(j%4)+4*(j/4)))&15)<<(4*j);
        put(19,i,x);
        if(i<1024)put(22,i,levels(iq2s_grid[i]));
        if(i<512){put(17,i,levels(iq2xs_grid[i]));put(21,i,iq3s_grid[i]);}
        if(i<256){put(16,i,levels(iq2xxs_grid[i]));put(18,i,iq3xxs_grid[i]);}
        if(i<128){
            put(17,512+i,signs(i));
        }
        // Levels times each scale, split into 128*high+low.
        auto split=[](int v,int j,U& hi,U& lo){
            int a=((v+64)&127)-64;
            lo|=U(a&255)<<(8*j);hi|=U(((v-a)/128)&255)<<(8*j);
        };
        if(i<16){
            const int level[3]={8,25,43};
            U z[4]={};
            for(int j=0;j<3;j++)for(int k=0;k<2;k++)split((k?-1:1)*level[j]*(2*i+1),j,z[k],z[2+k]);
            for(int type:{17,22})for(int j=0;j<4;j++)put(type,grid_bytes(type)/4+4*i+j,z[j]);
            U hi=0,lo=0;
            for(int j=0;j<3;j++)split((8*(j-1)+(i&8?-1:1))*(2*(i&7)+1),j,hi,lo);
            put(29,grid_bytes(29)/4+2*i,hi);put(29,grid_bytes(29)/4+2*i+1,lo);
        }
        if(i<64)for(int k=0;k<2;k++){
            U z=0;
            for(int j=0;j<4;j++)z|=U(((4-j-4*k)*(i-32))&255)<<(8*j);
            put(11,2*i+k,z);
        }
    }
}
// Bounds for the rows of one matrix.
template<int T> __global__ void row_norms(const uint8_t* codes,int blocks,float* out){
    int tile=blockIdx.x,l=threadIdx.x,r=l/4,t=l%4;
    auto lut=reinterpret_cast<const char*>(tables[table_slot(T)]);
    auto at=codes+(size_t(tile/2)*blocks*2+tile%2)*tile_bytes(T);
    double sum=0;
    for(int g=0;g<blocks;g++,at+=2*tile_bytes(T)){
        Codes<T> c;c.load(at,l);
        Header<T> h;h.load(at,r,t/2);
        float2 f=Header<T>::factors(at,r);
        for(int s=0;s<8;s++){
            uint2 q=c.step(s,lut,h.delta(s));
            float a=kind(T)==floats?h.factor(s):f.x*h.weight(s,t/2),b=terms(T)==2?f.y*h.offset(s):0.f;
            for(int j=0;j<8;j++){
                float v=a*float(int(word(q,j/4)<<(24-8*(j%4)))>>24)+b;
                sum+=double(v)*v;
            }
        }
    }
    sum+=__shfl_xor_sync(~0u,sum,1);sum+=__shfl_xor_sync(~0u,sum,2);
    if(!t)out[tile*8+r]=power2(float(sqrt(sum)));
}
void check(cudaError_t e){if(e)throw std::runtime_error(cudaGetErrorString(e));}
Panel layout(void* scratch,size_t n){
    auto base=static_cast<char*>(scratch);
    Panel p;
    p.bound=reinterpret_cast<float*>(base);
    p.a=reinterpret_cast<uint4*>(base+Panel::head);
    p.scale=reinterpret_cast<float*>(base+Panel::head+n*4096);
    p.sum=reinterpret_cast<uint4*>(base+Panel::head+n*4160);
    return p;
}
size_t shares_offset(size_t n){return (Panel::head+n*Panel::bytes+255)/256*256;}
} // namespace

// part[].first holds the number of rows of each matrix.
static void project(const bf* x,int m,Layout l,Part* part,int count,void* scratch,size_t bytes,bool ready,cudaStream_t st){
    bool wide=m>16;
    if(!x||m<1||m>512||(wide&&m%64))throw std::invalid_argument("GGUF projection");
    int blocks=l.groups(),panels=wide?(m+127)/128*8:1;
    size_t n=size_t(blocks)*panels;
    if(shares_offset(n)>bytes)throw std::runtime_error("GGUF panel workspace");
    Plan p{};
    p.blocks=blocks;p.m=m;
    p.panel=layout(scratch,n);
    auto base=static_cast<char*>(scratch);
    for(int i=0;i<count;i++){
        auto& z=part[i];
        if((!z.out&&!z.wide)||!z.codes||!z.norm||z.first%16||(wide&&z.first%64)||!tile_bytes(z.type))
            throw std::invalid_argument("bad GGUF projection");
        // Only the last matrix of a launch may end inside a group of 64 rows.
        if(count>1&&m>1&&z.first%64)throw std::invalid_argument("joint GGUF rows");
        z.half=terms(z.type)*blocks/2;
    }
    if(!wide){
        p.shares=reinterpret_cast<Shares*>(base+shares_offset(n));
        p.partial=reinterpret_cast<float*>(p.shares+1);
    }
    int width=32*std::min(blocks,32);
    if(ready){}
    else if(m==1)panel<true><<<1,width,0,st>>>(x,1,l.k,l.phase,Quantizer<true>{p.panel,blocks},p.shares);
    else panel<false><<<panels*16,width,0,st>>>(x,m,l.k,l.phase,Quantizer<false>{p.panel,blocks},p.shares);
    auto launch=[&](auto t){
        constexpr int T=decltype(t)::value;
        // Shared memory of the largest format in this launch.
        auto heap=[&](auto size){
            int bytes=0;
            for(int i=0;i<p.count;i++)
                dispatch(p.part[i].type,[&](auto u){bytes=std::max(bytes,int(size(u)));});
            return bytes;
        };
        int tiles=m==1?Narrow1::tiles:Narrow16::tiles,groups=(p.tiles+tiles-1)/tiles;
        U total=0;
        bool large=false;
        for(int i=0;i<p.count;i++){
            int next=i+1<p.count?p.part[i+1].first/tiles:groups;
            p.cost[i]=(tile_bytes(p.part[i].type)+500)/32;
            p.inverse[i]=U((1ull<<32)/p.cost[i]);
            large|=tile_bytes(p.part[i].type)>1000;
            total+=U(next-p.part[i].first/tiles)*blocks*p.cost[i];
        }
        // At least four blocks each, so that no share is empty.
        size_t floats=m==1?Narrow1::floats:Narrow16::floats;
        size_t room=(base+bytes-reinterpret_cast<char*>(p.partial))/(2*floats*sizeof(float));
        int shares=int(std::min<size_t>({size_t(groups)*blocks/8+1,size_t(82*(m>1?3:large?4:6)),size_t(max_shares),room}));
        p.each=total/shares;p.rest=total%shares;
        // Too many readers of large tiles slow each other down. The size of
        // shared memory limits how many CTAs an SM holds.
        if(m==1&&blocks<52&&groups<9000)direct1<T><<<groups,128,std::max(large?22000:0,
            heap([](auto u){return sizeof(Local1<decltype(u)::value>);})),st>>>(p);
        else if(m==1)product1<T><<<shares,128,
            heap([](auto u){return sizeof(Local1<decltype(u)::value>);}),st>>>(p);
        else product16<T><<<shares,32*Y16,
            heap([](auto u){return sizeof(Local16<decltype(u)::value>);}),st>>>(p);
    };
    auto add=[&](const Part& z){
        auto& q=p.part[p.count++]=z;
        q.first=p.tiles;
        p.tiles+=z.first/8;
    };
    p.count=p.tiles=0;
    bool mixed=false;
    for(int i=1;i<count;i++)mixed|=part[i].type!=part[0].type;
    if(!wide&&mixed){
        for(int i=0;i<count;i++)add(part[i]);
        launch(std::integral_constant<int,0>{});
    }else for(int i=0;i<count;i++){
        // Projections of one format share a launch, whatever their output.
        int type=part[i].type;
        if(!type)continue;
        p.count=p.tiles=0;
        for(int k=i;k<count;k++)if(part[k].type==type){add(part[k]);part[k].type=0;}
        dispatch(type,[&](auto t){
            constexpr int T=decltype(t)::value;
            if(wide)product128<T><<<dim3(panels/8,(p.tiles+Wide<T>::tiles-1)/Wide<T>::tiles),32*Wide<T>::warps,sizeof(Wide<T>),st>>>(p);
            else launch(t);
        });
    }
    check(cudaGetLastError());
}
void Compute::run(const Job& j,void *scratch,size_t bytes,float *logits,cudaStream_t st){
    if(j.a.a||j.swiglu)throw std::invalid_argument("GGUF projection");
    Part part[4];
    int width=0,offset=0;
    for(int i=0;i<j.count;i++)width+=j.w[i].l.n;
    for(int i=0;i<j.count;i++){
        auto w=j.w[i];
        int rows=w.l.n;
        auto& z=part[i];
        z={w.codes,w.norm,w.l.ggml,rows,j.rounded?j.rounded+offset:nullptr,j.out?j.out+offset:nullptr,width};
        if(j.direct[i])z={w.codes,w.norm,w.l.ggml,rows,j.direct[i],nullptr,rows};
        if(j.head!=Head::none)z={w.codes,w.norm,w.l.ggml,rows,nullptr,logits,rows};
        if(w.l.groups()!=j.w[0].l.groups())throw std::invalid_argument("bad GGUF projection");
        offset+=rows;
    }
    bool prepared=ready==j.x&&j.m==rows&&!j.w[0].l.phase;
    ready=nullptr;
    project(j.x,j.m,j.w[0].l,part,j.count,scratch,bytes,prepared,st);
    if(j.head!=Head::none)check(reduce_logits(j,logits,scratch,bytes,st));
}
void Compute::run(const bf* x,int m,const Weight* w,bf*const* out,int count,
                  void* scratch,size_t bytes,cudaStream_t st){
    Part part[10];
    if(count<1||count>10)throw std::invalid_argument("GGUF projection");
    for(int i=0;i<count;i++)part[i]={w[i].codes,w[i].norm,w[i].l.ggml,w[i].l.n,out[i],nullptr,w[i].l.n};
    ready=nullptr;
    project(x,m,w[0].l,part,count,scratch,bytes,false,st);
}
// Calls fn with the quantizer for m rows of k columns and the shares.
template<class F> static void prepare(int m,int k,void* scratch,F fn){
    if((m!=1&&m!=16)||k%256)throw std::invalid_argument("GGUF fused panel");
    int blocks=k/256;
    auto p=layout(scratch,blocks);
    auto shares=reinterpret_cast<Shares*>(static_cast<char*>(scratch)+shares_offset(blocks));
    if(m==1)fn(Quantizer<true>{p,blocks},shares);
    else fn(Quantizer<false>{p,blocks},shares);
    check(cudaGetLastError());
}
void Compute::norm(int m,bf* res,const bf* branch,const bf* post,const bf* pre,bf* x,bool last,
                   void* scratch,cudaStream_t st){
    prepare(m,6656,scratch,[&](auto q,Shares* shares){
        constexpr bool One=decltype(q)::one;
        target::float_norm<<<m,832,0,st>>>(res,branch,post,pre,x,last,Tail<One>{q,shares});
    });
    ready=x;rows=m;
}
void Compute::gather(int m,const target::Means& a,const bf* gate,bf* x,void* scratch,cudaStream_t st){
    prepare(m,a.heads*128,scratch,[&](auto q,Shares* shares){
        constexpr bool One=decltype(q)::one;
        attention_panel<One><<<m,a.heads*16,0,st>>>(a,gate,x,Tail<One>{q,shares});
    });
    ready=x;rows=m;
}
void Compute::measure(const Weight& w,float* out,cudaStream_t st){
    dispatch(w.l.ggml,[&](auto t){
        row_norms<decltype(t)::value><<<w.l.n/8,32,0,st>>>(w.codes,w.l.groups(),out);
    });
    check(cudaGetLastError());
}
Compute::Compute(cudaStream_t st){
    for(int type=0;type<64;type++)dispatch(type,[](auto t){
        constexpr int T=decltype(t)::value;
        check(cudaFuncSetAttribute(product128<T>,cudaFuncAttributeMaxDynamicSharedMemorySize,sizeof(Wide<T>)));
    });
    build_tables<<<1,256,0,st>>>();
    check(cudaGetLastError());
}
} // namespace glimmer::gguf
