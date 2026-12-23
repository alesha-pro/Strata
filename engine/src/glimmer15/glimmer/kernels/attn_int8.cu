#include "glimmer/kernels/attn_mean.cuh"
#include <algorithm>
#include <cuda_fp16.h>
#include <stdexcept>
#include <type_traits>

namespace glimmer::target {
namespace {
using U=unsigned;
#define D __device__ __forceinline__
D void imma(int (&d)[4],const uint4& a,U x,U y,bool first){
    if(first)asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%10,%10,%10};"
        :"=r"(d[0]),"=r"(d[1]),"=r"(d[2]),"=r"(d[3])
        :"r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"r"(x),"r"(y),"r"(0));
    else asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        :"+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3])
        :"r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"r"(x),"r"(y));
}
// Probabilities are unsigned. Sums start at the bits of 1.5*2^23, so that
// they are floats offset by that number.
constexpr float offset=12582912.f;
D void imma_u8(int (&d)[4],const uint4& a,U x,U y,bool first){
    if(first)asm("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%10,%10,%10};"
        :"=r"(d[0]),"=r"(d[1]),"=r"(d[2]),"=r"(d[3])
        :"r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"r"(x),"r"(y),"r"(__float_as_int(offset)));
    else asm("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        :"+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3])
        :"r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"r"(x),"r"(y));
}
D float exp2(float x){float y;asm("ex2.approx.ftz.f32 %0,%1;":"=f"(y):"f"(x));return y;}
D float rcp(float x){float y;asm("rcp.approx.ftz.f32 %0,%1;":"=f"(y):"f"(x));return y;}
D U prmt(U a,U b,U s){U y;asm("prmt.b32 %0,%1,%2,%3;":"=r"(y):"r"(a),"r"(b),"r"(s));return y;}
D void copy16(void* dst,const void* src){
    asm volatile("cp.async.cg.shared.global [%0],[%1],16;"
        ::"r"(U(__cvta_generic_to_shared(dst))),"l"(src):"memory");
}
// Codes are ordered so that the 32 lanes of a load use different banks of
// shared memory. Odd keys swap the halves of every 32 columns.
__host__ __device__ int key_index(int s,int d){return d^s%2*16;}
// An IMMA lane (r,t) reads eight values of one column. It keeps the keys
// whose scores it computed, 2t and 2t+1 of every eight, and column j of
// its sixteen.
__host__ __device__ int value_index(int s,int d){
    int r=d/16,j=d%16,t=s%8/2;
    return j/2*512+(r*4+t)*16+j%2*8+s/8*2+s%2;
}
// Normalize one query, key or value and write it as symmetric 8-bit codes
// over the BF16 input (query) or into the cache.
struct Query {signed char code[128];float scale;int pad[31];};
static_assert(sizeof(Query)==128*sizeof(B));
template<class F> D float fold(float x,F f){
    #pragma unroll
    for(int d=16;d;d>>=1)x=f(x,__shfl_xor_sync(~0u,x,d));
    return x;
}
// Write 4-bit values, returns their scale. Lane l holds columns l+32*j.
D float pack(const float (&x)[4],unsigned char* codes,unsigned char* steps){
    int l=threadIdx.x%32;
    float m=fmaxf(fmaxf(fabsf(x[0]),fabsf(x[1])),fmaxf(fabsf(x[2]),fabsf(x[3])));
    float scale=fmaxf(fold(m,[](float a,float b){return fmaxf(a,b);}),1e-12f)*(1.f/112),inv=1.f/scale;
    #pragma unroll
    for(int j=0;j<4;j++){
        float y=x[j]*inv,p=fabsf(y);
        #pragma unroll
        for(int i=1;i<8;i*=2)p=fmaxf(p,__shfl_xor_sync(~0u,p,i));
        int step=min(max(int(ceilf(p*(1.f/7)-1e-4f)),1),16)-1,at=l+32*j;
        int c=min(max(__float2int_rn(y/float(step+1)),-7),7)+8;
        c|=__shfl_xor_sync(~0u,c,4)<<4;
        if(!(l&4))codes[at/8*4+at%4]=c;
        step|=__shfl_xor_sync(~0u,step,8)<<4;
        if(!(l%16))steps[at/16]=step;
    }
    return scale;
}
template<bool Packed> __global__ void encode(Attention a,B* q,const B* k,const B* v){
    int r=blockIdx.y,l=threadIdx.x%32,h=4*blockIdx.x+threadIdx.x/32,g=h-a.heads;
    if(*a.error||g>=a.groups())return;
    int t=*a.pos+r;
    bool query=g<0;
    auto src=query?q+(r*a.heads+h)*128:k+(r*a.groups()+g)*128;
    float x[4],sum=0;
    #pragma unroll
    for(int j=0;j<4;j++){x[j]=float(src[l+32*j]);sum=fmaf(x[j],x[j],sum);}
    float inv=1.f/sqrtf(fold(sum,[](float a,float b){return a+b;})*(1.f/128)+1e-5f);
    #pragma unroll
    for(int j=0;j<4;j++)x[j]*=query?inv*3.87f:inv;
    if(!a.global)
        #pragma unroll
        for(int j=0;j<2;j++){
            float angle=t*(1.f/powf(500000.f,(l+j*32)/64.f)),sn,cs;
            sincosf(angle,&sn,&cs);
            float u=x[j],w=x[j+2];
            x[j]=u*cs-w*sn;
            x[j+2]=w*cs+u*sn;
        }
    auto peak=[&](const float (&x)[4]){
        float m=fmaxf(fmaxf(fabsf(x[0]),fabsf(x[1])),fmaxf(fabsf(x[2]),fabsf(x[3])));
        return fmaxf(fold(m,[](float a,float b){return fmaxf(a,b);}),1e-12f)*(1.f/127);
    };
    float scale=peak(x);
    inv=1.f/scale;
    if(query){
        auto& out=reinterpret_cast<Query*>(q)[r*a.heads+h];
        #pragma unroll
        for(int j=0;j<4;j++)out.code[l+32*j]=__float2int_rn(x[j]*inv);
        // Scores are powers of two: log2(e) / sqrt(128).
        if(!l)out.scale=scale*0.12751743f;
        return;
    }
    auto& out=*a.ptr<std::conditional_t<Packed,KVPacked,KVBlock>>(t,g);
    int s=t%32;
    #pragma unroll
    for(int j=0;j<4;j++){
        out.k[s][key_index(s,l+32*j)]=__float2int_rn(x[j]*inv);
        x[j]=float(v[(r*a.groups()+g)*128+l+32*j]);
    }
    if(!l)out.scale[s/2][s%2]=scale;
    if constexpr(Packed)scale=pack(x,out.v[s],out.steps[s]);
    else{
        scale=peak(x);
        inv=1.f/scale;
        #pragma unroll
        for(int j=0;j<4;j++)out.v[value_index(s,l+32*j)]=__float2int_rn(x[j]*inv);
    }
    if(!l){out.scale[s/2][2+s%2]=log2f(scale);out.inverse[s]=1.f/scale;}
}
// (c-8)*step for eight 4-bit codes, bytes modulo 256.
D uint2 expand(U x,U step){
    constexpr U H=0x80808080;
    U c=8*step*0x01010101;
    auto minus=[&](U y){return ((y|H)-(c&~H))^((y^~c)&H);};
    return {minus((x&0x0f0f0f0f)*step),minus(((x>>4)&0x0f0f0f0f)*step)};
}
D void transpose(U (&x)[4]){
    U a=prmt(x[0],x[1],0x5140),b=prmt(x[2],x[3],0x5140),c=prmt(x[0],x[1],0x7362),d=prmt(x[2],x[3],0x7362);
    x[0]=prmt(a,b,0x5410);x[1]=prmt(a,b,0x7632);x[2]=prmt(c,d,0x5410);x[3]=prmt(c,d,0x7632);
}
// All threads of the CTA expand 64 positions.
D void unpack(const KVPacked* in,KVBlock* out){
    for(int i=threadIdx.x;i<512;i+=blockDim.x)
        reinterpret_cast<uint4*>(out[i/256].k)[i%256]=reinterpret_cast<const uint4*>(in[i/256].k)[i%256];
    // Eight columns of the eight positions that share words, see value_index().
    for(int i=threadIdx.x;i<128;i+=blockDim.x){
        int b=i/64,t=i%4,w=i/4%16;
        U x[2][2][4]; // [columns 0-3 or 4-7][positions 0-3 or 4-7]
        #pragma unroll
        for(int p=0;p<8;p++){
            int s=2*t+p%2+p/2*8;
            U step=((in[b].steps[s][w/2]>>(w%2*4))&15)+1;
            uint2 y=expand(reinterpret_cast<const U*>(in[b].v[s])[w],step);
            x[0][p/4][p%4]=y.x;x[1][p/4][p%4]=y.y;
        }
        #pragma unroll
        for(int j=0;j<2;j++){
            transpose(x[j][0]);transpose(x[j][1]);
            #pragma unroll
            for(int e=0;e<4;e+=2)
                *reinterpret_cast<uint4*>(out[b].v+(w%2*4+2*j+e/2)*512+(w/2*4+t)*16)=
                    {x[j][0][e],x[j][1][e],x[j][0][e+1],x[j][1][e+1]};
        }
    }
    for(int i=threadIdx.x;i<48;i+=blockDim.x)
        reinterpret_cast<uint4*>(out[i/24].scale)[i%24]=reinterpret_cast<const uint4*>(in[i/24].scale)[i%24];
}
// A warp owns sixteen queries of one KV group, all heads of a row first.
// Eight warps share the staged keys and values. Tiles of 64 positions run
// in order. Every tile scales its probabilities to 8 bits by the largest
// product of probability and value scale of the query. Warps without queries
// only help to expand 4-bit blocks.
constexpr int tile=64,crowd=8;
template<bool Packed> __global__ __launch_bounds__(32*crowd,2) void attend(Attention a,int rows,const Query* q,Mean* out,int stride){
    using Block=std::conditional_t<Packed,KVPacked,KVBlock>;
    __shared__ __align__(16) KVBlock stage[Packed?1:2][2];
    __shared__ __align__(16) KVPacked compact[Packed?2:1];
    __shared__ uint4 codes[crowd][3][32];
    __shared__ float2 masses[crowd][32];
    int warp=threadIdx.x/32,warps=blockDim.x/32,l=threadIdx.x%32,r=l/4,t=l%4;
    int g=blockIdx.y,size=a.size(),row=size==16?4:3,count=rows*size,base=(blockIdx.z*warps+warp)*16;
    // Lanes hold queries base+r and base+r+8. A short last warp repeats query 0.
    const bool idle=Packed&&base>=count;
    // Cheap to compute again, so the index does not occupy registers.
    auto index=[&](int i){
        int n;
        asm volatile("mov.u32 %0,%1;":"=r"(n):"r"(threadIdx.x));
        n=base+n%32/4+8*i;
        return n<count?n:-1;
    };
    int from=blockIdx.z*warps*16>>row,last=min(rows,((blockIdx.z+1)*warps*16+size-1)>>row)-1;
    int pos=*a.pos,split=a.split;
    int low=a.global?0:max(0,pos+from-(window-1));
    int start=low/split*split+(a.first+int(blockIdx.x))*split,end=min(start+split,pos+last+1);
    start=max(start,low/tile*tile);
    auto record=[&](int n)->Mean&{
        return out[size_t((n>>row)*a.heads+g*size+n%size)*stride+blockIdx.x];
    };
    if(start>=end||*a.error){
        #pragma unroll
        for(int i=0;i<2;i++)if(int n=index(i);n>=0&&!t)record(n).mass=0;
        return;
    }
    auto fetch=[&](int at,int k){
        for(int b=0;b<2;b++){
            auto src=reinterpret_cast<const uint4*>(a.ptr<const Block>(at+32*b,g));
            uint4* dst;
            if constexpr(Packed)dst=reinterpret_cast<uint4*>(compact+b);
            else dst=reinterpret_cast<uint4*>(&stage[k][b]);
            for(int i=threadIdx.x;i<int(sizeof(Block)/16);i+=blockDim.x)copy16(dst+i,src+i);
        }
    };
    fetch(start,0);
    asm volatile("cp.async.commit_group;":::"memory");
    // Most of the query codes wait in shared memory: registers are short.
    float scale[2];
    uint4 query[4];
    #pragma unroll
    for(int i=0;i<2;i++){
        int n=max(index(i),0);
        auto& z=q[(n>>row)*a.heads+g*size+n%size];
        auto w=reinterpret_cast<const U*>(z.code+32*t);
        #pragma unroll
        for(int j=0;j<4;j++){
            if(i){query[j].y=w[2*j];query[j].w=w[2*j+1];}
            else{query[j].x=w[2*j];query[j].z=w[2*j+1];}
        }
        scale[i]=z.scale;
    }
    #pragma unroll
    for(int j=0;j<3;j++)codes[warp][j][l]=query[1+j];
    float acc[16][4]={},total[2]={};
    masses[warp][l]={};
    int even=r*128+t*32+r%2*16,odd=even^16;
    #pragma unroll 1
    for(int at=start,k=0;at<end;at+=tile,k^=!Packed){
        if constexpr(Packed){
            asm volatile("cp.async.wait_all;":::"memory");
            __syncthreads();
            unpack(compact,stage[0]);
            __syncthreads();
            if(at+tile<end)fetch(at+tile,0);
            asm volatile("cp.async.commit_group;":::"memory");
        }else{
            if(at+tile<end)fetch(at+tile,k^1);
            asm volatile("cp.async.commit_group; cp.async.wait_group 1;":::"memory");
            __syncthreads();
        }
        if(idle){__syncthreads();continue;}
        // Scores of keys 2t and 2t+1 of every eight.
        #pragma unroll
        for(int j=0;j<3;j++)query[1+j]=codes[warp][j][l];
        float u[8][4],peak[2]={};
        #pragma unroll
        for(int o=0;o<8;o++){
            auto& b=stage[k][o/4];
            int key=o%4*8;
            uint4 x=*reinterpret_cast<const uint4*>(b.k[key]+even);
            uint4 y=*reinterpret_cast<const uint4*>(b.k[key]+odd);
            int d[4];
            imma(d,query[0],x.x,x.y,true);imma(d,query[1],x.z,x.w,false);
            imma(d,query[2],y.x,y.y,false);imma(d,query[3],y.z,y.w,false);
            float4 s=*reinterpret_cast<const float4*>(b.scale[key/2+t]);
            #pragma unroll
            for(int z=0;z<4;z++)u[o][z]=fmaf(float(d[z])*(z%2?s.y:s.x),scale[z/2],z%2?s.w:s.z);
        }
        // Future keys, and those that left the window of a row.
        if(at+tile>pos+from+1||(!a.global&&at<=pos+last-window)){
            U past[2],reach=a.global?1u<<31:window;
            #pragma unroll
            for(int i=0;i<2;i++)past[i]=pos+(max(index(i),0)>>row)-at-2*t;
            #pragma unroll
            for(int o=0;o<8;o++)
                #pragma unroll
                for(int z=0;z<4;z++)if(past[z/2]-(o*8+z%2)>=reach)u[o][z]=-1e30f;
        }
        // Queries and keys are normalized, so the exponentials fit a float.
        float2 sum=masses[warp][l];
        float mass[2]={sum.x,sum.y};
        #pragma unroll
        for(int o=0;o<8;o++){
            float2 v=*reinterpret_cast<const float2*>(stage[k][o/4].inverse+o%4*8+2*t);
            #pragma unroll
            for(int z=0;z<4;z++){
                float w=u[o][z]=exp2(u[o][z]);
                mass[z/2]=fmaf(w,z%2?v.y:v.x,mass[z/2]);
                peak[z/2]=fmaxf(peak[z/2],w);
            }
        }
        masses[warp][l]={mass[0],mass[1]};
        float factor[2];
        uint4 p[2];
        #pragma unroll
        for(int i=0;i<2;i++){
            peak[i]=fmaxf(peak[i],__shfl_xor_sync(~0u,peak[i],1));
            peak[i]=fmaxf(peak[i],__shfl_xor_sync(~0u,peak[i],2));
            // Zero if the tile is masked. It then leaves the sums as they are,
            // so rows of different launches may skip it or not.
            factor[i]=peak[i]*(1.f/255);
            total[i]+=factor[i];
            float inv=rcp(factor[i]);
            // The low byte of the sum is the rounded code.
            #pragma unroll
            for(int o=0;o<16;o++)u[o/2][2*i+o%2]=fmaf(u[o/2][2*i+o%2],inv,offset);
        }
        #pragma unroll
        for(int b=0;b<2;b++)
            #pragma unroll
            for(int i=0;i<2;i++){
                U w[2];
                #pragma unroll
                for(int j=0;j<2;j++){
                    auto byte=[&](int o,int z){return __float_as_uint(u[4*b+2*j+o][2*i+z]);};
                    w[j]=prmt(prmt(byte(0,0),byte(0,1),0x0040),prmt(byte(1,0),byte(1,1),0x0040),0x5410);
                }
                if(i){p[b].y=w[0];p[b].w=w[1];}else{p[b].x=w[0];p[b].z=w[1];}
            }
        #pragma unroll
        for(int j=0;j<16;j+=2){
            auto x=*reinterpret_cast<const uint4*>(stage[k][0].v+l*16+256*j);
            auto y=*reinterpret_cast<const uint4*>(stage[k][1].v+l*16+256*j);
            int d[2][4];
            imma_u8(d[0],p[0],x.x,x.y,true);imma_u8(d[1],p[0],x.z,x.w,true);
            imma_u8(d[0],p[1],y.x,y.y,false);imma_u8(d[1],p[1],y.z,y.w,false);
            #pragma unroll
            for(int i=0;i<2;i++)
                #pragma unroll
                for(int z=0;z<4;z++)acc[j+i][z]=fmaf(__int_as_float(d[i][z]),factor[z/2],acc[j+i][z]);
        }
        __syncthreads();
    }
    float mass[2]={masses[warp][l].x,masses[warp][l].y};
    #pragma unroll
    for(int i=0;i<2;i++)if(int n=index(i);n>=0){
        auto& z=record(n);
        mass[i]+=__shfl_xor_sync(~0u,mass[i],1);
        mass[i]+=__shfl_xor_sync(~0u,mass[i],2);
        if(!t)z.mass=mass[i];
        float inv=rcp(mass[i]),shift=total[i]*-offset*inv;
        #pragma unroll
        for(int c=0;c<4;c++){
            half2 y[4];
            #pragma unroll
            for(int e=0;e<4;e++){
                auto mean=[&](int j){return fmaf(acc[c%2*8+2*e+j][2*i+c/2],inv,shift);};
                y[e]=__floats2half2_rn(mean(0),mean(1));
            }
            reinterpret_cast<uint4*>(z.y)[c*4+t]=*reinterpret_cast<const uint4*>(y);
        }
    }
}
// Stage only live host blocks. The grid and addresses are fixed for graph
// capture; position and the number of blocks are read at replay time.
template<class Block> __global__ void stage_host(Attention a,int rows){
    if(*a.error)return;
    int end=min((a.capacity+63)/64*64,(*a.pos+rows+63)/64*64);
    size_t positions=size_t(max(0,end-a.gpu_positions));
    size_t words=positions/32*a.groups()*(sizeof(Block)/sizeof(uint4));
    const auto src=static_cast<const uint4*>(a.host_kv);
    auto dst=static_cast<uint4*>(a.staging);
    for(size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;i<words;i+=size_t(gridDim.x)*blockDim.x)
        dst[i]=src[i];
}
__global__ void gather(int n,int stride,bool first,Mean* p){
    int d=threadIdx.x;
    p+=size_t(blockIdx.x)*stride;
    float y=0,mass=0;
    if(!first){y=total(p)->y[d];mass=total(p)->mass;}
    add(y,mass,d,n,p+head);
    __syncthreads();
    total(p)->y[d]=y;
    if(!d)total(p)->mass=mass;
}
__global__ void finish(Means a,const B* gate,B* out){
    int d=threadIdx.x%16*8;
    size_t h=blockIdx.x*size_t(blockDim.x/16)+threadIdx.x/16;
    *reinterpret_cast<uint4*>(out+h*128+d)=gated_mean(a,h,d,gate);
}
void check(cudaError_t e){if(e)throw std::runtime_error(cudaGetErrorString(e));}
} // namespace

void attention8(Attention a,int rows,B* q,const B* k,const B* v,const B* gate,B* out,
                Mean* p,int cells,cudaStream_t st,const Gather& gather_all){
    int vectors=rows*a.heads,count=rows*a.size();
    dim3 vectors4((a.heads+a.groups()+3)/4,rows);
    if(a.packed)encode<true><<<vectors4,128,0,st>>>(a,q,k,v);
    else encode<false><<<vectors4,128,0,st>>>(a,q,k,v);
    if(!out)return check(cudaGetLastError());
    if(a.host_kv&&a.staging&&a.capacity>a.gpu_positions){
        if(a.packed)stage_host<KVPacked><<<1024,256,0,st>>>(a,rows);
        else stage_host<KVBlock><<<1024,256,0,st>>>(a,rows);
        a.host_kv=a.staging;
    }
    int warps=std::min((count+15)/16,crowd),teams=(count+16*warps-1)/(16*warps),n=a.splits();
    if(a.packed)warps=std::max(warps,4);
    auto launch=[&](int splits,int stride,Mean* to){
        dim3 grid(splits,a.groups(),teams);
        auto z=reinterpret_cast<const Query*>(q);
        if(a.packed)attend<true><<<grid,32*warps,0,st>>>(a,rows,z,to,stride);
        else attend<false><<<grid,32*warps,0,st>>>(a,rows,z,to,stride);
    };
    auto last=[&](Means m){
        if(!gather_all||!gather_all(m))finish<<<vectors/8,128,0,st>>>(m,gate,out);
    };
    int room=cells/vectors;
    if(n<=room){
        launch(n,n,p);
        last({p,a.heads,n,n,true});
    }else{
        int wave=room-head;
        if(wave<1)throw std::invalid_argument("attention workspace");
        for(;;a.first+=wave){
            int m=std::min(wave,n-a.first);
            launch(m,room,p+head);
            if(a.first+m<n)gather<<<vectors,128,0,st>>>(m,room,!a.first,p);
            else{last({p,a.heads,m,room,false});break;}
        }
    }
    check(cudaGetLastError());
}
} // namespace glimmer::target
