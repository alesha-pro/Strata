#pragma once
#include "norm_internal.cuh"
namespace glimmer::target {
// Float output only, one CTA per row. 832 threads hold eight values each, so
// every array is a single vector load.
__device__ inline float row_rms(float sum,float eps){
    __shared__ float part[32];
    for(int d=16;d;d/=2)sum+=__shfl_xor_sync(~0u,sum,d);
    int i=threadIdx.x;
    if(i%32==0)part[i/32]=sum;
    __syncthreads();
    int w=i%32;
    sum=w<26?part[w]:0.f;
    for(int d=16;d;d/=2)sum+=__shfl_xor_sync(~0u,sum,d);
    __syncthreads();
    return rsqrtf(sum/6656+eps);
}
struct Keep {
    __device__ void operator()(const uint4&)const{}
};
struct alignas(16) V {B x[8];};
// The eight values of a thread. branch is null for a residual without one.
// Every caller uses the same sums, so their results are equal bit for bit.
__device__ inline uint4 norm_word(uint4* res,const uint4* branch,const B* post,const B* pre,bool final){
    auto at=[](const void* p){V v;*reinterpret_cast<uint4*>(&v)=*reinterpret_cast<const uint4*>(p);return v;};
    int i=threadIdx.x*8;
    V x=at(res),before=at(pre+i);
    float sum=0;
    if(branch){
        V y=at(branch),after=at(post+i);
        #pragma unroll
        for(int j=0;j<8;j++)sum+=float(y.x[j])*float(y.x[j]);
        float inv=row_rms(sum,1e-8f);
        sum=0;
        #pragma unroll
        for(int j=0;j<8;j++)
            x.x[j]=B(float(x.x[j])+float(B(float(y.x[j])*inv*float(B(float(after.x[j])+1.f)))));
        *res=*reinterpret_cast<uint4*>(&x);
    }
    #pragma unroll
    for(int j=0;j<8;j++)sum+=float(x.x[j])*float(x.x[j]);
    float inv=row_rms(sum,1e-5f);
    #pragma unroll
    for(int j=0;j<8;j++)x.x[j]=B(float(x.x[j])*inv*float(B(float(before.x[j])+(final?0.f:1.f))));
    return *reinterpret_cast<uint4*>(&x);
}
// Next receives the eight output values of each thread.
template<class Next>
__global__ void float_norm(B* res,const B* branch,const B* post,const B* pre,B* out,bool final,Next next){
    size_t at=size_t(blockIdx.x)*6656+8*threadIdx.x;
    uint4 bits=norm_word(reinterpret_cast<uint4*>(res+at),branch?reinterpret_cast<const uint4*>(branch+at):nullptr,post,pre,final);
    *reinterpret_cast<uint4*>(out+at)=bits;
    next(bits);
}
}
