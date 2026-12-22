#pragma once
#include "glimmer/kernels/attn_int8.cuh"
#include <cuda_fp16.h>

namespace glimmer::target {
// Place of element d in a partial mean. The four lanes of a query store
// 32 adjacent values at a time.
__host__ __device__ inline int mean_index(int d){return (d/16%2*2+d%16/8)*32+d/32*8+d%8;}
// Add the splits in order. The records of a vector start with the sum of
// earlier waves if there are any.
struct Total {float y[128],mass;};
constexpr int head=2;
static_assert(sizeof(Total)<=head*sizeof(Mean));
__device__ __forceinline__ Total* total(Mean* p){return reinterpret_cast<Total*>(p);}
__device__ __forceinline__ void add(float& y,float& mass,int d,int n,const Mean* p){
    d=mean_index(d);
    #pragma unroll 4
    for(int i=0;i<n;i++){
        float m=p[i].mass;
        if(m){y=fmaf(__half2float(__ushort_as_half(p[i].y[d])),m,y);mass+=m;}
    }
}
// Elements d..d+7 of row h of the gated output.
__device__ inline uint4 gated_mean(const Means& a,size_t h,int d,const B* gate){
    auto p=a.p+h*a.stride;
    float y[8]={},mass=0;
    if(!a.first){
        #pragma unroll
        for(int j=0;j<8;j++)y[j]=total(p)->y[d+j];
        mass=total(p)->mass;p+=head;
    }
    int at=mean_index(d)/8;
    #pragma unroll 4
    for(int i=0;i<a.n;i++){
        float m=p[i].mass;
        if(!m)continue;
        uint4 v=reinterpret_cast<const uint4*>(p[i].y)[at];
        #pragma unroll
        for(int j=0;j<8;j++)y[j]=fmaf(__half2float(reinterpret_cast<const half*>(&v)[j]),m,y[j]);
        mass+=m;
    }
    uint4 g=*reinterpret_cast<const uint4*>(gate+h*128+d),z;
    #pragma unroll
    for(int j=0;j<8;j++){
        float sig=float(B(1.f/(1.f+expf(-float(reinterpret_cast<const B*>(&g)[j])))));
        reinterpret_cast<B*>(&z)[j]=B(float(B(y[j]/mass))*sig);
    }
    return z;
}
}
