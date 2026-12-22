#pragma once
// Attention over more KV splits than the partial-softmax workspace holds.
// A 256K context has up to a thousand splits per row and head, 8 GiB of
// records for a wide prefill. Take the splits in waves instead and fold
// each wave into record zero, a running (max, mass, numerator) triple.
#include "attn_prep.cuh"
#include <math_constants.h>
#include <stdexcept>

namespace glimmer::target {
struct Waves {
    int splits,room; // total, and per wave
    int merged,stride; // records left for combine() per row and head
};
// Prefer longer splits over more waves while every SM still has work.
inline Waves waves(Cache c,int rows,int& chunk){
    int room=c.cells/(rows*c.heads);
    if(room<2)throw std::invalid_argument("attention workspace");
    while(splits(c,chunk)>room&&chunk<4096)chunk*=2;
    int n=splits(c,chunk);
    if(n<=room)return {n,n,n,n};
    return {n,room-1,1,room};
}
static __global__ void fold(int n,bool first,int stride,Partial* p){
    int d=threadIdx.x;
    p+=size_t(blockIdx.x)*stride;
    float peak=-CUDART_INF_F;
    int from=first?1:0;
    for(int i=from;i<=n;i++)if(p[i].mass)peak=fmaxf(peak,p[i].peak);
    float y=0,mass=0;
    for(int i=from;i<=n;i++){
        float m=p[i].mass;
        if(!m)continue;
        float w=expf(p[i].peak-peak);
        y=fmaf(p[i].y[d],w,y);
        mass=fmaf(m,w,mass);
    }
    __syncthreads();
    p[0].y[d]=y;
    if(!d){p[0].peak=peak;p[0].mass=mass;}
}
template<class Launch>
void fold_waves(Cache c,int rows,int,const Waves& w,Partial* p,cudaStream_t st,Launch launch){
    if(w.merged>1||w.splits==1){launch(c,w.splits,p);return;}
    c.stride=w.stride;
    for(int i=0;i<w.splits;i+=w.room){
        int n=w.splits-i<w.room?w.splits-i:w.room;
        c.first=i;
        launch(c,n,p+1);
        fold<<<rows*c.heads,128,0,st>>>(n,!i,w.stride,p);
    }
}
}
