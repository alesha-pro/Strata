#include "glimmer/draft/dflash_engine.hpp"
namespace glimmer::draft {
// [SAMPLED-DRAFT] walk-time snapshot of the candidate pool + chosen ids + q
// rows, filled by the walk kernel below (same TU, zero race).
__device__ WalkMirror g_walk_mirror;
__device__ unsigned g_choose_epoch=0;
cudaError_t walk_pool_snapshot(void* dst,cudaStream_t st){
    return cudaMemcpyFromSymbolAsync(dst,g_walk_mirror,sizeof(WalkMirror),0,
                                    cudaMemcpyDeviceToHost,st);
}
// [WATCH] 6 checkpoints x 64B: mirror pool c0..7 ids (32B) + mirror chain ids[0..7] (32B).
__device__ unsigned char g_watch[6*64];
__global__ void watch_mirror_kernel(int pt){
    int i=threadIdx.x;
    if(i<8)reinterpret_cast<int*>(g_watch+pt*64)[i]=g_walk_mirror.c[i].id;
    if(i<8)reinterpret_cast<int*>(g_watch+pt*64+32)[i]=g_walk_mirror.ids[i];
}
void watch_mirror(int pt,cudaStream_t st){
    watch_mirror_kernel<<<1,32,0,st>>>(pt);
}
cudaError_t watch_snapshot(void* dst,cudaStream_t st){
    return cudaMemcpyFromSymbolAsync(dst,g_watch,sizeof(g_watch),0,
                                    cudaMemcpyDeviceToHost,st);
}
__device__ float warp_sum(float x){
    for(int d=16;d;d>>=1)x+=__shfl_down_sync(0xffffffff,x,d);
    return x;
}
// One warp per scalar. BF16 operands, fixed FP32 tree then one BF16 rounding.
__global__ void projection(const B* x,const B* w,B* y,int n){
    int lane=threadIdx.x%32,j=blockIdx.x*8+threadIdx.x/32;
    float v=0;
    for(int k=lane;k<H;k+=32)v+=float(x[blockIdx.y*H+k])*float(w[j*H+k]);
    v=warp_sum(v);
    if(!lane)y[blockIdx.y*n+j]=B(v);
}
void project(const B* x,const B* w,B* y,int rows,int n,cudaStream_t stream){
    projection<<<dim3(n/8,rows),256,0,stream>>>(x,w,y,n);
}
__global__ void pairs(Selector w,const State* s,const Candidate* c,const B* gate,float* scores){
    int row=blockIdx.y,j=blockIdx.x*8+threadIdx.x/32,lane=threadIdx.x%32;
    int pred=row?c[(row-1)*16+j/16].id:s->anchor;
    Candidate succ=c[row*16+j%16];
    float v=0;
    for(int k=lane;k<256;k+=32){
        B a=B(float(w.predecessor[pred*256+k])*float(gate[row*256+k]));
        v+=float(a)*float(w.successor[succ.id*256+k]);
    }
    v=warp_sum(v);
    if(!lane)scores[row*256+j]=succ.score+float(B(v));
}
__global__ void choose(const State* s,const Candidate* c,const float* scores,int* ids,
                       const float* u,float* q,float walk_temp,const int* sampled){
    // *sampled==0: the original greedy walk, bit-identical. Otherwise SAMPLED:
    // per slot, softmax(reachable scores / walk_temp) over the 16 candidates,
    // one host-drawn uniform decides (candidates visited in id order for seed
    // stability, as llama.cpp's DFlash2 walk does), and the full probability
    // row is recorded for the host-side speculative verifier.
    int last=0;
    ids[0]=s->anchor;
    // [HEADDUMP] round markers: stage 1 = entered, 2 = loop done,
    // 3 = exit copies done (epoch increments only on full completion).
    g_walk_mirror.stage=1;
    g_walk_mirror.epoch=g_choose_epoch;
    const bool samp=sampled&&*sampled;
    for(int r=0;r<15;r++){
        auto a=scores+256*r+16*last;
        int best=0;
        for(int i=1;i<16;i++)if(a[i]>a[best]||(a[i]==a[best]&&c[i].id<c[best].id))best=i;
        if(!samp){
            ids[r+1]=c[best].id;
            for(int i=0;i<16;i++)g_walk_mirror.c[r*16+i].id=c[i].id;
            last=best;
        }else{
            float mx=a[best],sum=0;
            float p[16];
            for(int i=0;i<16;i++){p[i]=expf((a[i]-mx)/walk_temp);sum+=p[i];}
            float inv=1.0f/sum;
            float row[16];
            for(int i=0;i<16;i++)row[i]=p[i]*inv;
            // order candidate indices by token id, then walk the uniform down
            int order[16];
            for(int i=0;i<16;i++)order[i]=i;
            for(int i=1;i<16;i++){int k=order[i],j=i-1;
                while(j>=0&&c[order[j]].id>c[k].id){order[j+1]=order[j];j--;}
                order[j+1]=k;
            }
            float draw=u[r];
            int pick=best;
            for(int i=0;i<16;i++){draw-=row[order[i]];if(draw<=0){pick=order[i];break;}}
            ids[r+1]=c[pick].id;
            for(int i=0;i<16;i++)q[r*16+i]=row[i];
            // [SAMPLED-DRAFT] mirror the slot's candidate ids the walk itself
            // consumed, right as it consumes them. The host verifier maps q by
            // these ids; the live buf->candidates is clobbered before the host
            // can read it (2026-12-26, This_PC log.md).
            for(int i=0;i<16;i++)g_walk_mirror.c[r*16+i].id=c[i].id;
            last=pick;
        }
        c+=16;
    }
    // [SAMPLED-DRAFT] ids + qd are the walk's own writes (they survive the
    // round); mirror them at exit for one consistent host snapshot.
    g_walk_mirror.stage=2;
    for(int i=0;i<16;i++)g_walk_mirror.ids[i]=ids[i];
    for(int i=0;i<15*16;i++)g_walk_mirror.qd[i]=q[i];
    g_walk_mirror.stage=3;
    g_choose_epoch=g_walk_mirror.epoch+1;
}
void select(const Selector& w,const State* s,const Candidate* c,const B* h,B* gate,float* scores,int* ids,
            const float* u,float* q,float walk_temp,const int* sampled,cudaStream_t stream){
    project(h,w.projection,gate,15,256,stream);
    pairs<<<dim3(32,15),256,0,stream>>>(w,s,c,gate,scores);
    choose<<<1,1,0,stream>>>(s,c,scores,ids,u,q,walk_temp,sampled);
}
}
