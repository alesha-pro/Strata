// SPDX-License-Identifier: MIT
// A single graph node for a verify window. All CTAs reside on the GPU for
// the lifetime of the launch. No device work queue survives a graph replay.
namespace reuse {
struct Plan {
    int count;
    Tile jobs[8*K];
    int pairs[8*K*8];
    Q8 x[8*B], hidden[8*K*B];
    float partial[8*K*D];
};

// Partition by physical slot, not by router ID. A hot expert can be absent
// for some tokens of the same verify window after a cache transition.
__device__ inline void plan(Plan* p, ExpertGroup w, const int* ids, const int* map, int n, int batch) {
    const int l = threadIdx.x%32;
    const int i = batch*8+threadIdx.x/32;
    if (i>=n) return;
    const int e = slot(w,ids,map,i);
    if (e<0) return;
    int count = 0;
    for (int base=0;base<n;base+=32) {
        const int j=base+l;
        unsigned hit=__ballot_sync(~0u,j<n && ids[j]==ids[i] && slot(w,ids,map,j)==e);
        if (!hit) continue;
        if (base+__ffs(hit)-1<i) return;
        if (hit&(1u<<l))
            p->pairs[8*i+count+__popc(hit&((1u<<l)-1))]=j;
        count+=__popc(hit);
    }
    // Limit register pressure for a hot expert. A job always covers
    // at least one distinct pick, so the existing capacity is sufficient.
    if (!l) for (int j=0;j<count;j+=4)
        p->jobs[atomicAdd(&p->count,1)]={e,8*i+j,min(4,count-j)};
}

// Decode a full activation block. IQ signs already exist as eight
// independent byte masks. All grid magnitudes are nonzero, so adding
// one to each complemented byte cannot carry into the next byte.
struct Block {
    Codes lo, hi;
};

struct Tables {
    uint64_t signs[128];
    union {
        uint64_t iq2[256];
        unsigned iq3[256];
    };
};

template<int T>
__device__ __forceinline__ Block unpack(Ptr row, int k, const Tables& lut) {
    Ptr p = row + (k/8)*block_bytes(T);
    int i = k%8;
    Block v{};
    if constexpr (T==16 || T==18) {
        unsigned bits = u32(p + (T==16 ? 6+8*i : 66+4*i));
        v.lo.d = v.hi.d = fp(p)*(1+2*(bits>>28))*(T==16 ? .125f : .25f);
        // IQ block strides only guarantee halfword alignment. Read
        // two indices at once and keep all four lookups in registers.
        Ptr q = p+2+8*i;
        const unsigned idx0 = u32(q);
        const unsigned idx1 = T==18 ? u32(q+4) : 0;
        #pragma unroll
        for (int a=0;a<4;++a) {
            uint64_t mask = lut.signs[(bits>>(7*a))&127];
            uint64_t mag;
            if constexpr (T==16) mag=lut.iq2[(idx0>>(8*a))&255];
            else {
                unsigned pair = (a<2 ? idx0 : idx1)>>(16*(a%2));
                mag=lut.iq3[pair&255] | (uint64_t(lut.iq3[(pair>>8)&255])<<32);
            }
            #pragma unroll
            for (int n=0;n<2;++n) {
                unsigned sign = unsigned(mask>>(32*n));
                unsigned x = unsigned(mag>>(32*n));
                (a<2 ? v.lo : v.hi).q[2*(a%2)+n]=(x^sign)+(sign&0x01010101u);
            }
        }
    } else if constexpr (T==11) {
        #pragma unroll
        for (int h=0;h<2;++h) {
            int j=2*i+h;
            int sc=((p[96+j%8]>>(4*(j/8)))&15) | (((p[104+j%4]>>(2*(j/4)))&3)<<4);
            Codes& v16=h ? v.hi : v.lo;
            v16.d=fp(p+108)*(sc-32);
            #pragma unroll
            for (int a=0;a<4;++a) {
                int off=16*h+4*a;
                unsigned lo=(u32(p+32+32*(i/4)+off)>>(2*(i%4)))&0x03030303u;
                unsigned neg=(~u32(p+off)>>i)&0x01010101u;
                v16.q[a]=lo | (neg*252u);
            }
        }
    } else if constexpr (T==12) {
        Ptr s=p+4;
        int sc=i<4 ? s[i]&63 : (s[i+4]&15)|((s[i-4]>>6)<<4);
        int mn=i<4 ? s[i+4]&63 : (s[i+4]>>4)|((s[i]>>6)<<4);
        v.lo.d=v.hi.d=fp(p)*sc;
        v.lo.bias=-fp(p+2)*mn;
        #pragma unroll
        for (int a=0;a<8;++a)
            (a<4 ? v.lo : v.hi).q[a%4]=(u32(p+16+32*(i/2)+4*a)>>(4*(i%2)))&0x0f0f0f0fu;
    } else {
        v.lo=read16<T>(row,k*32);
        v.hi=read16<T>(row,k*32+16);
    }
    return v;
}

template<int T,bool GU,int N>
__device__ __forceinline__ void rows(Tile tile, const int* pairs, Ptr a, Ptr b,
        const Q8* x, Q8* hidden, float* parts, float clamp, float* tmp, int feature, const Tables& lut) {
    int t=threadIdx.x, lane=t%8, r=feature*32+t/8;
    constexpr int stride=6*block_bytes(T);
    float g[N]={},u[N]={};
    #pragma unroll 1
    for (int k=lane;k<B;k+=8) {
        Block gate=unpack<T>(a+r*stride,k,lut), up{};
        if constexpr (GU) up=unpack<T>(b+r*stride,k,lut);
        #pragma unroll
        for (int j=0;j<N;j++) if (j<tile.count) {
            int p=pairs[tile.start+j];
            const Q8& q=x[(GU?p/K:p)*B+k];
            float d=__half2float(q.d),s=__half2float(q.sum);
            // Fix the order of contraction for single- and multi-column paths.
            // Otherwise NVCC can choose different FMAs after unrolling the verify loop.
            float gd=__fadd_rn(dot16(gate.lo,q,0),dot16(gate.hi,q,1));
            g[j]=__fmaf_rn(d,gd,__fmaf_rn(gate.lo.bias,s,g[j]));
            if constexpr (GU) {
                float ud=__fadd_rn(dot16(up.lo,q,0),dot16(up.hi,q,1));
                u[j]=__fmaf_rn(d,ud,__fmaf_rn(up.lo.bias,s,u[j]));
            }
        }
    }
    #pragma unroll
    for (int j=0;j<N;j++) if (j<tile.count) {
        int p=pairs[tile.start+j];
        #pragma unroll
        for (int i=4;i;i/=2) {
            g[j]+=__shfl_xor_sync(~0u,g[j],i);
            if constexpr (GU) u[j]+=__shfl_xor_sync(~0u,u[j],i);
        }
        if (!lane) {
            if constexpr (GU) tmp[j*32+t/8]=activate(g[j],u[j],clamp);
            else parts[p*D+r]=g[j];
        }
    }
    if constexpr (GU) {
        __syncthreads();
        for (int j=t/32;j<tile.count;j+=8) {
            int p=pairs[tile.start+j];
            pack(tmp[j*32+t%32],hidden+p*B+feature);
        }
    }
}

template<int T,bool GU>
__device__ __forceinline__ void execute(Plan* p, ExpertGroup w, float* parts, float clamp, float* tmp, const Tables& lut) {
    const int nt=p->count*B;
    for (int k=blockIdx.x;k<nt;k+=gridDim.x) {
        const Tile job=p->jobs[k/B];
        const Ptr a=GU ? Ptr(w.gate)+w.gate_stride*job.slot : Ptr(w.down)+w.down_stride*job.slot;
        const Ptr b=Ptr(w.up)+w.up_stride*job.slot;
        const Q8* x=GU ? p->x : p->hidden;
        const int f=k%B;
        if (job.count==1)
            rows<T,GU,1>(job,p->pairs,a,b,x,p->hidden,parts,clamp,tmp,f,lut);
        else if (job.count==2)
            rows<T,GU,2>(job,p->pairs,a,b,x,p->hidden,parts,clamp,tmp,f,lut);
        else
            rows<T,GU,4>(job,p->pairs,a,b,x,p->hidden,parts,clamp,tmp,f,lut);
        if constexpr (GU) __syncthreads();
    }
}

template<int G,int H>
__global__ __launch_bounds__(256,3) void persistent(ExpertGroup w, const int* ids, const int* map,
        const float* x, const float* weights, float* y, float* parts, int m, float clamp, Plan* p) {
    const auto grid=cooperative_groups::this_grid();
    __shared__ float tmp[4*32];
    __shared__ Tables lut;
    if constexpr (G==16 || G==18) {
        if (threadIdx.x<128) lut.signs[threadIdx.x]=ksigns64[threadIdx.x];
        if constexpr (G==16) lut.iq2[threadIdx.x]=iq2xxs_grid[threadIdx.x];
        else lut.iq3[threadIdx.x]=iq3xxs_grid[threadIdx.x];
    }
    const int i=blockIdx.x*256+threadIdx.x;
    if (!i) p->count=0;
    for (int j=i;j<m*D;j+=gridDim.x*256) pack(x[j],p->x+j/32);
    grid.sync();
    for (int base=blockIdx.x;base<m*K/8;base+=gridDim.x)
        plan(p,w,ids,map,m*K,base);
    grid.sync();
    float* out=weights ? p->partial : parts;
    execute<G,true>(p,w,out,clamp,tmp,lut);
    grid.sync();
    execute<H,false>(p,w,out,clamp,tmp,lut);
    if (!weights) return;
    grid.sync();
    for (int j=i;j<m*D;j+=gridDim.x*256) {
        float sum=0;
        #pragma unroll
        for (int r=0;r<K;r++) {
            int pick=j/D*K+r;
            float v=slot(w,ids,map,pick)>=0 ? out[pick*D+j%D] : 0.f;
            sum=r ? __fmaf_rn(v,weights[pick],sum) : __fmul_rn(v,weights[pick]);
        }
        y[j]=sum;
    }
}

bool supported(int g,int h) {
    return (g==h && (g==16 || g==18 || g==22 || g==12)) || (g==11 && h==12);
}

void launch(ExpertGroup w, int gu, const float* x, const int* ids, const int* map, float* parts,
            const float* weights, float* y, int m, float clamp, void* workspace, cudaStream_t st) {
    using Kernel=decltype(&persistent<16,16>);
    Kernel fn = gu==16 ? persistent<16,16> : gu==18 ? persistent<18,18> :
                gu==22 ? persistent<22,22> : gu==11 ? persistent<11,12> : persistent<12,12>;
    int dev,blocks;
    auto check=[](cudaError_t err) {
        if (err!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
    };
    check(cudaGetDevice(&dev));
    check(cudaDeviceGetAttribute(&blocks,cudaDevAttrMultiProcessorCount,dev));
    // __launch_bounds__ guarantees room for three blocks/SM on GA102.
    void* args[]={&w,&ids,&map,&x,&weights,&y,&parts,&m,&clamp,&workspace};
    check(cudaLaunchCooperativeKernel(reinterpret_cast<void*>(fn),3*blocks,256,args,0,st));
}
} // namespace reuse
