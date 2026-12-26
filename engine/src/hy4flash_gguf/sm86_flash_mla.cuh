// SPDX-License-Identifier: MIT
// Hy4.1 single-plane MLA. Included by attention.cu on CUDA only.
#pragma once
#include "strata/kernels/mla_latent_attn.hpp"
#if __has_include("strata/kernels/tree_rows.cuh")
#include "strata/kernels/tree_rows.cuh"
#endif
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdlib>
#include <stdexcept>

namespace strata::hy4_flash::flash86 {
using Args = strata::kernels::MlaLatentArgs;
using Cache = strata::kernels::MlaCacheType;

inline bool supported() {
    static thread_local int last = -1, sm = 0;
    int d;
    if (cudaGetDevice(&d) != cudaSuccess) return false;
    if (last != d) {
        int major, minor;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, d) != cudaSuccess ||
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, d) != cudaSuccess) return false;
        sm = major * 10 + minor;
        last = d;
    }
    return sm == 86;
}

struct Frag { unsigned x, y, z, w; };
struct Acc { float x, y, z, w; };

__device__ __forceinline__ void mma(Acc& c, Frag a, unsigned b0, unsigned b1) {
#if __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c.x), "+f"(c.y), "+f"(c.z), "+f"(c.w)
                 : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
#endif
}

template<bool Trans = false>
__device__ __forceinline__ Frag load(const half* p) {
    Frag f{};
#if __CUDA_ARCH__ >= 800
    unsigned addr = __cvta_generic_to_shared(p);
    if constexpr (Trans)
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                     : "=r"(f.x), "=r"(f.y), "=r"(f.z), "=r"(f.w) : "r"(addr));
    else
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                     : "=r"(f.x), "=r"(f.y), "=r"(f.z), "=r"(f.w) : "r"(addr));
#endif
    return f;
}

__device__ __forceinline__ unsigned pair(const float* x) {
    float2 v = *reinterpret_cast<const float2*>(x);
    return __half_as_ushort(__float2half(v.x)) | (unsigned(__half_as_ushort(__float2half(v.y))) << 16);
}

// XOR on 16-byte segments: the eight rows of each ldmatrix cover all 32 banks.
__device__ __forceinline__ int sw(int r, int c) { return c ^ ((r & 7) * 8); }

__device__ __forceinline__ void copy16(void* dst, const void* src, bool live) {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                 :: "r"((unsigned)__cvta_generic_to_shared(dst)), "l"(src), "r"(live ? 16 : 0) : "memory");
#endif
}

struct alignas(16) Tile {
    float score[4][32][16];
    half prob[32][16];
    float alpha[32];
    int slot[2][16];
    // Q8: two raw stages followed by a single dequantized tile.
    // F16: two swizzled stages at offset zero.
    half data[16 * (576 + 2 * 336)];
};

template<bool Q8>
__device__ __forceinline__ void stage(Tile& b, const Args& a, int t, int start, int end,
                                      int live, int qp, int buf, const uint8_t* tree_mask) {
    const int tid = threadIdx.x;
    const int row = tid >> 4, col = tid & 15;
    // A half warp reads one slot. The copy wait below also publishes
    // validity to the score warps without a separate block barrier.
    int slot;
    {
        int j = start + row;
        slot = j < end ? (a.sel ? a.sel[t * a.sel_tok + j] : j) : -1;
        // Filter logical slots before resolving the branch and wrapping.
        if (slot >= live || (tree_mask && slot > qp) ||
            (a.kv_pos_linear && a.kv_pos && slot > qp)) slot = -1;
        if (slot >= 0 && a.kv_pos && !a.kv_pos_linear) {
            int p = a.kv_pos[slot];
            if (p > qp || (a.window && qp - p >= a.window)) slot = -1;
        }
#if __has_include("strata/kernels/tree_rows.cuh")
        slot = strata::kernels::tree_slot(tree_mask, a.q_pos, t, slot);
#else
        // Standalone build against the linear cache API.
        if (tree_mask && slot >= a.q_pos[0]) {
            unsigned ancestors = tree_mask[t];
            int row = -1;
            while (ancestors) {
                int i = __ffs(ancestors)-1;
                if (i <= t && a.q_pos[i] == slot) { row = a.q_pos[0]+i; break; }
                ancestors &= ancestors-1;
            }
            slot = row;
        }
#endif
        if (slot >= 0 && a.ring_mask) slot &= a.ring_mask;
        if (slot >= 0 && a.page_table) {
            int pg = a.page_table[t*a.pt_tok + slot/a.page_size];
            slot = pg < 0 ? -1 : pg*a.page_size + slot%a.page_size;
        }
        if (!col) b.slot[buf][row] = slot;
    }

    constexpr int width = Q8 ? 336 : 576;
    half* dst = b.data + buf * 16 * width;
    // Sixteen lanes per row. An invalid key never forms an out-of-range address.
    const int r = max(slot, 0);
    const char* lat = static_cast<const char*>(a.lat) + (long long)r * (Q8 ? 544 : 1024);
#pragma unroll
    for (int j = 0; j < (Q8 ? 2 : 4); ++j) {
        int k = (16*j + col) * 8;
        copy16(dst + row * width + (Q8 ? k : sw(row,k)), lat + k * 2, slot >= 0);
    }
    if (Q8 && col < 2) copy16(dst + row * width + 256 + col*8, lat + 512 + 16*col, slot >= 0);
    if (col < 8) copy16(dst + row * width + (Q8 ? 272 + col*8 : sw(row,512 + col*8)),
           static_cast<const half*>(a.pe) + (long long)r*64 + 8*col, slot >= 0);
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;" ::: "memory");
#endif
}

__device__ __forceinline__ void expand(half* dst, const half* src) {
    int r = threadIdx.x >> 4, lane = threadIdx.x & 15;
    const half* in = src + 336*r;
    half* out = dst + 576*r;
    // Expand eight adjacent Q8 values per lane. Inject the biased byte into the
    // mantissa of 1024, then subtract 1152 to recover an exact signed half.

#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int k = 128*i + 8*lane;
        half2 scale = __half2half2(in[256+k/32]);
        auto bytes = *reinterpret_cast<const uint2*>(in+k/2);
        uint4 vals;
        unsigned* d = reinterpret_cast<unsigned*>(&vals);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            unsigned x = (j?bytes.y:bytes.x) ^ 0x80808080u;
#pragma unroll
            for (int pair = 0; pair < 2; ++pair) {
                unsigned bits = __byte_perm(x, 0x64646464u, pair ? 0x5342 : 0x5140);
                half2 v = __hsub2(*reinterpret_cast<half2*>(&bits), __float2half2_rn(1152.f));
                half2 z = __hmul2(scale, v);
                d[2*j+pair] = *reinterpret_cast<unsigned*>(&z);
            }
        }
        *reinterpret_cast<uint4*>(out + sw(r,k)) = vals;
    }
    if (lane < 8)
        *reinterpret_cast<int4*>(out + sw(r,512+lane*8)) = *reinterpret_cast<const int4*>(in+272+lane*8);
}

template<bool Q8>
__global__ __launch_bounds__(256,1) void partial(Args a, const uint8_t* tree_mask, int unit) {
#if __CUDA_ARCH__ >= 800
    extern __shared__ __align__(16) unsigned char space[];
    Tile& b = *reinterpret_cast<Tile*>(space);
    const int t = blockIdx.x, h0 = 32*blockIdx.y, split = blockIdx.z;
    const int w = threadIdx.x / 32, l = threadIdx.x % 32, g = l/4, u = 2*(l%4);
    const int qp = a.q_pos[t];
    int live = a.n_kv_dev ? a.n_kv_dev[t*a.n_kv_dev_stride] : a.n_kv;
    if (a.n_kv_cap_by_qpos) live = min(live, qp+1);
    const bool direct = a.window && a.kv_pos_linear;
    const int lo = direct ? max(0,qp+1-a.window) : 0;
    const int end = a.sel ? a.n_sel : (direct ? min(live,qp+1) : min(live,a.max_kv));
    const int begin = lo + split*unit;
    if (begin < end) stage<Q8>(b,a,t,begin,end,live,qp,0,tree_mask);

    // Match tc-fast exactly: four ordered 144-wide partial sums per score,
    // 16 keys per online update, and the same round-robin split units.
    Frag q[2][9];
    const int kg = w & 3, kr = 8*(w>>2);
#pragma unroll
    for (int k = 0; k < 9; ++k) {
        int c = kg*144 + k*16 + u;
#pragma unroll
        for (int m=0;m<2;++m) {
            int h = h0 + 16*m + g;
            const float* p = c < 512 ? a.q_abs + h*a.qa_head + t*a.qa_tok + c :
                                       a.q_rope + h*a.qr_head + t*a.qr_tok + (c-512);
            int stride = c < 512 ? a.qa_head : a.qr_head;
            q[m][k] = {pair(p),pair(p+8*stride),pair(p+8),pair(p+8*stride+8)};
        }
    }
    Acc v[2][8] = {};
    float mx[2], den[2] = {};
#pragma unroll
    for (int i=0;i<2;++i) mx[i] = -INFINITY;
    int buf = 0;
    for (int j = begin; j < end; buf ^= 1) {
        j += 16;
        if (((j-lo) & (unit-1)) == 0) j += unit*(a.n_split-1);
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        if (j < end) stage<Q8>(b,a,t,j,end,live,qp,buf^1,tree_mask);
        half* kv = b.data + (Q8 ? 2*16*336 : buf*16*576);
        if (Q8) {
            expand(kv,b.data+buf*16*336);
            __syncthreads();
        }
        Acc dot[2] = {};
        int r = kr + g;
#pragma unroll
        for (int k=0;k<9;++k) {
            int c = kg*144 + k*16 + u;
            unsigned x = *reinterpret_cast<unsigned*>(kv + r*576 + sw(r,c));
            unsigned y = *reinterpret_cast<unsigned*>(kv + r*576 + sw(r,c+8));
#pragma unroll
            for (int m=0;m<2;++m) mma(dot[m],q[m][k],x,y);
        }
#pragma unroll
        for (int m=0;m<2;++m) {
            float* p = &b.score[kg][16*m+g][kr+u];
            *reinterpret_cast<float2*>(p) = {dot[m].x,dot[m].y};
            *reinterpret_cast<float2*>(p+8*16) = {dot[m].z,dot[m].w};
        }
        __syncthreads();
        const int key = l&15;
        bool valid = b.slot[buf][key] >= 0;
#pragma unroll
        for (int i=0;i<2;++i) {
            int h = i*16+(threadIdx.x>>4);
            float x = valid ? (b.score[0][h][key]+b.score[1][h][key]+
                               b.score[2][h][key]+b.score[3][h][key])*a.scale : -INFINITY;
            float m = x;
#pragma unroll
            for (int d=8;d;d>>=1) m = fmaxf(m,__shfl_xor_sync(0xffffffff,m,d));
            m = fmaxf(mx[i],m);
            float alpha = mx[i] == -INFINITY ? 0.f : expf(mx[i]-m);
            float p = x == -INFINITY ? 0.f : expf(x-m);
            b.prob[h][key] = __float2half(p);
            if (!key) b.alpha[h] = alpha;
#pragma unroll
            for (int d=8;d;d>>=1) p += __shfl_xor_sync(0xffffffff,p,d);
            den[i] = den[i]*alpha + p;
            mx[i] = m;
        }
        __syncthreads();
#pragma unroll
        for (int m=0;m<2;++m) {
            float ax=b.alpha[16*m+g], az=b.alpha[16*m+g+8];
#pragma unroll
            for (int i=0;i<8;++i) {
                Acc& z=v[m][i];
                z.x*=ax; z.y*=ax; z.z*=az; z.w*=az;
            }
        }
        {
            Frag p[2];
#pragma unroll
            for (int m=0;m<2;++m) p[m]=load(&b.prob[16*m+(l&15)][(l/16)*8]);
#pragma unroll
            for (int i=0;i<4;++i) {
                int row=l&15;
                Frag f=load<true>(kv+row*576+sw(row,w*64+16*i+(l/16)*8));
#pragma unroll
                for (int m=0;m<2;++m) {
                    mma(v[m][2*i],p[m],f.x,f.y);
                    mma(v[m][2*i+1],p[m],f.z,f.w);
                }
            }
        }
    }
#pragma unroll
    for (int i=0;i<2;++i) {
        long long idx=((long long)(h0+i*16+(threadIdx.x>>4))*a.n_tok+t)*a.n_split+split;
        if (!(l&15)) *reinterpret_cast<float2*>(a.pmd+2*idx) = {mx[i],den[i]};
    }
#pragma unroll
    for (int m=0;m<2;++m) {
        long long idx=((long long)(h0+16*m+g)*a.n_tok+t)*a.n_split+split;
#pragma unroll
        for (int i=0;i<8;++i) {
            float* dst = a.part+512*idx+w*64+8*i+u;
            Acc z=v[m][i];
            *reinterpret_cast<float2*>(dst)={z.x,z.y};
            *reinterpret_cast<float2*>(dst+8LL*a.n_tok*a.n_split*512)={z.z,z.w};
        }
    }
#endif
}

inline bool launch(const Args& a, cudaStream_t stream, const uint8_t* tree_mask = nullptr) {
#if __has_include("strata/kernels/tree_rows.cuh")
    if (!tree_mask) tree_mask = a.tree_mask;
#endif
    static const bool mla = [] {
        const char* v = std::getenv("STRATA_HY41_FLASH_MLA");
        return v && std::atoi(v) != 0;
    }();
    static const bool swa = [] {
        const char* v = std::getenv("STRATA_HY41_FLASH_SWA");
        return v ? std::atoi(v) != 0 : mla;
    }();
    static const bool verify = [] {
        const char* v = std::getenv("STRATA_HY41_FLASH_VERIFY");
        return v && std::atoi(v) != 0;
    }();
    // Peer attention can assign only 8 or 16 heads to this GPU.
    if (!(a.n_tok <= 8 ? verify : a.window ? swa : mla) ||
        a.n_head < 32 || a.n_head%32 || !supported() || (tree_mask && a.n_tok>8) ||
        (a.page_table && a.page_size<=0) ||
        a.precision != strata::kernels::MlaPrecision::kTcFast || a.sel_mask ||
        (a.sel && a.window) || (a.ring_mask && !a.kv_pos_linear)) return false;
    static const bool short_units = [] {
        const char* v = std::getenv("STRATA_MLA_SHORT_UNIT");
        return !v || std::atoi(v) != 0;
    }();
    const int span = a.sel ? a.n_sel : a.max_kv;
    const bool small = (a.window && a.kv_pos_linear) || span <= 1024;
    const int unit = !short_units ? 64 : small ? 16 : span <= 4096 ? 32 : 64;
    auto fn = a.type == Cache::kQ8_0 ? partial<true> : partial<false>;
    if (cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,sizeof(Tile)) != cudaSuccess)
        throw std::runtime_error("Hy4 Flash MLA shared memory configuration failed");
    fn<<<dim3(a.n_tok,a.n_head/32,a.n_split),256,sizeof(Tile),stream>>>(a,tree_mask,unit);
    return true;
}
} // namespace strata::hy4_flash::flash86

namespace strata::hy4_flash::flash86 {
// One CTA dequantizes a 16-row weight panel once, including for short
// windows. Each warp multiplies by 16 columns, with no activation staging.
template<int K, int Type, int Warps>
__global__ void heads(const unsigned char* weights, const float* x, float* y, int N, int T) {
#if __CUDA_ARCH__ >= 800
    __shared__ __align__(16) half panel[16][K];
    const int first = blockIdx.x * 16, h = blockIdx.z;
    const int lane = threadIdx.x%32, warp = threadIdx.x/32;
    for (int z=threadIdx.x; z<16*K; z+=32*Warps) {
        int r=z/K, k=z%K;
        int row=h*N+first+r;
        float f;
        if constexpr (Type == 14) {
            const unsigned char* b = weights + ((size_t)row*(K/256)+k/256)*210;
            int i=(k/128)%2, g=(k/32)%4, l=k%32;
            int low = (b[i*64+(g&1)*32+l] >> ((g/2)*4)) & 15;
            int high = (b[128+i*32+l] >> (g*2)) & 3;
            int scale = (signed char)b[192+(k/16)%16];
            f = ((low+16*high-32)*scale)*__half2float(*reinterpret_cast<const half*>(b+208));
        } else if constexpr (Type == 12) {
            const unsigned char* b = weights + ((size_t)row*(K/256)+k/256)*144;
            int j=(k/32)%8;
            const unsigned char* sc=b+4;
            int scale=j<4 ? sc[j]&63 : (sc[j+4]&15) | ((sc[j-4]>>6)<<4);
            int bias=j<4 ? sc[j+4]&63 : (sc[j+4]>>4) | ((sc[j]>>6)<<4);
            int q=(b[16+32*(j/2)+k%32]>>(4*(j&1)))&15;
            const half* d=reinterpret_cast<const half*>(b);
            f=(scale*q)*__half2float(d[0])-bias*__half2float(d[1]);
        } else {
            const unsigned char* b = weights + ((size_t)row*(K/32)+k/32)*34;
            f = (signed char)b[2+k%32]*__half2float(*reinterpret_cast<const half*>(b));
        }
        panel[r][sw(r,k)]=__float2half(f);
    }
    __syncthreads();
    int start = blockIdx.y*(16*Warps)+warp*16;
    if (start>=T) return;
    Acc c[2]={};
#pragma unroll
    for (int k=0;k<K;k+=16) {
        int r=lane%16;
        Frag a=load(&panel[r][sw(r,k+8*(lane/16))]);
#pragma unroll
        for (int i=0;i<2;++i) {
            int t=min(T-1,start+i*8+lane/4);
            const float* in=x+((size_t)h*T+t)*K+k+2*(lane%4);
            mma(c[i],a,pair(in),pair(in+8));
        }
    }
#pragma unroll
    for (int i=0;i<2;++i) {
        int t=start+8*i+2*(lane%4);
        int r=first+lane/4;
        if (t<T) {
            float* o=y+((size_t)h*T+t)*N+r;
            o[0]=c[i].x; o[8]=c[i].z;
            if (t+1<T) { o[N]=c[i].y; o[N+8]=c[i].w; }
        }
    }
#endif
}

template<int K, int Type>
inline void bmm(const unsigned char* w, const float* x, float* y, int n, int H, int T, cudaStream_t s) {
    if (T<=16)
        heads<K,Type,1><<<dim3(n/16,1,H),32,0,s>>>(w,x,y,n,T);
    else
        heads<K,Type,8><<<dim3(n/16,(T+127)/128,H),256,0,s>>>(w,x,y,n,T);
}

inline int product_mode() {
    static const int mode = [] {
        const char* v=std::getenv("STRATA_HY41_FLASH_BMM");
        return v ? std::atoi(v) : 0;
    }();
    return mode;
}

// Mode 5 keeps the native prompt GEMM's activation format. Its own
// quantizer reads FP32 directly, so defer the separate matvec staging
// until a shape actually needs the fallback.
inline bool defer_matvec_q8(int tokens) {
    return tokens > 8 && product_mode() == 5 && supported();
}

inline bool product(const void* w, int type, const float* x, float* y, int k, int n, int H, int T, cudaStream_t s) {
    const int mode = product_mode();
    if (mode == 5) return false;
    // Mode 4 changes only the prefill value projection, keeping absorbed
    // queries and the one-column verification reduction unchanged.
    if (mode==4 && (T<=8 || k!=512)) return false;
    // Mode 2 keeps the one-column reduction for exact verify.
    if (!mode || (mode==2 && T<=8) || T<2 || n%16 || !supported()) return false;
    auto p=static_cast<const unsigned char*>(w);
    if (k==512 && type==14) bmm<512,14>(p,x,y,n,H,T,s);
    else if (k==512 && type==12 && (mode==3 || mode==4)) bmm<512,12>(p,x,y,n,H,T,s);
    else if (k==512 && type==8) bmm<512,8>(p,x,y,n,H,T,s);
    else if (k==192 && type==8) bmm<192,8>(p,x,y,n,H,T,s);
    else return false;
    return true;
}
} // namespace strata::hy4_flash::flash86
