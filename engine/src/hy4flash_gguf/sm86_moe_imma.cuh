// SPDX-License-Identifier: MIT
// Included inside sm86's private namespace, alongside the packed GGUF readers.
namespace imma {
constexpr int Rows = 64;
constexpr int HStride = D + B*8;
using Byte = signed char;

__device__ __forceinline__ void encode(float v, Byte* row, int width, int group) {
    const int lane = threadIdx.x % 32;
    float peak = fabsf(v);
    #pragma unroll
    for (int d=16; d; d/=2) peak = fmaxf(peak,__shfl_xor_sync(~0u,peak,d));
    int q = peak ? __float2int_rn(v*(127.f/peak)) : 0;
    row[group*32+lane] = static_cast<Byte>(q);
    #pragma unroll
    for (int d=16; d; d/=2) q += __shfl_xor_sync(~0u,q,d);
    const float s = peak / 127.f;
    if (!lane) reinterpret_cast<float2*>(row+width)[group] = make_float2(s,s*q);
}

// Keep the existing expert-major input stride so successive calls can pack
// disjoint chunks before sorting. The internal SwiGLU rows need no padding.
// At the dense limit the last element fits uint32, but its packed row
// starts nearly 8 GiB into the buffer.
__host__ __device__ constexpr size_t row_offset(unsigned i, unsigned col) {
    return size_t(i - col)*2;
}
static_assert(row_offset(0xffffffffu, 65535) == 65535ull*65536*2);

__global__ void encode_input(const float* x, Byte* dst, int width) {
    const unsigned i = blockIdx.x*256 + threadIdx.x;
    const unsigned col = i%unsigned(width);
    encode(x[i],dst+row_offset(i,col),width,col/32);
}

struct alignas(16) Plane {
    int4 data[Rows*4];
    // XOR the two high row bits into each 16-byte sector. Each group of
    // eight ldmatrix addresses visits all 32 four-byte banks once.
    __device__ int4* at(int row, int sector) {
        return data + (row*4 + (sector ^ ((row>>1)&3)));
    }
};
struct Stage8 {
    Plane b;
    float2 ds[2][Rows];
};
union Storage {
    struct {
        Stage8 stage[2];
        Plane a;
        float d[4][Rows], offset[2][Rows];
    } s;
    float result[Rows][Rows];
};
static_assert(sizeof(Storage) <= 24576);

__device__ __forceinline__ unsigned sm(void* p) {
    return static_cast<unsigned>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void issue(Stage8& tile, const Byte* row, int width, int k) {
    const int t = threadIdx.x, sector = t%4;
    int4* dst = tile.b.at(t/4,sector);
    const Byte* src = row+k+sector*16;
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::
        "r"(sm(dst)), "l"(src) : "memory");
    if (!(sector&1)) {
        const float2* ds = reinterpret_cast<const float2*>(row+width) + k/32 + sector/2;
        asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" ::
            "r"(sm(&tile.ds[sector/2][t/4])), "l"(ds) : "memory");
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
#else
    *dst = *reinterpret_cast<const int4*>(src);
    if (!(sector&1))
        tile.ds[sector/2][t/4] = reinterpret_cast<const float2*>(row+width)[k/32+sector/2];
#endif
}

__device__ __forceinline__ int4 load_a(int4* ptr) {
    int4 v{};
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" :
                 "=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w) : "r"(sm(ptr)));
    return v;
}
__device__ __forceinline__ int2 load_b(int4* ptr) {
    int2 v;
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];" :
                 "=r"(v.x),"=r"(v.y) : "r"(sm(ptr)));
    return v;
}
__device__ __forceinline__ int4 dot(int4 a, int2 b) {
    int4 v{};
#if __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {0,0,0,0};" :
                 "=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w) :
                 "r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"r"(b.x),"r"(b.y));
#else
    asm volatile("trap;");
#endif
    return v;
}

template<int T, bool GU>
__global__ __launch_bounds__(256,2) void project8(ExpertGroup w, const Tile* tiles, const int* count,
        const int* pairs, const Byte* input, Byte* hidden, float* output, float clamp, bool compact,
        int width = D, int dense_rows = 0, int dense_cols = D) {
    if (count && blockIdx.y >= *count) return;
    const int y = int(blockIdx.y);
    const Tile tile = tiles ? tiles[y] : Tile{0,y*64,min(64,dense_rows-y*64)};
    const int t = threadIdx.x, row = t/4, sector = t%4, l = t%32;
    const int r0 = (t/64)*16, c0 = (t/32%2)*32;
    const int base = blockIdx.x*(GU ? 32 : 64);
    int p = tile.start + (row < tile.count ? row : 0);
    if (tiles && (GU || !compact)) p = pairs[p];
    if (GU) p /= K;
    const Byte* src = input + size_t(p)*(GU || !tiles ? 2*width : HStride);
    Ptr a = GU ? (row<32 ? Ptr(w.gate)+tile.slot*w.gate_stride : Ptr(w.up)+tile.slot*w.up_stride)
               : Ptr(w.down)+tile.slot*w.down_stride;
    a += size_t(base+(GU ? row%32 : row))*(width/256)*(T==8 ? 272 : block_bytes(T));
    __shared__ Storage buf;
    float acc[4][4] = {};
    issue(buf.s.stage[0],src,width,0);
    #pragma unroll 1
    for (int k=0; k<width; k+=64) {
        int stage = k/64%2;
        if (k+64<width) issue(buf.s.stage[stage^1],src,width,k+64);
        Codes code{};
        if constexpr (T==8) {
            Ptr q = a + (k/32+sector/2)*34;
            code.d = fp(q);
            #pragma unroll
            for (int j=0;j<4;j++) code.q[j] = u32(q+2+16*(sector%2)+4*j);
        } else code = read16<T>(a,k+sector*16);
        *buf.s.a.at(row,sector) = make_int4(code.q[0],code.q[1],code.q[2],code.q[3]);
        buf.s.d[sector][row] = code.d;
        if constexpr (T==12 || T==13)
            if (!(sector&1)) buf.s.offset[sector/2][row] = code.bias;
#if __CUDA_ARCH__ >= 800
        if (k+64<width) asm volatile("cp.async.wait_group 1;" ::: "memory");
        else asm volatile("cp.async.wait_group 0;" ::: "memory");
#endif
        __syncthreads();
        Stage8& x = buf.s.stage[stage];
        #pragma unroll
        for (int h=0;h<2;h++) {
            const int4 wa = load_a(buf.s.a.at(r0+l%16,2*h+l/16));
            // Q3_K, IQ2_S, Q6_K and NVFP4 change scale halfway through
            // a dot product. Keep the two integer sums independent.
            constexpr bool split = T==11 || T==22 || T==14 || T==40;
            #pragma unroll
            for (int n=0;n<4;n++) {
                const int2 xb = load_b(x.b.at(c0+8*n+l%8,2*h+(l/8)%2));
                const int4 z = dot(wa,xb);
                int4 lo{};
                if constexpr (split) lo = dot(wa,make_int2(xb.x,0));
                int all[4] = {z.x,z.y,z.z,z.w};
                int low[4] = {lo.x,lo.y,lo.z,lo.w};
                #pragma unroll
                for (int i=0;i<4;i++) {
                    int rr = r0+l/4+8*(i/2), cc = c0+8*n+2*(l%4)+i%2;
                    float2 ds = x.ds[h][cc];
                    float scale = buf.s.d[2*h][rr];
                    float v;
                    if constexpr (split)
                        v = fmaf(float(low[i]),scale,float(all[i]-low[i])*buf.s.d[2*h+1][rr]);
                    else v = float(all[i])*scale;
                    if constexpr (T==12 || T==13)
                        acc[n][i] = fmaf(buf.s.offset[h][rr],ds.y,acc[n][i]);
                    acc[n][i] = fmaf(v,ds.x,acc[n][i]);
                }
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int n=0;n<4;n++) {
        #pragma unroll
        for (int i=0;i<4;i++)
            buf.result[c0+8*n+2*(l%4)+i%2][r0+l/4+8*(i/2)] = acc[n][i];
    }
    __syncthreads();
    for (int i=t; i<tile.count*(GU?32:64); i+=256) {
        int col = i/(GU?32:64), f = i%(GU?32:64);
        int dst = tile.start+col;
        if (tiles && (!GU || !compact)) dst = pairs[dst];
        float v = buf.result[col][f];
        if constexpr (GU) {
            const float h = activate(v,buf.result[col][f+32],clamp);
            encode(h,hidden+size_t(dst)*HStride,D,base/32);
        } else output[size_t(dst)*dense_cols+base+f] = v;
    }
}
} // namespace imma
