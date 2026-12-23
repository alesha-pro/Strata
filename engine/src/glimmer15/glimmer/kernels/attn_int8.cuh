#pragma once
// Attention for GGUF weights. Tensor cores multiply 8-bit queries, keys,
// probabilities and values, so nothing is expanded to BF16. Every kernel
// computes one function of a query and its keys, bit for bit, whatever the
// number of rows: decode, speculative rounds and prefill agree exactly.
#include "glimmer/kernels/attn_prep.cuh"
#include <functional>

namespace glimmer::target {
// Keys and values of one KV head for 32 consecutive positions.
struct KVBlock {
    signed char k[32][128];  // see key_index()
    signed char v[4096];     // see value_index()
    float scale[16][4];      // of k for two positions, then log2 of that of v
    float inverse[32];       // 1 / scale of v
};
static_assert(sizeof(KVBlock)==8576);
// The same with values of 4 bits. A code c of eight neighboring columns stands
// for (c-8)*(step+1), an 8-bit value between -112 and 112, so attention
// expands the blocks to KVBlock in shared memory with integer operations only.
struct KVPacked {
    signed char k[32][128];
    unsigned char v[32][64];   // columns j and j+4 of eight share a byte
    unsigned char steps[32][8]; // two in a byte
    float scale[16][4],inverse[32];
};
static_assert(sizeof(KVPacked)==6784);
// Room for a window of 2048 keys and 512 new rows.
constexpr int window=2048,ring8=window+512;
struct Attention {
    void* kv;             // KVBlock or KVPacked [positions/32,kv heads]
    const int* pos;       // committed positions
    const int* error;
    int heads;            // local query heads: 32, 16 or 8
    int capacity;         // bound on pos + rows of this launch
    int split;            // positions per partial sum, a multiple of 64
    bool global;
    bool packed=false;    // KVPacked
    int first=0;          // first split of this launch
    void* host_kv=nullptr; // mapped pinned storage after gpu_positions
    int gpu_positions=0; // 64-position aligned boundary
    void* staging=nullptr; // optional GPU copy of live host_kv
    __host__ __device__ int groups()const{return heads==32?2:1;}
    __host__ __device__ int size()const{return heads/groups();}
    __host__ __device__ int splits()const{
        return global?(capacity+split-1)/split:window/split+2;
    }
    __host__ __device__ int block(int t,int g)const{return (global?t:t%ring8)/32*groups()+g;}
    template<class T> __device__ T* ptr(int t,int g)const{
        return host_kv && t>=gpu_positions
            ? static_cast<T*>(host_kv)+(t-gpu_positions)/32*groups()+g
            : static_cast<T*>(kv)+block(t,g);
    }
};
// Sum of the probabilities of a split and the mean of its values, in the
// order of mean_index().
struct alignas(16) Mean {unsigned short y[128];float mass;int pad[3];};
static_assert(sizeof(Mean)==272);
// The splits of all heads of a launch, [rows*heads,stride] records.
struct Means {
    Mean* p;
    int heads,n,stride;
    bool first; // false if a sum of earlier splits comes before the n records
};
// Takes over the final sum over the splits, or returns false.
using Gather=std::function<bool(const Means&)>;
// Quantizes rows of q, k and v, attends and applies the gate. Without out it
// only fills the cache. cells is the number of records in the workspace. The
// split decides how sums round, so it must not change while the cache is in
// use.
void attention8(Attention,int rows,B* q,const B* k,const B* v,const B* gate,B* out,
                Mean*,int cells,cudaStream_t,const Gather& =nullptr);
}
