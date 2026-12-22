#pragma once
#include "linear.cuh"
#include "attn_int8.cuh"

namespace glimmer::gguf {
using namespace linear;
// Projections over the tile order from weights/gguf_tile.hpp. Inputs are
// BF16 rows, quantized to 8 bits with one scale per 256 columns. Results do
// not depend on the number of rows or on the launch they share. Construct
// once per device, before any graph capture.
struct Compute {
    explicit Compute(cudaStream_t);
    void run(const Job&,void *scratch,size_t bytes,float *logits,cudaStream_t);
    // Up to ten matrices of one K shape and one input, in a single launch.
    void run(const bf* x,int m,const Weight*,bf*const* out,int count,
             void *scratch,size_t bytes,cudaStream_t);
    // Target residual norm and last step of attention8 for 1 or 16 rows.
    // They also quantize
    // their output x, and the next projection of x skips that step. Nothing
    // else may use the scratch memory in between.
    void gather(int m,const target::Means&,const bf* gate,bf* x,void* scratch,cudaStream_t);
    void norm(int m,bf* res,const bf* branch,const bf* post,const bf* pre,bf* x,bool last,
              void* scratch,cudaStream_t);
    // Call this if no projection follows, before x changes in another way.
    void forget(){ready=nullptr;}
    // Power of two above the norm of each row, for Weight::norm.
    void measure(const Weight&,float* out,cudaStream_t);
private:
    const bf* ready=nullptr;
    int rows=0;
};
}
