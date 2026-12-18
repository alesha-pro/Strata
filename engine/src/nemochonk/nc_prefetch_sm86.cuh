#pragma once

// Small partial-placement decode only. Never use the hint as a route.
namespace strata::nemochonk::sm86::ahead {
struct Packet {
    int id[40];
    float weight[40];
    int predicted[40];
    float score[40];
    float latent[4*768];
};

// One PCIe write pass instead of two route copies, a wait, conversion and
// another copy and wait. The host must wait for this kernel before reading.
static __global__ void publish(Packet* dst, const int* ids, const float* weights,
                               const __nv_bfloat16* x, const int* map,
                               const int* next, const float* scores) {
    int row = blockIdx.x, lane = threadIdx.x;
    __shared__ int cold;
    if (lane < 32) {
        int i = row*10 + lane;
        int e = lane < 10 ? ids[i] : -1;
        if (lane < 10) {
            dst->id[i] = e;
            dst->weight[i] = weights[i];
            if (next) {
                dst->predicted[i] = next[i];
                dst->score[i] = scores[i];
            }
        }
        int mask = __ballot_sync(0xffffffffu, lane < 10 && (!map || map[e] < 0));
        if (!lane) cold = mask;
    }
    __syncthreads();
    // CPU Q8 packs all rows of a nonempty batch, even rows with no miss.
    if (!cold && gridDim.x == 1) return;
    for (int h = lane; h < 768; h += blockDim.x) {
        int i = row*768 + h;
        dst->latent[i] = __bfloat162float(x[i]);
    }
}

} // namespace strata::nemochonk::sm86::ahead
