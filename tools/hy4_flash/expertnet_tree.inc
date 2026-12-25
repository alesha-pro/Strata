// SPDX-License-Identifier: MIT
// Isolated, single-request diagnostic only. One prediction context per device.
// All verification rows share the same embedding bag. Keep suffix and adaptive K off.
static __device__ int tree_keys[8];
static __device__ int tree_partial[256];

static __device__ int tree_better(int a, int b, const float* scores) {
    if (a < 0) return b;
    if (b < 0) return a;
    return (scores[b] > scores[a] || (scores[b] == scores[a] && b < a)) ? b : a;
}

template<bool final_pass>
static __global__ void tree_update(int anchor, const int* ids, int count, const float* scores) {
    __shared__ int winner[256];
    int t = threadIdx.x;
    int best = -1;
    if (final_pass) {
        best = tree_partial[t];
    } else {
        for (int id = blockIdx.x * 256 + t; id < 120832; id += 256 * 256)
            if (id != ids[0]) best = tree_better(best, id, scores);
    }
    winner[t] = best;
    __syncthreads();
    for (int width = 128; width; width >>= 1) {
        if (t < width) winner[t] = tree_better(winner[t], winner[t+width], scores);
        __syncthreads();
    }
    if (final_pass) {
        if (t < 8)
            tree_keys[t] = !t ? anchor : t == 7 ? winner[0] : t <= count ? ids[t-1] : -1;
    } else if (t == 0) {
        tree_partial[blockIdx.x] = winner[0];
    }
}

extern "C" void update_draft_tree(int anchor, const int* ids, int count, const float* scores, cudaStream_t s) {
    tree_update<false><<<256,256,0,s>>>(anchor, ids, count, scores);
    tree_update<true><<<1,256,0,s>>>(anchor, ids, count, scores);
}
