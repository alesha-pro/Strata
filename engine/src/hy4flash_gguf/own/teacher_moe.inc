// SPDX-License-Identifier: MIT
// Full-precision route tiles for comparing the Maya-S teacher with the
// dequantized CPU oracle. Reuse the native codebook and physical slot map.
// Each CTA computes 64 rows x up to 16 unrounded activation columns.
template<int T, bool GU>
__global__ void teacher_tile(ExpertGroup w, const Tile* tiles, const int* size, const int* pairs,
                             const float* x, float* hidden, float* parts, float clamp) {
    if (blockIdx.y >= *size) return;
    const Tile tile = tiles[blockIdx.y];
    pairs += tile.start;
    const int t = threadIdx.x, r = t / 2, lane = t % 2;
    const int base = blockIdx.x * (GU ? 32 : 64);
    Ptr a = GU ? (r < 32 ? Ptr(w.gate) + w.gate_stride * tile.slot : Ptr(w.up) + w.up_stride * tile.slot)
               : Ptr(w.down) + w.down_stride * tile.slot;
    a += (base + (GU ? r % 32 : r)) * (D / 256) * block_bytes(T);
    __shared__ float weight[64][33], input[16][33];
    float accum[8] = {};
    const int col = t / 8, row = t % 8;
    const int item = col < tile.count ? pairs[col] : 0;
    x += (GU ? item / K : item) * D;
    #pragma unroll 1
    for (int k = 0; k < D; k += 32) {
        const Codes c = read16<T>(a, k + lane * 16);
        #pragma unroll
        for (int i = 0; i < 16; ++i)
            weight[r][lane*16+i] = c.d * static_cast<signed char>(c.q[i/4] >> (8*(i%4))) + c.bias;
        #pragma unroll
        for (int i = 0; i < 4; ++i) input[col][row+8*i] = x[k+row+8*i];
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < 32; ++i) {
            const float v = input[col][i];
            #pragma unroll
            for (int j = 0; j < 8; ++j) accum[j] = fmaf(weight[row+8*j][i], v, accum[j]);
        }
        __syncthreads();
    }
    if (col >= tile.count) return;
    #pragma unroll
    for (int j = 0; j < (GU ? 4 : 8); ++j) {
        const int off = item * D + base + row + j*8;
        if constexpr (GU) hidden[off] = activate(accum[j], accum[j+4], clamp);
        else parts[off] = accum[j];
    }
}
