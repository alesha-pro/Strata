// Driven by tools/hy4_flash/check_engram_scale.py.
#include "strata/hy4flash_gguf/engram.hpp"
#include "strata/hy4flash_gguf/fp8.hpp"
#include <cuda_runtime.h>
#include <fstream>
#include <iostream>
#include <stdexcept>

static void check(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}

int main(int argc, char** argv) try {
    if (argc != 3) return 2;
    constexpr int tables = 67, n = 4, cols = 16, dim = 96;
    uint8_t raw[tables][dim];
    uint16_t scales[tables];
    int32_t ids[n * cols];
    float norm[cols * dim], rows[n * cols * dim], valid[n * cols];
    std::ifstream file(argv[1], std::ios::binary);
    file.exceptions(std::ios::badbit | std::ios::failbit);
    auto read = [&](auto& dst) { file.read(reinterpret_cast<char*>(&dst), sizeof(dst)); };
    read(raw); read(scales); read(ids); read(norm);
    for (int i = 0; i < n * cols; ++i) {
        if (ids[i] < 0 || ids[i] >= tables) return 2;
        valid[i] = 1;
        strata::hy4_flash::engram_fp8_row(raw[ids[i]], dim, rows + i * dim, scales, ids[i]);
    }
    float* data = nullptr;
    cudaStream_t stream;
    check(cudaStreamCreate(&stream));
    check(cudaMalloc(&data, 2 * sizeof(rows) + sizeof(norm) + sizeof(valid)));
    float* weights = data + n * cols * dim;
    float* mask = weights + cols * dim;
    float* out = mask + n * cols;
    check(cudaMemcpy(data, rows, sizeof(rows), cudaMemcpyHostToDevice));
    check(cudaMemcpy(weights, norm, sizeof(norm), cudaMemcpyHostToDevice));
    check(cudaMemcpy(mask, valid, sizeof(valid), cudaMemcpyHostToDevice));
    strata::hy4_flash::engram_lookup(data, weights, mask, dim, cols, n, out, stream);
    check(cudaStreamSynchronize(stream));
    check(cudaMemcpy(rows, out, sizeof(rows), cudaMemcpyDeviceToHost));
    check(cudaFree(data));
    check(cudaStreamDestroy(stream));
    std::ofstream result(argv[2], std::ios::binary);
    result.write(reinterpret_cast<char*>(rows), sizeof(rows));
    result.close();
    return result ? 0 : 2;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
