// SPDX-License-Identifier: MIT
// Included from mat.cu. A single SGEMM per dense projection, including
// strided head groups. Never convert activations or weights to Q8 or FP16.
void teacher_product(int type, const void* w, const float* x, float* y,
                     int in, int out, int tokens, int groups, void* stream) {
#ifdef STRATA_HY41_SM86_MOE
    struct Blas {
        cublasHandle_t h = nullptr;
        Blas() {
            if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS)
                throw std::runtime_error("teacher: cuBLAS unavailable");
            if (cublasSetMathMode(h, CUBLAS_PEDANTIC_MATH) != CUBLAS_STATUS_SUCCESS) {
                cublasDestroy(h);
                throw std::runtime_error("teacher: FP32 math unavailable");
            }
        }
        ~Blas() { cublasDestroy(h); }
    };
    static thread_local Blas blas;
    auto st = static_cast<cudaStream_t>(stream);
    if (!x || cublasSetStream(blas.h, st) != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("teacher: missing FP32 activation or invalid stream");
    float* weights = nullptr;
    if (cudaMallocAsync(&weights, size_t(in) * out * groups * sizeof(float), st) != cudaSuccess)
        throw std::runtime_error("teacher: cannot allocate FP32 projection");
    const float one = 1, zero = 0;
    const bool ok = own::dequant_f32(type, w, 0, out * groups, in, weights, stream) &&
        cublasSgemmStridedBatched(blas.h, CUBLAS_OP_T, CUBLAS_OP_N, out, tokens, in,
                                &one, weights, in, in * out, x, in, in * tokens,
                                &zero, y, out, out * tokens, groups) == CUBLAS_STATUS_SUCCESS;
    if (cudaFreeAsync(weights, st) != cudaSuccess || !ok)
        throw std::runtime_error("teacher: FP32 weight dequantization or SGEMM failed");
#else
    (void)type; (void)w; (void)x; (void)y; (void)in; (void)out; (void)tokens; (void)groups; (void)stream;
    throw std::runtime_error("teacher: FP32 projection support not compiled");
#endif
}
