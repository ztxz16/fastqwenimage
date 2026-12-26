// Volta and Turing have FP16 Tensor Cores but no BF16 GEMM. Keep the
// checkpoint, residuals and collective buffers in their original format.
// This file is included inside runtime.cu's anonymous namespace.
#pragma once

// One power-of-two scale per matrix, chosen on device. A BF16 significand
// fits in FP16; leave headroom for rounding and accumulate in FP32.
__global__ void maxMagnitude(const uint16_t *src, size_t n, unsigned *peak) {
    unsigned value = 0;
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x)
        value = max(value, unsigned(src[i] & 0x7fff));
    for (int d = 16; d; d /= 2)
        value = max(value, __shfl_down_sync(0xffffffff, value, d));
    if (!(threadIdx.x & 31)) atomicMax(peak, value);
}

__device__ int halfExponent(unsigned peak) {
    return peak ? max(-112, int(peak >> 7) - 127 - 13) : 0;
}

__global__ void toScaledHalf(const B *src, H *dst, size_t n, const unsigned *peak) {
    float scale = ldexpf(1.f, -halfExponent(*peak));
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x)
        dst[i] = __float2half_rn(f(src[i]) * scale);
}

Tensor halfOperand(const Tensor &x, unsigned *peak, int pad = 0) {
    if (!pad && x.dtype == DType::FP16) return x;
    Tensor tmp(x.rows + pad, x.cols, DType::FP16);
    if (pad) check(cudaMemsetAsync(tmp.data + x.size(), 0, tmp.bytes() - x.bytes(), cudaStreamPerThread));
    if (x.dtype == DType::FP16) {
        copy(tmp.data, x.data, x.bytes(), cudaMemcpyDeviceToDevice);
        return tmp;
    }
    maxMagnitude<<<grid(x.size()), 256, 0, cudaStreamPerThread>>>(x.data, x.size(), peak);
    toScaledHalf<<<grid(x.size()), 256, 0, cudaStreamPerThread>>>(as<B>(x), as<H>(tmp), x.size(), peak);
    check(cudaGetLastError());
    return tmp;
}

template<class T>
__global__ void finishLinear(const float *values, T *out, const T *bias, const unsigned *peaks,
                             size_t n, int cols, int stride, bool add) {
    int exponent = halfExponent(peaks[0]) + halfExponent(peaks[1]);
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x) {
        size_t col = i % cols, dest = (i / cols) * stride + col;
        float y = ldexpf(values[i], exponent);
        if (bias) y += f(bias[col]);
        if (add) y += f(out[dest]);
        out[dest] = cast<T>(y);
    }
}

void legacyLinear(cublasHandle_t handle, const Tensor &x, const Tensor &w, Tensor &out,
                  const Tensor *bias, int offset = 0, bool add = false) {
    auto scales = allocate(2 * sizeof(unsigned));
    auto *peaks = static_cast<unsigned *>(scales.get());
    check(cudaMemsetAsync(peaks, 0, 2 * sizeof(unsigned), cudaStreamPerThread));
    auto a = halfOperand(w, peaks), b = halfOperand(x, peaks + 1);
    // Bound the FP32 intermediate for large VAE tiles and long video sequences.
    int rows = std::min(x.rows, std::max(1, (16 << 20) / w.rows));
    Tensor tmp(rows, w.rows, DType::FP32);
    float one = 1, zero = 0;
    for (int start = 0; start < x.rows; start += rows) {
        int m = std::min(rows, x.rows - start);
        check(cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, w.rows, m, x.cols, &one,
                           a.data, CUDA_R_16F, w.cols, b.data + size_t(start) * x.cols, CUDA_R_16F, x.cols,
                           &zero, tmp.data, CUDA_R_32F, w.rows, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        size_t n = size_t(m) * w.rows, dest = size_t(start) * out.cols + offset;
        if (out.isFloat32())
            finishLinear<float><<<grid(n), 256, 0, cudaStreamPerThread>>>(as<float>(tmp), as<float>(out) + dest,
                nullptr, peaks, n, w.rows, out.cols, add);
        else if (out.dtype == DType::FP16)
            finishLinear<<<grid(n), 256, 0, cudaStreamPerThread>>>(as<float>(tmp), as<H>(out) + dest,
                bias ? as<H>(*bias) : nullptr, peaks, n, w.rows, out.cols, add);
        else
            finishLinear<<<grid(n), 256, 0, cudaStreamPerThread>>>(as<float>(tmp), as<B>(out) + dest,
                bias ? as<B>(*bias) : nullptr, peaks, n, w.rows, out.cols, add);
        check(cudaGetLastError());
    }
}

template<class T>
__global__ void finishAttention(const float *values, T *out, const unsigned *peak, const float *inv,
                                int rows, int validRows, int dim,
                                int heads, int groups, int group) {
    int exponent = halfExponent(*peak);
    size_t n = size_t(rows) * dim * heads;
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x) {
        int head = i / (size_t(rows) * dim), row = i / dim % rows;
        if (row >= validRows) continue;
        size_t dest = (size_t(row) * heads * groups + head * groups + group) * dim + i % dim;
        out[dest] = cast<T>(ldexpf(values[i] * inv[size_t(head) * rows + row], exponent));
    }
}

// Bounded score tiles. GQA heads use strided GEMM so there is no K/V
// replication, and every head in a group shares one QK and one PV launch.
void legacyAttention(cublasHandle_t handle, const Tensor &q, const Tensor &k, const Tensor &v,
                     Tensor &out, int heads, int kvHeads, int chunk, float scale, const uint8_t *mask,
                     bool causal, int tile, int height, int width) {
    auto scales = allocate(3 * sizeof(unsigned));
    auto *peaks = static_cast<unsigned *>(scales.get());
    check(cudaMemsetAsync(peaks, 0, 3 * sizeof(unsigned), cudaStreamPerThread));
    // Unaligned text + image lengths otherwise force low-alignment cuBLAS
    // kernels. Exclude the extra columns before taking the softmax maximum.
    const int pad = (16 - k.rows % 16) % 16;
    const int keys = k.rows + pad;
    auto qh = halfOperand(q, peaks), kh = halfOperand(k, peaks + 1, pad), vh = halfOperand(v, peaks + 2, pad);
    int dim = q.cols / heads, groups = heads / kvHeads;
    // Keep the GEMM shape fixed across short and padded queries. cuBLAS
    // can otherwise switch the reduction order for an incomplete last tile.
    chunk = std::min(chunk, !mask && q.rows >= 64 ? std::max(128, q.rows) : q.rows);
    chunk = std::min<size_t>(chunk, std::max<size_t>(1, (16 << 20) / (size_t(keys) * kvHeads)));
    size_t rows = size_t(chunk) * kvHeads;
    auto scores = allocate(rows * keys * sizeof(float)), values = allocate(rows * dim * sizeof(float));
    auto probabilities = allocate(rows * keys * sizeof(H));
    auto inverse = allocate(rows * sizeof(float));
    auto *inv = static_cast<float *>(inverse.get());
    auto *s = static_cast<float *>(scores.get()), *y = static_cast<float *>(values.get());
    auto *p = static_cast<H *>(probabilities.get());
    std::shared_ptr<void> visible;
    if (mask) {
        visible = allocate(size_t(q.rows) * k.rows);
        copy(visible.get(), mask, size_t(q.rows) * k.rows, cudaMemcpyHostToDevice);
    }
    float one = 1, zero = 0;
    for (int start = 0; start < q.rows; start += chunk) {
        int valid = std::min(chunk, q.rows - start);
        int m = mask ? valid : chunk;
        auto *queries = qh.data + size_t(start) * q.cols;
        std::shared_ptr<void> tail;
        if (valid != m) {
            size_t stride = size_t(q.cols) * sizeof(H);
            tail = allocate(m * stride);
            copy(tail.get(), queries, valid * stride, cudaMemcpyDeviceToDevice);
            queries = static_cast<uint16_t *>(tail.get());
            check(cudaMemsetAsync(queries + size_t(valid) * q.cols, 0, (m - valid) * stride, cudaStreamPerThread));
        }
        for (int g = 0; g < groups; ++g) {
            check(cublasGemmStridedBatchedEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, keys, m, dim, &scale,
                kh.data, CUDA_R_16F, k.cols, dim,
                queries + g * dim, CUDA_R_16F, q.cols, groups * dim,
                &zero, s, CUDA_R_32F, keys, int64_t(m) * keys, kvHeads,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            softmax<true><<<m * kvHeads, 256, 0, cudaStreamPerThread>>>(s, static_cast<uint8_t *>(visible.get()),
                keys, start, causal, tile, height, width, inv, m, peaks, p, k.rows);
            check(cublasGemmStridedBatchedEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, dim, m, keys, &one,
                vh.data, CUDA_R_16F, v.cols, dim, p, CUDA_R_16F, keys, int64_t(m) * keys,
                &zero, y, CUDA_R_32F, dim, int64_t(m) * dim, kvHeads,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            size_t dest = size_t(start) * q.cols;
            int blocks = grid(size_t(m) * dim * kvHeads);
            if (out.dtype == DType::FP16)
                finishAttention<<<blocks, 256, 0, cudaStreamPerThread>>>(y, as<H>(out) + dest, peaks + 2, inv, m, valid, dim, kvHeads, groups, g);
            else
                finishAttention<<<blocks, 256, 0, cudaStreamPerThread>>>(y, as<B>(out) + dest, peaks + 2, inv, m, valid, dim, kvHeads, groups, g);
            check(cudaGetLastError());
        }
    }
}
