#pragma once
#include "fastllm-gguf-mmq-common.cuh"
#include <cuda_bf16.h>

namespace fastllm_gguf_mmq {
#include "mmq.cuh"

// H3 launches the tiled kernel directly from gguf_mmq.cu.
template <ggml_type type, int mmq_x, int nwarps, bool need_check, typename OutputType = float>
static __global__ void __launch_bounds__(nwarps * WARP_SIZE, 1) mul_mat_q_xy(
        const char *__restrict__ x, const char *__restrict__ y,
        OutputType *__restrict__ output, int ne00, int ne01, int stride01,
        int ne10, int ne11, int stride11, int ne0) {
    constexpr int qk = ggml_cuda_type_traits<type>::qk;
    constexpr bool fixup = false;
    mul_mat_q_process_tile<type, mmq_x, nwarps, need_check, fixup, mmq_type_traits, false, OutputType>(
        x, y, output, nullptr, ne00, ne01, stride01, ne10, ne11,
        stride11, ne0, blockIdx.x, blockIdx.y, 0, ne00 / qk);
}
} // namespace fastllm_gguf_mmq
