#pragma once
namespace fastllm { namespace nomas {
__device__ inline int halfExponent(unsigned peak) {
    return peak ? max(-112, int(peak >> 7) - 127 - 13) : 0;
}
}} // namespace fastllm::nomas
