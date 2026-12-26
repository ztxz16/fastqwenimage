#include "models/hy_nomas/runtime.h"
#include <cuda_runtime_api.h>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

using namespace fastllm::nomas;

static void close(float value, float expected, float tol) {
    if (!std::isfinite(value) || std::abs(value - expected) > tol) {
        std::cerr << "actual " << value << ", expected " << expected << '\n';
        throw std::runtime_error("architecture regression");
    }
}

static void linear(Runtime &rt) {
    // The two inputs span both sides of FP16's exponent range. Premature
    // conversion to half gives either infinity or zero instead of one.
    std::vector<float> x(3 * 16, std::ldexp(1.f, 24));
    std::vector<float> w(8 * 16, std::ldexp(1.f, -28));
    std::vector<float> bias(8, .5f), initial(3 * 16, -4.f);
    auto a = rt.upload(x.data(), 3, 16), b = rt.upload(w.data(), 8, 16);
    auto c = rt.upload(bias.data(), 1, 8);
    for (float v : rt.download(rt.linear(a, b, &c))) close(v, 1.5f, 0);
    Tensor fp32(3, 8, DType::FP32);
    rt.linearInto(a, b, fp32);
    for (float v : rt.download(fp32)) close(v, 1.f, 0);
    auto out = rt.upload(initial.data(), 3, 16);
    rt.linearAddInto(a, b, out, 4);
    auto y = rt.download(out);
    for (size_t i = 0; i < y.size(); ++i)
        close(y[i], i % 16 >= 4 && i % 16 < 12 ? -3.f : -4.f, 0);
}

static void attention(Runtime &rt, int dim, bool causal, bool local, bool masked) {
    constexpr int heads = 4, kv = 2;
    const int rows = local ? 16 : 15;
    std::vector<float> q(rows * heads * dim), k(rows * kv * dim), v(k.size());
    std::vector<uint8_t> mask(rows * rows, 1);
    for (int r = 0; r < rows; ++r) {
        for (int h = 0; h < heads; ++h) q[(r * heads + h) * dim] = h + 1;
        for (int h = 0; h < kv; ++h) {
            k[(r * kv + h) * dim] = (r - 8) * .25f;
            std::fill_n(&v[(r * kv + h) * dim], dim, (r + 4 * h) * .0625f);
        }
        for (int j = 0; j < rows; ++j) mask[r * rows + j] = (r != 5 && j % 3 != 0);
    }
    auto a = rt.upload(q.data(), rows, dim * heads), b = rt.upload(k.data(), rows, dim * kv);
    auto c = rt.upload(v.data(), rows, dim * kv);
    auto y = rt.download(rt.attention(a, b, c, heads, masked ? mask.data() : nullptr, 5, kv,
                                      causal, local ? 1 : 0, 4, 4));
    for (int r = 0; r < rows; ++r) for (int h = 0; h < heads; ++h) {
        double num = 0, den = 0;
        for (int j = 0; j < rows; ++j) {
            if ((masked && !mask[r * rows + j]) || (causal && j > r)) continue;
            if (local && (std::abs(j % 4 - std::clamp(r % 4, 1, 2)) > 1 ||
                          std::abs(j / 4 - std::clamp(r / 4, 1, 2)) > 1)) continue;
            double weight = std::exp((h + 1) * (j - 8) * .25 / std::sqrt(double(dim)));
            den += weight;
            num += weight * (j + 4 * (h / 2)) * .0625;
        }
        for (int j = 0; j < dim; ++j) close(y[(r * heads + h) * dim + j], den ? num / den : 0, .008f);
    }
}

static void packed(Runtime &rt) {
    constexpr int dim = 64, tokens = 5, batch = 3;
    std::vector<float> qkv(batch * tokens * 3 * dim, 0);
    for (int t = 0; t < tokens * batch; ++t)
        std::fill_n(qkv.data() + (t * 3 + 2) * dim, dim, float(t / tokens + 1));
    auto input = rt.upload(qkv.data(), batch * tokens, 3 * dim);
    auto out = rt.download(rt.packedSelfAttention(input, 1, batch));
    for (size_t i = 0; i < out.size(); ++i) close(out[i], float(i / (tokens * dim) + 1), .008f);
}

// The first shape exercises uneven head tiles on SM70. The second uses
// scaled FP16 prefill on SM75, including a partial final block of keys.
// Negative scores catch mask sentinels that were scaled along with QK.
static void longAttention(Runtime &rt, int rows, int keys, int heads, int dim) {
    int width = heads * dim;
    std::vector<float> q(rows * width, std::ldexp(1.f, 20));
    std::vector<float> k(keys * width), v(k.size());
    double num = 0, den = 0;
    for (int j = 0; j < keys; ++j) {
        const int level = j % 5;
        std::fill_n(k.data() + j * width, width, std::ldexp(float(level - 8), -20));
        for (int h = 0; h < heads; ++h)
            std::fill_n(v.data() + j * width + h * dim, dim, std::ldexp(float(h + level + 1), 17));
        const double weight = std::exp((level - 8) * std::sqrt(double(dim)));
        den += weight;
        num += weight * (level + 1);
    }
    auto a = rt.upload(q.data(), rows, width), b = rt.upload(k.data(), keys, width);
    auto c = rt.upload(v.data(), keys, width);
    auto out = rt.download(rt.attention(a, b, c, heads));
    for (int i = 0; i < rows * width; ++i) {
        float expected = float((i / dim) % heads + num / den);
        close(std::ldexp(out[i], -17), expected, expected * .006f);
    }
}

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || !count) return 77;
    Runtime rt(0, DType::BF16);
    int major = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0) != cudaSuccess) return 1;
#ifdef FASTDIT_TEST_LEGACY
    if (rt.nativeBfloat16()) return 1;
#else
    if (rt.nativeBfloat16() != (major >= 8)) return 1;
#endif
    std::cout << (rt.nativeBfloat16() ? "BF16" : "scaled FP16") << " GEMM and attention\n";
    linear(rt);
    longAttention(rt, 129, 4097, 33, 16);
    longAttention(rt, 513, 531, 2, 128);
    packed(rt);
    attention(rt, 64, true, false, false);
    attention(rt, 72, false, false, false);
    attention(rt, 128, false, true, false);
    attention(rt, 64, false, false, true);
    Runtime half(0, DType::FP16);
    attention(half, 64, false, false, false);
    packed(half);
    std::vector<float> ones(16 * 16, 1.f);
    auto input = half.upload(ones.data(), 16, 16), bias = half.upload(ones.data(), 1, 16);
    for (float v : half.download(half.linear(input, input, &bias))) close(v, 17.f, 0);

}
