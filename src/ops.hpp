#pragma once
#include "tensor.hpp"

namespace engine{
        Tensor silu(const Tensor& x);
        Tensor softmax(const Tensor& x);
        Tensor rms_norm(const Tensor& x, const Tensor& weight, float eps = 1e-5f);
        Tensor matmul(const Tensor& a, const Tensor& b);
        Tensor linear(const Tensor& x, const Tensor& w);
        Tensor feed_forward(const Tensor& x, const Tensor& w1, const Tensor& w2, const Tensor& w3);
        Tensor rope(const Tensor& x);
        Tensor attention(const Tensor& x, const Tensor& wq, const Tensor& wk, const Tensor& wv, const Tensor& wo, size_t n_heads, size_t n_kv_heads);
}
