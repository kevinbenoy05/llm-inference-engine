#pragma once
#include "tensor.hpp"

namespace engine{
        Tensor silu(const Tensor& x);
        Tensor softmax(const Tensor& x);
        Tensor rms_norm(const Tensor& x, const Tensor& weight, float eps = 1e-5f);
        Tensor matmul(const Tensor& a, const Tensor& b);
}
