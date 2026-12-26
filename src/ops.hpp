#pragma once
#include "tensor.hpp"

namespace engine{
        Tensor silu(const Tensor& x);
        Tensor softmax(const Tensor& x);
}
