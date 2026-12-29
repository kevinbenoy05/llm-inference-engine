#pragma once
#include "tensor.hpp"
#include <cstddef>
namespace engine{
    size_t sample_greedy(const Tensor& logits);
}