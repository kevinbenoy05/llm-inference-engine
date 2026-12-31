#pragma once
#include "tensor.hpp"
#include <cstddef>
#include <random>
namespace engine{
    size_t sample_greedy(const Tensor& logits);
    size_t sample_temperature(const Tensor& logits, float temperature, std::mt19937& rng);
    size_t sample_top_p(const Tensor& logits, float temperature, float top_p, std::mt19937& rng);
}