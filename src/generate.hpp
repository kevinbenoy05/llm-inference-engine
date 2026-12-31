#pragma once
#include <vector>
#include <cstddef>
#include <random>
#include "model.hpp"
namespace engine{
    std::vector<size_t> generate(std::vector<size_t> tokens, size_t n_new, const Config& config, const Weights& w); // greedy
    std::vector<size_t> generate(std::vector<size_t> tokens, size_t n_new, const Config& config, const Weights& w, float temperature, float top_p, std::mt19937& rng);
}
