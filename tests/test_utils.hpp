#pragma once
#include "tensor.hpp"

#include <string>

// True if both tensors have the same shape and every element satisfies
//   |actual - expected| <= atol + rtol * |expected|
// Kevin writes this one, in tests/allclose.cpp.
bool allclose(const engine::Tensor& actual, const engine::Tensor& expected,
              float rtol = 1e-5f, float atol = 1e-6f);

// Loads tests/reference/<name>.bin, written by scripts/dump_reference.py.
engine::Tensor load_reference(const std::string& name);
