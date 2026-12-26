#include "test_utils.hpp"
#include <cmath>

bool allclose(const engine::Tensor& actual, const engine::Tensor& expected, float rtol, float atol){
    if (actual.shape() != expected.shape()){
        return false;
    }
    for (size_t i = 0; i < expected.numel(); i++){
        float difference = std::abs(actual.data()[i] - expected.data()[i]);
        float allowance = atol + rtol * std::abs(expected.data()[i]);
        if (std::isnan(difference) || difference > allowance){
            return false;
        }
    }
    return true;
}