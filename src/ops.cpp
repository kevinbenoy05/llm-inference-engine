#include "ops.hpp"
#include <cmath>

namespace engine{
    namespace{
        float sigmoid(float x){
            return 1 / (1 + std::exp(-1 * x));
        }
    }
    Tensor silu(const Tensor& x){
        Tensor out = Tensor(x.shape());
        for (size_t i = 0; i < x.numel(); i++){
            out.data()[i] = x.data()[i] * sigmoid(x.data()[i]);
        }
        return out;
    }
}