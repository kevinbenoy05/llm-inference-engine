#include "ops.hpp"
#include <cmath>
#include <stdexcept>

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
    Tensor softmax(const Tensor& x){
        Tensor out = Tensor(x.shape());
        size_t row_len = x.shape()[x.ndim() - 1];
        size_t num_rows = x.numel() / row_len;
        for (size_t r = 0; r < num_rows; r++){ // Have to do this for each row
            size_t start = r * row_len;
            float sum = 0.0;
            float max = x.data()[start];
            for(size_t i = 0; i < row_len; i++){ //find max
                if (x.data()[start+i] > max){
                    max = x.data()[start+i];
                }
            }
            for(size_t i = 0; i < row_len; i++){ //e^x calcultions
                out.data()[start+i] = std::exp(x.data()[start+i] - max);
                sum += out.data()[start+i];
            }
            for (size_t i = 0; i < row_len; i++){ // divide by sum all numbers
                out.data()[start + i] /= sum;
            }
        }
        return out;
    }
    Tensor rms_norm(const Tensor& x, const Tensor& weight, float eps){
        Tensor out = Tensor(x.shape());
        size_t row_len = x.shape()[x.ndim() - 1];
        if (weight.numel() != row_len){
            throw std::invalid_argument("Weight should be the same length as one row of the tensor.");
        }
        size_t num_rows = x.numel() / row_len;
        for (size_t r = 0; r < num_rows; r++){ // Have to do this for each row
            size_t start = r * row_len;
            float rms = 0.0;
            for (size_t i = 0; i < row_len; i++){
                rms += x.data()[start + i] * x.data()[start + i];
            }
            rms = std::sqrt(rms / float(row_len) + eps);
            for (size_t i = 0; i < row_len; i++){
                out.data()[start + i] = x.data()[start + i] / rms * weight.data()[i]; 
            }
        }
        return out;
    }
    Tensor matmul(const Tensor& a, const Tensor& b){
        if (a.ndim() != 2 || b.ndim() != 2){
            throw std::invalid_argument("Incorrect dimensions.");
        }
        if (a.shape()[1] != b.shape()[0]){
            throw std::invalid_argument("Cannot multiply matrices due to shape.");
        }
        Tensor out = Tensor({a.shape()[0], b.shape()[1]});

        for (size_t i = 0; i<a.shape()[0]; i++){ // # Rows in A
            for (size_t j=0; j<b.shape()[1]; j++){ // # Cols in B
                float sum = 0;
                for (size_t p = 0; p < b.shape()[0]; p++){ // # Col length in B
                    sum += a.data()[i * a.strides()[0] + p * a.strides()[1]] * b.data()[p * b.strides()[0] + j * b.strides()[1]];
                }
                out.data()[i * out.strides()[0] + j * out.strides()[1]] = sum;
            }
        }
        return out;
    }
}
