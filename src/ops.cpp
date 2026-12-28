#include "ops.hpp"
#include <cmath>
#include <stdexcept>
#include <limits>

namespace engine{
    namespace{
        float sigmoid(float x){
            return 1 / (1 + std::exp(-1 * x));
        }
        Tensor take_cols(const Tensor& x, size_t start, size_t count){
            size_t row_len = x.shape()[x.ndim() - 1];
            size_t num_rows = x.numel() / row_len;
            Tensor out = Tensor({num_rows, count});
            for (size_t r = 0; r < num_rows; r++){
                for (size_t c = 0; c < count; c ++){
                    out.data()[r * count + c] = x.data()[r * row_len + start + c];
                }
            }
            return out;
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
    Tensor linear(const Tensor& x, const Tensor& w){ //Run x through w -> row matrix multuplcation
        if (x.ndim() != 2 || w.ndim() != 2){
            throw std::invalid_argument("Incorrect dimensions.");
        }
        if (x.shape()[1] != w.shape()[1]){
            throw std::invalid_argument("Cannot multiply matrices due to shape.");
        }
        Tensor out = Tensor({x.shape()[0], w.shape()[0]});

        for (size_t i = 0; i<x.shape()[0]; i++){ // # Rows in A
            for (size_t j=0; j<w.shape()[0]; j++){ // # Cols in B
                float sum = 0;
                for (size_t p = 0; p < w.shape()[1]; p++){ // # Col length in B
                    sum += x.data()[i * x.strides()[0] + p * x.strides()[1]] * w.data()[j * w.strides()[0] + p * w.strides()[1]];
                }
                out.data()[i * out.strides()[0] + j * out.strides()[1]] = sum;
            }
        }
        return out;
    }
    Tensor feed_forward(const Tensor& x, const Tensor& w1, const Tensor& w2, const Tensor& w3){
        Tensor a = silu(linear(x, w1));
        Tensor b = linear(x, w3);
        for (size_t i = 0; i < a.numel(); i++){
            a.data()[i] *= b.data()[i];
        }
        return linear(a, w2);
    }
    Tensor rope(const Tensor& x){
        if (x.ndim() != 2 or x.shape()[1] % 2 != 0){
            throw std::invalid_argument("Shape is incorrect");
        }
        Tensor out = Tensor(x.shape());
        size_t head_size = x.shape()[1];
        for (size_t pos = 0; pos < x.shape()[0]; pos++) {
            for (size_t i = 0; i < x.shape()[1]; i += 2) {
                float angle = static_cast<float>(pos) / std::pow(10000.0f, static_cast<float>(i) / static_cast<float>(head_size));
                size_t slot = pos * x.strides()[0] + i; // Where pair starts
                float a = x.data()[slot];
                float b = x.data()[slot + 1];
                float c = std::cos(angle);
                float s = std::sin(angle);
                out.data()[slot] = a * c - b * s;
                out.data()[slot + 1] = a * s + b * c;
            }
        }
        return out;
    }
    Tensor attention(const Tensor& x, const Tensor& wq, const Tensor& wk, const Tensor& wv, const Tensor& wo, size_t n_heads, size_t n_kv_heads){
        Tensor q = linear(x, wq);
        Tensor k = linear(x, wk);
        Tensor v = linear(x, wv);
        size_t seq_len = x.shape()[0]; // # tokens, one per row
        size_t head_size = x.shape()[1] / n_heads; // #numbers each head gets
        Tensor all = Tensor({seq_len, n_heads * head_size});
        for (size_t h = 0; h < n_heads; h++){
            size_t g = h / (n_heads/n_kv_heads) ; // which k and v head uses
            Tensor qh = rope(take_cols(q, h * head_size, head_size));
            Tensor kh = rope(take_cols(k, g * head_size, head_size));
            Tensor vh = take_cols(v, g * head_size, head_size);
            Tensor scores = linear(qh, kh);
            size_t row_len = scores.shape()[scores.ndim() - 1];
            for(size_t r = 0; r < scores.shape()[0]; r++){
                for (size_t c = 0; c < row_len; c++){
                    if (c > r){
                        scores.data()[r * row_len + c] = - std::numeric_limits<float>::infinity();
                    }
                    else{
                        scores.data()[r * row_len + c] /= std::sqrt(static_cast<float>(head_size));
                    }
                }
            }
            Tensor result = matmul(softmax(scores), vh);
            for (size_t r = 0; r < seq_len; r++){
                for (size_t c = 0; c < head_size; c++){
                    all.data()[r * (n_heads * head_size) + h * head_size + c] = result.data()[r * head_size + c];
                }
            }
        }
        return linear(all, wo);
    }
}
