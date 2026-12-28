#include "model.hpp"
#include "tensor.hpp"
#include "ops.hpp"
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

namespace engine {
    namespace {
        size_t read_int(std::istream& in){
            std::int32_t value = 0;
            in.read(reinterpret_cast<char*>(&value), sizeof(value)); //size of int32 is 4 bytes so its ok
            if (!in) {
                throw std::runtime_error("Model file is too short.");
            }
            if (value <= 0){
                throw std::runtime_error("Value must be greater than 0.");
            }
            return static_cast<size_t>(value);
        }
        Tensor read_tensor(std::istream& in, std::vector<size_t> shape){
            size_t n = 1;
            for (size_t s:shape){
                n *= s;
            }
            std::vector<float> data(n);
            in.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(n * sizeof(float)));
            if (!in){
                throw std::runtime_error("Read failed");
            }
            return Tensor(std::move(shape), std::move(data));
        }
        std::vector<Tensor> read_layers(std::istream& in, size_t n_layers, std::vector<size_t> shape){
            std::vector<Tensor> tensors;
            for (size_t i = 0; i < n_layers; i++){
                tensors.push_back(read_tensor(in, shape)); // add tensors 1 by one
            }
            return tensors;
        }
        void add_to(Tensor& x, const Tensor& y){
            for (size_t i = 0; i<x.numel(); i++){
                x.data()[i] += y.data()[i];
            }
        }
    }
    Config read_config(std::istream& in){
        return Config{read_int(in), read_int(in), read_int(in), read_int(in), read_int(in), read_int(in), read_int(in)};
    }
    Weights read_weights(std::istream& in, const Config& config){
        size_t head_size = config.dim / config.n_heads;
        size_t n_layers = config.n_layers;
        return Weights{
            read_tensor(in, {config.vocab_size, config.dim}),                       // token_embedding
            read_layers(in, n_layers, {config.dim}),                                // attention_norm
            read_layers(in, n_layers, {config.n_heads * head_size, config.dim}),    // wq
            read_layers(in, n_layers, {config.n_kv_heads * head_size, config.dim}), // wk
            read_layers(in, n_layers, {config.n_kv_heads * head_size, config.dim}), // wv
            read_layers(in, n_layers, {config.dim, config.n_heads * head_size}),    // wo
            read_layers(in, n_layers, {config.dim}),                                // ffn_norm
            read_layers(in, n_layers, {config.hidden_dim, config.dim}),             // w1
            read_layers(in, n_layers, {config.dim, config.hidden_dim}),             // w2
            read_layers(in, n_layers, {config.hidden_dim, config.dim}),             // w3
            read_tensor(in, {config.dim}),                                          // final_norm
        };
    }
    Tensor forward(const std::vector<size_t>& tokens, const Config& config, const Weights& w){
        Tensor x = Tensor({tokens.size(), config.dim});
        size_t x_row_len = x.shape()[x.ndim() - 1];
        size_t w_row_len = w.token_embedding.shape()[w.token_embedding.ndim() - 1];
        for (size_t t = 0; t < tokens.size(); t++) {
            if (tokens[t] >= config.vocab_size){
                throw std::out_of_range("Tokens is greater than max tokens. ");
            }
            for(size_t i = 0; i<config.dim; i++){
                x.data()[t * x_row_len + i] = w.token_embedding.data()[tokens[t] * w_row_len + i];
            }
        }
        for(size_t l = 0; l < config.n_layers; l++){
            add_to(x, attention(rms_norm(x, w.attention_norm[l]), w.wq[l], w.wk[l], w.wv[l], w.wo[l], config.n_heads, config.n_kv_heads));
            add_to(x, feed_forward(rms_norm(x, w.ffn_norm[l]), w.w1[l], w.w2[l], w.w3[l]));
        }
        Tensor rms = rms_norm(x, w.final_norm);
        return linear(rms, w.token_embedding);
    }
}