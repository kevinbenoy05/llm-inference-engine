#pragma once
#include "tensor.hpp"
#include <cstddef>
#include <istream>
#include <vector>

namespace engine{
    struct Config {
        size_t dim; // How many #s represent each word peice (token)
        size_t hidden_dim; //Wider size used inside feed forward layer
        size_t n_layers; //How many times main block repeats
        size_t n_heads; //Attention heads
        size_t n_kv_heads; //Same as n_heads, but different in SmolLM2
        size_t vocab_size; //how many tokens it knows
        size_t max_seq_len; //Longest text it can handle
    };
    struct Weights {
        Tensor token_embedding;
        std::vector<Tensor> attention_norm, wq, wk, wv, wo, ffn_norm, w1, w2, w3;
        Tensor final_norm;
    };
    Config read_config(std::istream& in);
    Weights read_weights(std::istream& in, const Config& config);
    Tensor forward(const std::vector<size_t>& tokens, const Config& config, const Weights& w);
}