#pragma once
#include <cstddef>
#include <istream>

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
    Config read_config(std::istream& in);
}