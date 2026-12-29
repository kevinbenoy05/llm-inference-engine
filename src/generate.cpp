#include "generate.hpp"
#include "sampler.hpp"
namespace engine{
    std::vector<size_t> generate(std::vector<size_t> tokens, size_t n_new, const Config& config, const Weights& w){
        size_t added = 0;
        while (added < n_new && tokens.size() < config.max_seq_len){
            Tensor logits = forward(tokens, config, w);
            size_t next = sample_greedy(logits);
            tokens.push_back(next);
            added += 1;
        }
        return tokens;
    }
} 