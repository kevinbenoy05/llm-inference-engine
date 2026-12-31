#include "generate.hpp"
#include "sampler.hpp"
#include <utility>
namespace engine{
    std::vector<size_t> generate(std::vector<size_t> tokens, size_t n_new, const Config& config, const Weights& w){
        std::mt19937 rng; // never used, temperature 0 is greedy
        return generate(std::move(tokens), n_new, config, w, 0.0f, 1.0f, rng);
    }
    std::vector<size_t> generate(std::vector<size_t> tokens, size_t n_new, const Config& config, const Weights& w, float temperature, float top_p, std::mt19937& rng){
        size_t added = 0;
        while (added < n_new && tokens.size() < config.max_seq_len){
            Tensor logits = forward(tokens, config, w);
            size_t next = sample_top_p(logits, temperature, top_p, rng);
            tokens.push_back(next);
            added += 1;
        }
        return tokens;
    }
}
