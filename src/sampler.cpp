#include "sampler.hpp"
#include <stdexcept>

namespace engine {
    size_t sample_greedy(const Tensor& logits){ // Getting the position of the best score in the last row. 
        if (logits.ndim() != 2){
            throw std::invalid_argument("Logits must be 2D");
        }
        size_t start = (logits.shape()[0] - 1) * logits.shape()[1];
        float best_score = logits.data()[start];
        size_t best_score_idx = start;
        for (size_t i  = 0; i < logits.shape()[1]; i++){
            if (logits.data()[start + i] > best_score){
                best_score_idx = start + i;
                best_score = logits.data()[best_score_idx];
            }
        }
        return best_score_idx - start;
    }
}