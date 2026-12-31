#include "sampler.hpp"
#include "ops.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace engine {
    namespace{
        Tensor last_row_probs(const Tensor& logits, float temperature){ // last row of scores -> probabilities
            size_t row_len = logits.shape()[1];
            size_t start = (logits.shape()[0] - 1) * row_len;
            float max = logits.data()[start + sample_greedy(logits)];
            Tensor scaled = Tensor({1, row_len});
            for (size_t i = 0; i < row_len; i++){ // subtract max first, so a tiny temperature can't overflow to +inf
                scaled.data()[i] = (logits.data()[start + i] - max) / temperature;
            }
            return softmax(scaled);
        }
        size_t pick(const Tensor& probs, const std::vector<size_t>& ids, std::mt19937& rng){ // random pick from ids
            double total = 0;
            for (size_t id:ids){
                total += probs.data()[id];
            }
            std::uniform_real_distribution<double> dist(0.0, total);
            double r = dist(rng);
            double sum = 0;
            size_t picked = ids[0];
            for (size_t id:ids){ // walk along until we pass r, bigger probabilities cover more ground
                if (probs.data()[id] <= 0){
                    continue; // never pick something with no chance
                }
                picked = id;
                sum += probs.data()[id];
                if (r < sum){
                    break;
                }
            }
            return picked;
        }
    }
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
    size_t sample_temperature(const Tensor& logits, float temperature, std::mt19937& rng){
        return sample_top_p(logits, temperature, 1.0f, rng); // top_p of 1 keeps every token
    }
    size_t sample_top_p(const Tensor& logits, float temperature, float top_p, std::mt19937& rng){
        if (!std::isfinite(temperature) || temperature < 0){
            throw std::invalid_argument("Temperature must be 0 or more.");
        }
        if (!(top_p > 0 && top_p <= 1)){ // written this way so NaN is rejected too
            throw std::invalid_argument("Top p must be above 0 and at most 1.");
        }
        if (temperature == 0){ // can't divide by 0, and 0 means always take the best
            return sample_greedy(logits);
        }
        if (logits.ndim() != 2){
            throw std::invalid_argument("Logits must be 2D");
        }
        Tensor probs = last_row_probs(logits, temperature);
        std::vector<size_t> ids(probs.numel());
        for (size_t i = 0; i < ids.size(); i++){
            ids[i] = i;
        }
        if (top_p < 1){
            // Sort IDs from most to least likely. The [&probs] part lets the comparison see probs.
            std::stable_sort(ids.begin(), ids.end(), [&probs](size_t a, size_t b){
                return probs.data()[a] > probs.data()[b];
            });
            float sum = 0;
            size_t keep = 0;
            while (keep < ids.size() && sum < top_p){ // smallest group that adds up to top_p
                sum += probs.data()[ids[keep]];
                keep++;
            }
            ids.resize(keep);
        }
        return pick(probs, ids, rng);
    }
}
