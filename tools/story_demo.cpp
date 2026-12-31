// Continues your prompt, printing each word as soon as it is picked.
// Run it from the project root. Everything after the prompt is optional:
//   ./build-release/story_demo "prompt" n_new temperature top_p seed
//   ./build-release/story_demo "Once upon a time" 10 0.8 0.9 42

#include "generate.hpp"
#include "model.hpp"
#include "tokenizer.hpp"
#include <exception>
#include <fstream>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

int main(int argc, char** argv){
    try{
        std::string prompt = "Once upon a time";
        size_t n_new = 10; // how many tokens to add
        float temperature = 0.8f; // 0 is greedy
        float top_p = 0.9f;
        std::mt19937 rng(std::random_device{}()); // different story each run, unless a seed is given
        if (argc > 1){
            prompt = argv[1];
        }
        if (argc > 2){
            n_new = std::stoul(argv[2]);
        }
        if (argc > 3){
            temperature = std::stof(argv[3]);
        }
        if (argc > 4){
            top_p = std::stof(argv[4]);
        }
        if (argc > 5){
            rng.seed(static_cast<std::mt19937::result_type>(std::stoul(argv[5])));
        }

        std::ifstream model_file("models/stories15M.bin", std::ios::binary);
        if (!model_file){
            throw std::runtime_error("models/stories15M.bin not found (run from the project root)");
        }
        engine::Config config = engine::read_config(model_file);
        engine::Weights weights = engine::read_weights(model_file, config);

        std::ifstream vocab_file("models/tokenizer.bin", std::ios::binary);
        if (!vocab_file){
            throw std::runtime_error("models/tokenizer.bin not found (run from the project root)");
        }
        engine::Tokenizer tokenizer(vocab_file, config.vocab_size);

        std::vector<size_t> tokens = tokenizer.encode(prompt);
        std::cout << prompt << std::flush; // flush sends it to the screen right away

        for (size_t i = 0; i < n_new; i++){
            size_t before = tokens.size();
            tokens = engine::generate(tokens, 1, config, weights, temperature, top_p, rng); // one token at a time
            if (tokens.size() == before){ // hit max_seq_len
                break;
            }
            size_t next = tokens.back();
            if (next == 1 || next == 2){ // <s> or </s>: story is over
                break;
            }
            std::cout << tokenizer.decode(tokens[tokens.size() - 2], next) << std::flush;
        }
        std::cout << "\n";
    }
    catch (const std::exception& e){
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
}
