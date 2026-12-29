// Prints a story as token IDs, one per line, as soon as each one is picked.
// scripts/decode.py turns the IDs into words. Run both from the project root:
//   ./build-release/story_demo 40 | python3 scripts/decode.py

#include "generate.hpp"
#include "model.hpp"

#include <exception>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    try {
        size_t n_new = argc > 1 ? std::stoul(argv[1]) : 40;  // how many tokens to add

        std::ifstream file("models/stories15M.bin", std::ios::binary);
        if (!file) throw std::runtime_error("models/stories15M.bin not found (run from the project root)");
        engine::Config config = engine::read_config(file);
        engine::Weights weights = engine::read_weights(file, config);

        std::vector<size_t> tokens{1, 9038, 2501, 263, 931};  // <start> "Once upon a time"
        for (size_t t : tokens) std::cout << t << std::endl;  // endl sends it right away

        for (size_t i = 0; i < n_new; ++i) {
            size_t before = tokens.size();
            tokens = engine::generate(tokens, 1, config, weights);  // ask for one token at a time
            if (tokens.size() == before) break;                       // hit max_seq_len
            if (tokens.back() == 1 || tokens.back() == 2) break;   // <s> or </s>: story is over
            std::cout << tokens.back() << std::endl;
        }
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
}
