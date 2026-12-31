#include "tokenizer.hpp"
#include <stdexcept>

// Parameter names are commented out because -Werror rejects unused ones.
// Uncomment each name when you start that function.
namespace engine{
    // Step 1
    Tokenizer::Tokenizer(std::istream& /*in*/, size_t /*vocab_size*/){
        throw std::logic_error("TODO: Tokenizer constructor");
    }

    // Step 1
    std::string Tokenizer::decode(size_t /*previous*/, size_t /*token*/) const {
        throw std::logic_error("TODO: decode");
    }

    // Step 2
    std::vector<size_t> Tokenizer::encode(const std::string& /*text*/) const {
        throw std::logic_error("TODO: encode");
    }
}
