#pragma once
#include <cstddef>
#include <istream>
#include <string>
#include <unordered_map>
#include <vector>

namespace engine{
    class Tokenizer {
    public:
        Tokenizer(std::istream& in, size_t vocab_size);
        std::vector<size_t> encode(const std::string& text) const;
        std::string decode(size_t previous, size_t token) const;
    private:
        std::vector<std::string> pieces_; // ID -> text
        std::vector<float> scores_; // ID -> score
        std::unordered_map<std::string, size_t> ids_; // text -> ID
    };
}
