#include "tokenizer.hpp"
#include <cstdint>
#include <stdexcept>

namespace engine{
    namespace{
        const size_t START = 1; // <s>
        const size_t FIRST_BYTE = 3; // IDs 3 to 258 are the raw bytes 0 to 255
        const size_t N_BYTES = 256;

        std::int32_t read_int(std::istream& in){
            std::int32_t value = 0;
            in.read(reinterpret_cast<char*>(&value), sizeof(value));
            if (!in){
                throw std::runtime_error("Tokenizer file is too short.");
            }
            return value;
        }
        float read_float(std::istream& in){
            float value = 0;
            in.read(reinterpret_cast<char*>(&value), sizeof(value));
            if (!in){
                throw std::runtime_error("Tokenizer file is too short.");
            }
            return value;
        }
        std::string read_piece(std::istream& in){
            std::int32_t length = read_int(in);
            if (length < 0){ // check before the cast, -1 would become a huge size_t
                throw std::runtime_error("Piece length cannot be negative.");
            }
            std::string piece(static_cast<size_t>(length), '\0');
            in.read(piece.data(), length);
            if (!in){
                throw std::runtime_error("Tokenizer file is too short.");
            }
            return piece;
        }
        bool continues_character(char c){ // UTF-8: bytes like 10xxxxxx belong to the character before them
            return (static_cast<unsigned char>(c) & 0xC0) == 0x80;
        }
    }
    Tokenizer::Tokenizer(std::istream& in, size_t vocab_size){
        read_int(in); // longest piece length, not needed
        for (size_t i = 0; i < vocab_size; i++){
            float score = read_float(in);
            std::string piece = read_piece(in);
            pieces_.push_back(piece);
            scores_.push_back(score);
            ids_[piece] = i;
        }
    }
    std::string Tokenizer::decode(size_t previous, size_t token) const {
        if (token >= pieces_.size()){
            throw std::out_of_range("Token is not in the vocabulary.");
        }
        if (token < FIRST_BYTE){ // <unk>, <s>, </s> print nothing
            return "";
        }
        if (token < FIRST_BYTE + N_BYTES){
            return std::string(1, static_cast<char>(token - FIRST_BYTE)); // 1 char, works for a zero byte too
        }
        std::string piece = pieces_[token];
        if (previous == START && !piece.empty() && piece[0] == ' '){ // undo the space encode adds
            return piece.substr(1);
        }
        return piece;
    }
    std::vector<size_t> Tokenizer::encode(const std::string& text) const {
        std::vector<size_t> tokens = {START};
        if (text.empty()){
            return tokens;
        }
        std::string spaced = " " + text; // Llama puts a space before the text

        // Step 1: one token per character
        size_t start = 0;
        while (start < spaced.size()){
            size_t end = start + 1;
            while (end < spaced.size() && end - start < 4 && continues_character(spaced[end])){ // max 4 bytes
                end++;
            }
            std::string character = spaced.substr(start, end - start);
            if (ids_.count(character) > 0){
                tokens.push_back(ids_.at(character));
            }
            else{ // not in the vocabulary, so use its raw bytes
                for (char c:character){
                    tokens.push_back(static_cast<unsigned char>(c) + FIRST_BYTE); // unsigned, or 0xC3 is negative
                }
            }
            start = end;
        }

        // Step 2: keep merging the pair with the best score
        while (true){
            bool found = false;
            float best_score = 0;
            size_t best_idx = 0; // where the best pair starts
            size_t best_id = 0; // token that replaces the pair
            for (size_t i = 1; i + 1 < tokens.size(); i++){ // start at 1 to skip <s>
                std::string joined = pieces_[tokens[i]] + pieces_[tokens[i + 1]];
                if (ids_.count(joined) == 0){
                    continue;
                }
                size_t id = ids_.at(joined);
                if (!found || scores_[id] > best_score){ // > and not >=, so ties go to the left
                    found = true;
                    best_score = scores_[id];
                    best_idx = i;
                    best_id = id;
                }
            }
            if (!found){
                break;
            }
            tokens[best_idx] = best_id;
            tokens.erase(tokens.begin() + static_cast<std::ptrdiff_t>(best_idx) + 1); // remove the right half
        }
        return tokens;
    }
}
