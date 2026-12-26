#include "model.hpp"
#include <cstdint>
#include <stdexcept>

namespace engine {
    namespace {
        size_t read_int(std::istream& in){
            std::int32_t value = 0;
            in.read(reinterpret_cast<char*>(&value), sizeof(value)); //size of int32 is 4 bytes so its ok
            if (!in) {
                throw std::runtime_error("Model file is too short.");
            }
            if (value <= 0){
                throw std::runtime_error("Value must be greater than 0.");
            }
            return static_cast<size_t>(value);
        }
    }
    Config read_config(std::istream& in){
        Config out;
        out.dim = read_int(in);
        out.hidden_dim = read_int(in);
        out.n_layers = read_int(in);
        out.n_heads = read_int(in);
        out.n_kv_heads = read_int(in);
        out.vocab_size = read_int(in);
        out.max_seq_len = read_int(in);
        return out;
    }
}