#include "test_utils.hpp"

#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <utility>
#include <vector>

// Reads `count` values of type T from the file, or throws if it is too short.
template <typename T>
static std::vector<T> read_values(std::ifstream& file, size_t count) {
    std::vector<T> values(count);
    file.read(reinterpret_cast<char*>(values.data()),
              static_cast<std::streamsize>(count * sizeof(T)));
    if (!file) throw std::runtime_error("reference file is too short");
    return values;
}

engine::Tensor load_reference(const std::string& name) {
    // REFERENCE_DIR is set in CMakeLists.txt, so tests work from any folder.
    std::string path = std::string(REFERENCE_DIR) + "/" + name + ".bin";
    std::ifstream file(path, std::ios::binary);
    if (!file) throw std::runtime_error("can't open " + path);

    size_t ndim = read_values<std::uint64_t>(file, 1)[0];
    std::vector<std::uint64_t> dims = read_values<std::uint64_t>(file, ndim);
    std::vector<size_t> shape(dims.begin(), dims.end());

    size_t n = 1;
    for (size_t d : shape) n *= d;
    std::vector<float> data = read_values<float>(file, n);
    return engine::Tensor(std::move(shape), std::move(data));
}
