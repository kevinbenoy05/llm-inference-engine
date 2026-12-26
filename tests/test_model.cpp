// Acceptance tests for loading the model file.
// Your job: declare Config and read_config in src/model.hpp, and write read_config in src/model.cpp.

#include "model.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

// Builds a fake file in memory, so these tests don't need the real model.
static std::istringstream fake_file(const std::vector<std::int32_t>& values) {
    return std::istringstream(std::string(reinterpret_cast<const char*>(values.data()),
                                          values.size() * sizeof(std::int32_t)));
}

TEST(Config, ReadsFieldsInOrder) {
    std::istringstream file = fake_file({8, 16, 2, 4, 3, 100, 32});
    engine::Config c = engine::read_config(file);
    EXPECT_EQ(c.dim, 8u);
    EXPECT_EQ(c.hidden_dim, 16u);
    EXPECT_EQ(c.n_layers, 2u);
    EXPECT_EQ(c.n_heads, 4u);
    EXPECT_EQ(c.n_kv_heads, 3u);
    EXPECT_EQ(c.vocab_size, 100u);
    EXPECT_EQ(c.max_seq_len, 32u);
}

TEST(Config, FileTooShortThrows) {
    std::istringstream file = fake_file({8, 16, 2});
    EXPECT_THROW(engine::read_config(file), std::runtime_error);
}

TEST(Config, ZeroOrNegativeThrows) {
    std::istringstream zero = fake_file({0, 16, 2, 4, 4, 100, 32});
    EXPECT_THROW(engine::read_config(zero), std::runtime_error);
    std::istringstream negative = fake_file({8, 16, 2, 4, 4, -100, 32});
    EXPECT_THROW(engine::read_config(negative), std::runtime_error);
}

TEST(Config, ReadsStories15M) {
    std::ifstream file(std::string(MODELS_DIR) + "/stories15M.bin", std::ios::binary);
    if (!file) GTEST_SKIP() << "models/stories15M.bin is not downloaded";
    engine::Config c = engine::read_config(file);
    EXPECT_EQ(c.dim, 288u);
    EXPECT_EQ(c.hidden_dim, 768u);
    EXPECT_EQ(c.n_layers, 6u);
    EXPECT_EQ(c.n_heads, 6u);
    EXPECT_EQ(c.n_kv_heads, 6u);
    EXPECT_EQ(c.vocab_size, 32000u);
    EXPECT_EQ(c.max_seq_len, 256u);
}
