// Acceptance tests for loading the model file.
// Your job: declare Config, Weights, read_config and read_weights in src/model.hpp,
// and write both functions in src/model.cpp.

#include "model.hpp"
#include "test_utils.hpp"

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

// ---------- weights ----------

// A tiny model. Its fake weights are 0, 1, 2, 3, ... in file order, so the first
// float of each tensor shows whether it was read from the right place.
static const engine::Config kTiny{.dim = 4, .hidden_dim = 3, .n_layers = 2, .n_heads = 2,
                                  .n_kv_heads = 1, .vocab_size = 5, .max_seq_len = 8};
static const size_t kTinyFloats = 208;

static std::istringstream fake_weights(size_t count) {
    std::vector<float> values(count);
    for (size_t i = 0; i < count; ++i) values[i] = static_cast<float>(i);
    return std::istringstream(std::string(reinterpret_cast<const char*>(values.data()),
                                          count * sizeof(float)));
}

static void expect_tensor(const engine::Tensor& t, std::vector<size_t> shape, float first) {
    EXPECT_EQ(t.shape(), shape);
    EXPECT_EQ(t.data()[0], first);
}

TEST(Weights, ReadsEveryTensorInFileOrder) {
    std::istringstream file = fake_weights(kTinyFloats);
    engine::Weights w = engine::read_weights(file, kTiny);

    ASSERT_EQ(w.attention_norm.size(), 2u);
    ASSERT_EQ(w.wq.size(), 2u);
    ASSERT_EQ(w.wk.size(), 2u);
    ASSERT_EQ(w.wv.size(), 2u);
    ASSERT_EQ(w.wo.size(), 2u);
    ASSERT_EQ(w.ffn_norm.size(), 2u);
    ASSERT_EQ(w.w1.size(), 2u);
    ASSERT_EQ(w.w2.size(), 2u);
    ASSERT_EQ(w.w3.size(), 2u);

    expect_tensor(w.token_embedding, {5, 4}, 0);
    expect_tensor(w.attention_norm[0], {4}, 20);
    expect_tensor(w.attention_norm[1], {4}, 24);
    expect_tensor(w.wq[0], {4, 4}, 28);
    expect_tensor(w.wq[1], {4, 4}, 44);
    expect_tensor(w.wk[0], {2, 4}, 60);  // n_kv_heads is 1, so wk and wv are smaller
    expect_tensor(w.wk[1], {2, 4}, 68);
    expect_tensor(w.wv[0], {2, 4}, 76);
    expect_tensor(w.wv[1], {2, 4}, 84);
    expect_tensor(w.wo[0], {4, 4}, 92);
    expect_tensor(w.wo[1], {4, 4}, 108);
    expect_tensor(w.ffn_norm[0], {4}, 124);
    expect_tensor(w.ffn_norm[1], {4}, 128);
    expect_tensor(w.w1[0], {3, 4}, 132);
    expect_tensor(w.w1[1], {3, 4}, 144);
    expect_tensor(w.w2[0], {4, 3}, 156);
    expect_tensor(w.w2[1], {4, 3}, 168);
    expect_tensor(w.w3[0], {3, 4}, 180);
    expect_tensor(w.w3[1], {3, 4}, 192);
    expect_tensor(w.final_norm, {4}, 204);
}

TEST(Weights, FileTooShortThrows) {
    std::istringstream file = fake_weights(kTinyFloats - 1);
    EXPECT_THROW(engine::read_weights(file, kTiny), std::runtime_error);
}

TEST(Weights, ReadsStories15M) {
    std::ifstream file(std::string(MODELS_DIR) + "/stories15M.bin", std::ios::binary);
    if (!file) GTEST_SKIP() << "models/stories15M.bin is not downloaded";
    engine::Config c = engine::read_config(file);
    engine::Weights w = engine::read_weights(file, c);
    // Expected values were read from the same file with NumPy.
    EXPECT_FLOAT_EQ(w.token_embedding.at({0, 0}), -0.0598246455f);
    EXPECT_FLOAT_EQ(w.wq[5].at({287, 287}), 0.0315711647f);
    EXPECT_FLOAT_EQ(w.w2[3].at({1, 2}), 0.0189832356f);
    EXPECT_FLOAT_EQ(w.final_norm.at({287}), 6.90942049f);
    // Only the old position tables should be left: 2 tables of 256 x 24 floats.
    std::streampos here = file.tellg();
    file.seekg(0, std::ios::end);
    EXPECT_EQ(file.tellg() - here, 2 * 256 * 24 * 4);
}

// ---------- forward pass ----------

TEST(Forward, TokenOutOfRangeThrows) {
    std::istringstream file = fake_weights(kTinyFloats);
    engine::Weights w = engine::read_weights(file, kTiny);
    EXPECT_EQ(engine::forward({0, 4}, kTiny, w).shape(), (std::vector<size_t>{2, 5}));
    EXPECT_THROW(engine::forward({0, 5}, kTiny, w), std::out_of_range);  // vocab_size is 5
}

TEST(Forward, Stories15MLogitsMatchPyTorch) {
    std::ifstream file(std::string(MODELS_DIR) + "/stories15M.bin", std::ios::binary);
    if (!file) GTEST_SKIP() << "models/stories15M.bin is not downloaded";
    engine::Config c = engine::read_config(file);
    engine::Weights w = engine::read_weights(file, c);

    engine::Tensor logits = engine::forward({1, 9038, 2501, 263, 931}, c, w);  // "Once upon a time"
    EXPECT_TRUE(allclose(logits, load_reference("stories15M_logits"), 1e-4f, 1e-3f));
}
