// Acceptance tests for the generation loop.
// generate is declared in src/generate.hpp and written in src/generate.cpp.
//
//   std::vector<size_t> generate(std::vector<size_t> tokens, size_t n_new,
//                                const Config& config, const Weights& w);
//
// Returns the prompt followed by up to n_new new tokens, each picked by sample_greedy.
// Stops early if the list reaches config.max_seq_len tokens.

#include "generate.hpp"

#include <gtest/gtest.h>

#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

using Tokens = std::vector<size_t>;

// A tiny made-up model, so most of these tests are instant. Its longest text is 8 tokens.
static const engine::Config kTiny{.dim = 4, .hidden_dim = 3, .n_layers = 2, .n_heads = 2,
                                  .n_kv_heads = 1, .vocab_size = 5, .max_seq_len = 8};

static engine::Weights tiny_weights() {
    std::vector<float> values(208);
    for (size_t i = 0; i < values.size(); ++i) values[i] = static_cast<float>(i % 7) * 0.1f - 0.3f;
    std::istringstream file(std::string(reinterpret_cast<const char*>(values.data()),
                                        values.size() * sizeof(float)));
    return engine::read_weights(file, kTiny);
}

TEST(Generate, KeepsPromptAndAddsNewTokens) {
    Tokens out = engine::generate({3, 1}, 4, kTiny, tiny_weights());
    ASSERT_EQ(out.size(), 6u);
    EXPECT_EQ(out[0], 3u);
    EXPECT_EQ(out[1], 1u);
}

TEST(Generate, ZeroNewTokensReturnsThePrompt) {
    EXPECT_EQ(engine::generate({3, 1}, 0, kTiny, tiny_weights()), (Tokens{3, 1}));
}

TEST(Generate, StopsAtMaxSeqLen) {
    EXPECT_EQ(engine::generate({3, 1}, 100, kTiny, tiny_weights()).size(), 8u);
}

TEST(Generate, FullPromptAddsNothing) {
    Tokens prompt{0, 1, 2, 3, 4, 0, 1, 2};  // already 8 tokens
    EXPECT_EQ(engine::generate(prompt, 5, kTiny, tiny_weights()), prompt);
}

TEST(Generate, MatchesPyTorchOnStories15M) {
    std::ifstream file(std::string(MODELS_DIR) + "/stories15M.bin", std::ios::binary);
    if (!file) GTEST_SKIP() << "models/stories15M.bin is not downloaded";
    engine::Config c = engine::read_config(file);
    engine::Weights w = engine::read_weights(file, c);

    // "Once upon a time", then the 5 tokens PyTorch picks with greedy sampling.
    EXPECT_EQ(engine::generate({1, 9038, 2501, 263, 931}, 5, c, w),
              (Tokens{1, 9038, 2501, 263, 931, 29892, 727, 471, 263, 2217}));
}

TEST(Generate, TemperatureZeroMatchesGreedy) {
    std::mt19937 rng(1);
    EXPECT_EQ(engine::generate({3, 1}, 6, kTiny, tiny_weights(), 0.0f, 1.0f, rng),
              engine::generate({3, 1}, 6, kTiny, tiny_weights()));
}

TEST(Generate, SeedControlsTheStory) {
    auto run = [](unsigned seed) {
        std::mt19937 rng(seed);
        return engine::generate({3, 1}, 6, kTiny, tiny_weights(), 1.0f, 1.0f, rng);
    };
    EXPECT_EQ(run(7), run(7));
    // Different seeds should not all give the same tokens.
    bool any_different = false;
    for (unsigned seed = 0; seed < 20; ++seed) any_different = any_different || run(seed) != run(7);
    EXPECT_TRUE(any_different);
}
