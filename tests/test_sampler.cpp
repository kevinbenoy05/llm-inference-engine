// Acceptance tests for picking the next token.
// The functions are declared in src/sampler.hpp and written in src/sampler.cpp.
//
// logits is what forward() returns: {seq_len, vocab_size}, one row of scores per token.
// sample_greedy returns the position of the biggest score in the LAST row.

#include "sampler.hpp"
#include "test_utils.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

using engine::Tensor;

TEST(SampleGreedy, PicksBiggestInOneRow) {
    EXPECT_EQ(engine::sample_greedy(Tensor({1, 4}, {0.5f, 2.0f, 9.0f, 1.0f})), 2u);
}

TEST(SampleGreedy, UsesOnlyTheLastRow) {
    // The biggest number overall (99) is in row 0, which must be ignored.
    EXPECT_EQ(engine::sample_greedy(Tensor({2, 3}, {99.0f, 0.0f, 0.0f,
                                                    1.0f, 5.0f, 2.0f})), 1u);
}

TEST(SampleGreedy, FindsFirstAndLastPosition) {
    EXPECT_EQ(engine::sample_greedy(Tensor({1, 3}, {7.0f, 1.0f, 2.0f})), 0u);
    EXPECT_EQ(engine::sample_greedy(Tensor({1, 3}, {1.0f, 2.0f, 7.0f})), 2u);
}

TEST(SampleGreedy, WorksWhenEveryScoreIsNegative) {
    EXPECT_EQ(engine::sample_greedy(Tensor({1, 3}, {-5.0f, -1.0f, -3.0f})), 1u);
}

TEST(SampleGreedy, TieGoesToTheFirst) {
    EXPECT_EQ(engine::sample_greedy(Tensor({1, 4}, {1.0f, 3.0f, 3.0f, 0.0f})), 1u);
}

TEST(SampleGreedy, BadShapeThrows) {
    EXPECT_THROW(engine::sample_greedy(Tensor({3}, {1.0f, 2.0f, 3.0f})), std::invalid_argument);
}

TEST(SampleGreedy, MatchesPyTorchOnRealLogits) {
    // After "Once upon a time", PyTorch's top token is 29892, which is ",".
    EXPECT_EQ(engine::sample_greedy(load_reference("stories15M_logits")), 29892u);
}

// ---- Temperature and top-p ----
// Softmax undoes log, so these scores give probabilities of exactly 0.2, 0.5 and 0.3.

static Tensor known_probs() {
    return Tensor({1, 3}, {std::log(0.2f), std::log(0.5f), std::log(0.3f)});
}

// Samples many times and returns how often each token came up, from 0 to 1.
static std::vector<double> frequencies(const Tensor& logits, float temperature, float top_p) {
    const int n = 20000;
    std::mt19937 rng(42);
    std::vector<double> freq(logits.shape()[1], 0.0);
    for (int i = 0; i < n; ++i) freq[engine::sample_top_p(logits, temperature, top_p, rng)] += 1.0 / n;
    return freq;
}

TEST(SampleTemperature, ZeroIsGreedy) {
    std::mt19937 rng(1);
    for (int i = 0; i < 100; ++i) EXPECT_EQ(engine::sample_temperature(known_probs(), 0.0f, rng), 1u);
}

TEST(SampleTemperature, OneMatchesTheProbabilities) {
    std::mt19937 rng(42);
    std::vector<double> freq(3, 0.0);
    for (int i = 0; i < 20000; ++i) freq[engine::sample_temperature(known_probs(), 1.0f, rng)] += 1.0 / 20000;
    EXPECT_NEAR(freq[0], 0.2, 0.02);
    EXPECT_NEAR(freq[1], 0.5, 0.02);
    EXPECT_NEAR(freq[2], 0.3, 0.02);
}

TEST(SampleTemperature, LowSharpensAndHighFlattens) {
    // Temperature 0.5 squares each probability: 0.04, 0.25, 0.09, then divide by 0.38.
    std::vector<double> low = frequencies(known_probs(), 0.5f, 1.0f);
    EXPECT_NEAR(low[0], 0.04 / 0.38, 0.02);
    EXPECT_NEAR(low[1], 0.25 / 0.38, 0.02);
    EXPECT_NEAR(low[2], 0.09 / 0.38, 0.02);
    for (double f : frequencies(known_probs(), 1000.0f, 1.0f)) EXPECT_NEAR(f, 1.0 / 3, 0.02);
}

TEST(SampleTemperature, TinyTemperatureDoesNotOverflow) {
    std::mt19937 rng(1);
    Tensor logits({1, 3}, {10.0f, 30.0f, 20.0f});
    for (int i = 0; i < 100; ++i) EXPECT_EQ(engine::sample_temperature(logits, 1e-38f, rng), 1u);
}

TEST(SampleTemperature, UsesOnlyTheLastRow) {
    std::mt19937 rng(1);
    Tensor logits({2, 3}, {99.0f, 0.0f, 0.0f, 0.0f, 0.0f, 99.0f});
    for (int i = 0; i < 100; ++i) EXPECT_EQ(engine::sample_temperature(logits, 1.0f, rng), 2u);
}

TEST(SampleTopP, DropsUnlikelyTokensAndRescales) {
    // 0.5 + 0.3 reaches 0.7, so token 0 is dropped. The rest become 0.5/0.8 and 0.3/0.8.
    std::vector<double> freq = frequencies(known_probs(), 1.0f, 0.7f);
    EXPECT_EQ(freq[0], 0.0);
    EXPECT_NEAR(freq[1], 0.625, 0.02);
    EXPECT_NEAR(freq[2], 0.375, 0.02);
}

TEST(SampleTopP, TinyTopPKeepsOnlyTheBest) {
    std::mt19937 rng(1);
    for (int i = 0; i < 100; ++i) EXPECT_EQ(engine::sample_top_p(known_probs(), 1.0f, 0.01f, rng), 1u);
}

TEST(SampleTopP, SameSeedGivesTheSameTokens) {
    std::mt19937 a(7), b(7);
    Tensor logits = load_reference("stories15M_logits");
    for (int i = 0; i < 20; ++i) {
        EXPECT_EQ(engine::sample_top_p(logits, 1.0f, 0.9f, a), engine::sample_top_p(logits, 1.0f, 0.9f, b));
    }
}

TEST(SampleTopP, BadInputThrows) {
    std::mt19937 rng(1);
    float nan = std::numeric_limits<float>::quiet_NaN();
    for (float t : {-1.0f, nan}) {
        EXPECT_THROW(engine::sample_top_p(known_probs(), t, 0.9f, rng), std::invalid_argument);
    }
    for (float p : {0.0f, -0.5f, 1.5f, nan}) {
        EXPECT_THROW(engine::sample_top_p(known_probs(), 1.0f, p, rng), std::invalid_argument);
    }
    EXPECT_THROW(engine::sample_top_p(Tensor({3}, {1.0f, 2.0f, 3.0f}), 1.0f, 0.9f, rng), std::invalid_argument);
}
