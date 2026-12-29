// Acceptance tests for picking the next token.
// Your job: declare sample_greedy in src/sampler.hpp and write it in src/sampler.cpp.
//
// logits is what forward() returns: {seq_len, vocab_size}, one row of scores per token.
// sample_greedy returns the position of the biggest score in the LAST row.

#include "sampler.hpp"
#include "test_utils.hpp"

#include <gtest/gtest.h>

#include <stdexcept>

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
