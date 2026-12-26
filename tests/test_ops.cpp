// Acceptance tests for the math ops. Each op is compared with PyTorch's answer.
// Your job: declare the ops in src/ops.hpp and write them in src/ops.cpp.

#include "ops.hpp"
#include "test_utils.hpp"

#include <gtest/gtest.h>

using engine::Tensor;

// ---------- SiLU ----------

TEST(SiLU, MatchesPyTorch) {
    Tensor out = engine::silu(load_reference("x"));
    EXPECT_TRUE(allclose(out, load_reference("silu_out")));
}

TEST(SiLU, DoesNotChangeItsInput) {
    Tensor x({2}, {1.0f, -1.0f});
    Tensor out = engine::silu(x);
    EXPECT_EQ(x.at({0}), 1.0f);
    EXPECT_EQ(x.at({1}), -1.0f);
}

TEST(SiLU, HugeInputsAreNotNan) {
    // e^100 is too big for a float, so a careless formula gives NaN here.
    Tensor out = engine::silu(Tensor({3}, {-100.0f, 0.0f, 100.0f}));
    EXPECT_TRUE(allclose(out, Tensor({3}, {0.0f, 0.0f, 100.0f})));
}

// ---------- softmax (over the last dimension) ----------

TEST(Softmax, MatchesPyTorch) {
    Tensor out = engine::softmax(load_reference("x"));  // shape {3, 8}: 3 separate rows
    EXPECT_TRUE(allclose(out, load_reference("softmax_out")));
}

TEST(Softmax, EachRowIsSeparate) {
    // Row 1 has much bigger scores. That must not affect row 0.
    Tensor out = engine::softmax(Tensor({2, 2}, {0, 0, 50, 50}));
    EXPECT_TRUE(allclose(out, Tensor({2, 2}, {0.5f, 0.5f, 0.5f, 0.5f})));
}

TEST(Softmax, HugeScoresAreNotNan) {
    Tensor out = engine::softmax(Tensor({2, 2}, {1000, 1000, -1000, -1000}));
    EXPECT_TRUE(allclose(out, Tensor({2, 2}, {0.5f, 0.5f, 0.5f, 0.5f})));
}

TEST(Softmax, WorksOnOneAndThreeDimensions) {
    EXPECT_TRUE(allclose(engine::softmax(Tensor({4})),
                         Tensor({4}, {0.25f, 0.25f, 0.25f, 0.25f})));
    EXPECT_TRUE(allclose(engine::softmax(Tensor({2, 1, 2})),
                         Tensor({2, 1, 2}, {0.5f, 0.5f, 0.5f, 0.5f})));
}
