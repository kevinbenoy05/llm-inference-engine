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
