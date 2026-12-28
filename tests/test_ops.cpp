// Acceptance tests for the math ops. Each op is compared with PyTorch's answer.
// Your job: declare the ops in src/ops.hpp and write them in src/ops.cpp.

#include "ops.hpp"
#include "test_utils.hpp"

#include <gtest/gtest.h>

#include <stdexcept>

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

// ---------- RMSNorm (over the last dimension) ----------

TEST(RMSNorm, MatchesPyTorch) {
    Tensor out = engine::rms_norm(load_reference("x"), load_reference("rmsnorm_weight"));
    EXPECT_TRUE(allclose(out, load_reference("rmsnorm_out")));
}

TEST(RMSNorm, EachRowIsSeparate) {
    // Row 1 is row 0 times 100. After normalizing, both rows should match.
    Tensor out = engine::rms_norm(Tensor({2, 2}, {3, -4, 300, -400}), Tensor({2}, {1, 1}));
    EXPECT_TRUE(allclose(out, Tensor({2, 2}, {0.848528f, -1.131371f, 0.848528f, -1.131371f})));
}

TEST(RMSNorm, ZeroRowIsNotNan) {
    Tensor out = engine::rms_norm(Tensor({1, 3}), Tensor({3}, {1, 2, 3}));
    EXPECT_TRUE(allclose(out, Tensor({1, 3})));
}

TEST(RMSNorm, WrongWeightSizeThrows) {
    Tensor x({2, 4});
    EXPECT_THROW(engine::rms_norm(x, Tensor({3})), std::invalid_argument);
    EXPECT_THROW(engine::rms_norm(x, Tensor({5})), std::invalid_argument);
}

// ---------- matmul ----------

TEST(MatMul, SmallExampleByHand) {
    Tensor out = engine::matmul(Tensor({2, 2}, {1, 2, 3, 4}), Tensor({2, 2}, {5, 6, 7, 8}));
    EXPECT_TRUE(allclose(out, Tensor({2, 2}, {19, 22, 43, 50})));
}

TEST(MatMul, MatchesPyTorch) {
    // {3, 4} times {4, 5}. All sizes differ, so mixing up m, k and n shows up here.
    Tensor out = engine::matmul(load_reference("matmul_a"), load_reference("matmul_b"));
    EXPECT_TRUE(allclose(out, load_reference("matmul_out")));
}

TEST(MatMul, RowTimesColumnAndColumnTimesRow) {
    Tensor row({1, 3}, {1, 2, 3});
    Tensor col({3, 1}, {4, 5, 6});
    EXPECT_TRUE(allclose(engine::matmul(row, col), Tensor({1, 1}, {32})));
    EXPECT_TRUE(allclose(engine::matmul(col, row),
                         Tensor({3, 3}, {4, 8, 12, 5, 10, 15, 6, 12, 18})));
}

TEST(MatMul, BadShapesThrow) {
    EXPECT_THROW(engine::matmul(Tensor({2, 3}), Tensor({2, 3})), std::invalid_argument);
    EXPECT_THROW(engine::matmul(Tensor({3}), Tensor({3, 2})), std::invalid_argument);
    EXPECT_THROW(engine::matmul(Tensor({2, 3}), Tensor({3})), std::invalid_argument);
    EXPECT_THROW(engine::matmul(Tensor({2, 3}), Tensor({1, 3, 2})), std::invalid_argument);
}

// ---------- linear (weights stored as {output size, input size}) ----------

TEST(Linear, SmallExampleByHand) {
    Tensor x({1, 2}, {1, 2});
    Tensor w({3, 2}, {1, 0, 0, 1, 3, 4});  // 2 numbers in, 3 numbers out
    EXPECT_TRUE(allclose(engine::linear(x, w), Tensor({1, 3}, {1, 2, 11})));
}

TEST(Linear, MatchesPyTorch) {
    Tensor out = engine::linear(load_reference("x"), load_reference("ffn_w1"));
    EXPECT_TRUE(allclose(out, load_reference("linear_out")));
}

TEST(Linear, BadShapesThrow) {
    EXPECT_THROW(engine::linear(Tensor({2, 3}), Tensor({3, 2})), std::invalid_argument);
    EXPECT_THROW(engine::linear(Tensor({3}), Tensor({2, 3})), std::invalid_argument);
}

// ---------- feed-forward layer ----------

TEST(FeedForward, MatchesPyTorch) {
    Tensor out = engine::feed_forward(load_reference("x"), load_reference("ffn_w1"),
                                      load_reference("ffn_w2"), load_reference("ffn_w3"));
    EXPECT_TRUE(allclose(out, load_reference("ffn_out")));
}

// ---------- RoPE ----------

TEST(RoPE, MatchesPyTorch) {
    EXPECT_TRUE(allclose(engine::rope(load_reference("x")), load_reference("rope_out")));
}

TEST(RoPE, SmallExampleByHand) {
    // Position 0 does not rotate. Position 1 rotates by 1 radian, then by 0.01.
    Tensor x({2, 4}, {1, 2, 3, 4, 1, 0, 1, 0});
    Tensor expected({2, 4}, {1, 2, 3, 4, 0.540302f, 0.841471f, 0.99995f, 0.00999983f});
    EXPECT_TRUE(allclose(engine::rope(x), expected));
}

TEST(RoPE, BadShapesThrow) {
    EXPECT_THROW(engine::rope(Tensor({4})), std::invalid_argument);
    EXPECT_THROW(engine::rope(Tensor({2, 3})), std::invalid_argument);  // odd row length
}

// ---------- attention ----------

TEST(Attention, MatchesPyTorch) {
    Tensor out = engine::attention(load_reference("x"), load_reference("attn_wq"),
                                   load_reference("attn_wk"), load_reference("attn_wv"),
                                   load_reference("attn_wo"), 2, 2);
    EXPECT_TRUE(allclose(out, load_reference("attn_out"), 1e-4f, 1e-5f));
}

TEST(Attention, SharedKeysAndValuesMatchPyTorch) {
    // 4 heads, but only 2 sets of keys and values: heads 0-1 share one, heads 2-3 the other.
    Tensor out = engine::attention(load_reference("x"), load_reference("attn_wq"),
                                   load_reference("attn_shared_wk"), load_reference("attn_shared_wv"),
                                   load_reference("attn_wo"), 4, 2);
    EXPECT_TRUE(allclose(out, load_reference("attn_shared_out"), 1e-4f, 1e-5f));
}

TEST(Attention, TokensCannotSeeTheFuture) {
    // Changing the last token must not change the output for the tokens before it.
    Tensor x = load_reference("x");
    Tensor wq = load_reference("attn_wq"), wk = load_reference("attn_wk");
    Tensor wv = load_reference("attn_wv"), wo = load_reference("attn_wo");
    Tensor before = engine::attention(x, wq, wk, wv, wo, 2, 2);
    for (size_t col = 0; col < 8; ++col) x.at({2, col}) += 5.0f;
    Tensor after = engine::attention(x, wq, wk, wv, wo, 2, 2);
    for (size_t col = 0; col < 8; ++col) {
        EXPECT_EQ(before.at({0, col}), after.at({0, col}));
        EXPECT_EQ(before.at({1, col}), after.at({1, col}));
        EXPECT_NE(before.at({2, col}), after.at({2, col}));
    }
}
