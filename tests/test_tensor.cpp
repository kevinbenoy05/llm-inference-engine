// Acceptance tests for Task 1: the Tensor class.
// Your job: write src/tensor.hpp and src/tensor.cpp so every test passes,
// in both the normal build and the -DSANITIZE=ON build, with zero warnings.
// Don't edit these tests to make them pass. If you think a test is wrong, say so.

#include "tensor.hpp"

#include <gtest/gtest.h>

#include <stdexcept>
#include <utility>
#include <vector>

using engine::Tensor;

// ---------- construction ----------

TEST(Tensor, ShapeConstructorZeroFills) {
    Tensor t({2, 3});
    EXPECT_EQ(t.ndim(), 2u);
    EXPECT_EQ(t.numel(), 6u);
    EXPECT_EQ(t.shape(), (std::vector<size_t>{2, 3}));
    for (size_t i = 0; i < t.numel(); ++i) {
        EXPECT_EQ(t.data()[i], 0.0f);
    }
}

TEST(Tensor, ConstructFromData) {
    Tensor t({2, 2}, {1.0f, 2.0f, 3.0f, 4.0f});
    EXPECT_EQ(t.numel(), 4u);
    EXPECT_EQ(t.data()[3], 4.0f);
}

TEST(Tensor, DataSizeMismatchThrows) {
    EXPECT_THROW(Tensor({2, 2}, {1.0f, 2.0f, 3.0f}), std::invalid_argument);
}

TEST(Tensor, EmptyShapeOrZeroDimThrows) {
    EXPECT_THROW(Tensor(std::vector<size_t>{}), std::invalid_argument);
    EXPECT_THROW(Tensor({3, 0}), std::invalid_argument);
}

// ---------- strides and indexing (row-major) ----------

TEST(Tensor, RowMajorStrides) {
    Tensor t({2, 3, 4});
    EXPECT_EQ(t.strides(), (std::vector<size_t>{12, 4, 1}));

    Tensor v({7});
    EXPECT_EQ(v.strides(), (std::vector<size_t>{1}));
}

TEST(Tensor, AtUsesRowMajorLayout) {
    // 2x3 matrix:
    // [[0, 1, 2],
    //  [3, 4, 5]]
    Tensor t({2, 3}, {0, 1, 2, 3, 4, 5});
    EXPECT_EQ(t.at({0, 0}), 0.0f);
    EXPECT_EQ(t.at({0, 2}), 2.0f);
    EXPECT_EQ(t.at({1, 0}), 3.0f);
    EXPECT_EQ(t.at({1, 2}), 5.0f);
}

TEST(Tensor, AtIsWritable) {
    Tensor t({2, 3, 4});
    t.at({1, 2, 3}) = 42.0f;
    EXPECT_EQ(t.data()[1 * 12 + 2 * 4 + 3], 42.0f);
}

TEST(Tensor, AtOnConstTensor) {
    const Tensor t({2}, {5.0f, 6.0f});
    EXPECT_EQ(t.at({1}), 6.0f);
}

TEST(Tensor, AtBoundsChecks) {
    Tensor t({2, 3});
    EXPECT_THROW(t.at({2, 0}), std::out_of_range);     // row out of range
    EXPECT_THROW(t.at({0, 3}), std::out_of_range);     // col out of range
    EXPECT_THROW(t.at({0}), std::invalid_argument);    // wrong number of indices
    EXPECT_THROW(t.at({0, 0, 0}), std::invalid_argument);
}

// ---------- reshape ----------

TEST(Tensor, ReshapeKeepsDataChangesShape) {
    Tensor t({2, 3}, {0, 1, 2, 3, 4, 5});
    t.reshape({3, 2});
    EXPECT_EQ(t.shape(), (std::vector<size_t>{3, 2}));
    EXPECT_EQ(t.strides(), (std::vector<size_t>{2, 1}));
    EXPECT_EQ(t.at({2, 1}), 5.0f);
    EXPECT_EQ(t.at({1, 0}), 2.0f);
}

TEST(Tensor, ReshapeWrongSizeThrows) {
    Tensor t({2, 3});
    EXPECT_THROW(t.reshape({4, 2}), std::invalid_argument);
    EXPECT_EQ(t.shape(), (std::vector<size_t>{2, 3}));  // unchanged after a failed reshape
}

// ---------- copy and move (this is the C++ part) ----------

TEST(Tensor, CopyIsDeep) {
    Tensor a({2}, {1.0f, 2.0f});
    Tensor b = a;              // copy construct
    b.at({0}) = 99.0f;
    EXPECT_EQ(a.at({0}), 1.0f) << "copy shares memory with the original";
    EXPECT_NE(a.data(), b.data());

    Tensor c({1});
    c = a;                     // copy assign
    EXPECT_EQ(c.shape(), a.shape());
    EXPECT_EQ(c.at({1}), 2.0f);
}

TEST(Tensor, MoveStealsBufferWithoutCopying) {
    Tensor a({1000, 1000});
    const float* original = a.data();

    Tensor b = std::move(a);   // move construct
    EXPECT_EQ(b.data(), original) << "move copied the buffer instead of stealing it";
    EXPECT_EQ(b.numel(), 1'000'000u);

    Tensor c({1});
    c = std::move(b);          // move assign
    EXPECT_EQ(c.data(), original);
}
