// Acceptance tests for Task 2: allclose, plus a check that reference files load.
// Your job: write tests/allclose.cpp so every test passes in both builds.

#include "test_utils.hpp"

#include <gtest/gtest.h>

#include <limits>

using engine::Tensor;

TEST(AllClose, IdenticalPasses) {
    Tensor a({2, 2}, {1, 2, 3, 4});
    EXPECT_TRUE(allclose(a, a));
}

TEST(AllClose, DifferentShapesFail) {
    Tensor a({2, 3}, {1, 2, 3, 4, 5, 6});
    Tensor b({3, 2}, {1, 2, 3, 4, 5, 6});  // same floats, different shape
    Tensor c({2}, {1, 2});
    EXPECT_FALSE(allclose(a, b));
    EXPECT_FALSE(allclose(a, c));
}

TEST(AllClose, OneBadElementFails) {
    Tensor expected({4}, {1, 2, 3, 4});
    EXPECT_FALSE(allclose(Tensor({4}, {9, 2, 3, 4}), expected));  // first
    EXPECT_FALSE(allclose(Tensor({4}, {1, 2, 3, 9}), expected));  // last
}

TEST(AllClose, TooSmallAlsoFails) {
    EXPECT_FALSE(allclose(Tensor({1}, {1.0f}), Tensor({1}, {2.0f})));
    EXPECT_FALSE(allclose(Tensor({1}, {-1.0f}), Tensor({1}, {1.0f})));
}

TEST(AllClose, RtolScalesWithExpected) {
    Tensor big({1}, {1'000'000.0f});
    EXPECT_TRUE(allclose(Tensor({1}, {1'000'001.0f}), big));   // off by 1, allowed ~10
    EXPECT_FALSE(allclose(Tensor({1}, {1'000'100.0f}), big));  // off by 100
    Tensor negative({1}, {-1'000'000.0f});
    EXPECT_TRUE(allclose(Tensor({1}, {-1'000'001.0f}), negative));
}

TEST(AllClose, AtolHandlesZero) {
    Tensor zero({1}, {0.0f});
    EXPECT_TRUE(allclose(Tensor({1}, {1e-8f}), zero));
    EXPECT_FALSE(allclose(Tensor({1}, {1e-3f}), zero));
}

TEST(AllClose, NanFails) {
    Tensor nan({1}, {std::numeric_limits<float>::quiet_NaN()});
    Tensor one({1}, {1.0f});
    EXPECT_FALSE(allclose(nan, one));
    EXPECT_FALSE(allclose(one, nan));
}

TEST(Reference, FilesLoadCorrectly) {
    EXPECT_EQ(load_reference("matmul_a").shape(), (std::vector<size_t>{3, 4}));
    EXPECT_EQ(load_reference("matmul_b").shape(), (std::vector<size_t>{4, 5}));

    // Each softmax row must add up to 1, so this catches garbled data.
    Tensor s = load_reference("softmax_out");
    for (size_t row = 0; row < s.shape()[0]; ++row) {
        float sum = 0;
        for (size_t col = 0; col < s.shape()[1]; ++col) sum += s.at({row, col});
        EXPECT_NEAR(sum, 1.0f, 1e-5f);
    }
}
