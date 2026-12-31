// Acceptance tests for the tokenizer: text -> token IDs (encode) and back (decode).
// Your job: declare this class in src/tokenizer.hpp and write it in src/tokenizer.cpp.
//
//   class Tokenizer {
//   public:
//       Tokenizer(std::istream& in, size_t vocab_size);
//       std::vector<size_t> encode(const std::string& text) const;
//       std::string decode(size_t previous, size_t token) const;
//   };
//
// File format (tokenizer.bin):
//   int32 longest piece length, then for each of the vocab_size pieces:
//   float32 score, int32 length, then `length` bytes of text (no '\0' at the end).
//
// Fixed token IDs: 0 = <unk>, 1 = <s> (start), 2 = </s> (end), 3..258 = raw bytes 0x00..0xFF.

#include "tokenizer.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <cstdio>
#include <fstream>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using Tokens = std::vector<size_t>;
using Pieces = std::vector<std::pair<std::string, float>>;  // text, score

static void put_piece(std::string& file, const std::string& text, float score) {
    auto length = static_cast<std::int32_t>(text.size());
    file.append(reinterpret_cast<const char*>(&score), sizeof(score));
    file.append(reinterpret_cast<const char*>(&length), sizeof(length));
    file += text;
}

// A tiny vocabulary: the 259 fixed tokens, then `extra` starting at ID 259.
static std::string tiny_file(const Pieces& extra) {
    std::string file(4, '\0');  // longest piece length, not needed by the tests
    for (const char* special : {"<unk>", "<s>", "</s>"}) put_piece(file, special, 0.0f);
    for (int b = 0; b < 256; ++b) {
        char name[8];
        std::snprintf(name, sizeof(name), "<0x%02X>", static_cast<unsigned>(b));
        put_piece(file, name, 0.0f);
    }
    for (const auto& [text, score] : extra) put_piece(file, text, score);
    return file;
}

static engine::Tokenizer tiny(const Pieces& extra) {
    std::istringstream in(tiny_file(extra));
    return engine::Tokenizer(in, 259 + extra.size());
}

// ---- Step 1: loading and decode ----

TEST(TokenizerLoad, ShortFileThrows) {
    std::string file = tiny_file({{"hello", 0.0f}});
    file.pop_back();  // the last piece is now missing a byte
    std::istringstream in(file);
    EXPECT_THROW(engine::Tokenizer(in, 260), std::runtime_error);
}

TEST(TokenizerLoad, NegativeLengthThrows) {
    std::string file(4, '\0');
    float score = 0.0f;
    std::int32_t length = -1;
    file.append(reinterpret_cast<const char*>(&score), sizeof(score));
    file.append(reinterpret_cast<const char*>(&length), sizeof(length));
    std::istringstream in(file);
    EXPECT_THROW(engine::Tokenizer(in, 1), std::runtime_error);
}

TEST(TokenizerDecode, ReturnsThePiece) {
    EXPECT_EQ(tiny({{" cat", 0.0f}, {"s", 0.0f}}).decode(259, 260), "s");
}

TEST(TokenizerDecode, DropsLeadingSpaceOnlyRightAfterStart) {
    engine::Tokenizer t = tiny({{" cat", 0.0f}});
    EXPECT_EQ(t.decode(1, 259), "cat");
    EXPECT_EQ(t.decode(259, 259), " cat");
}

TEST(TokenizerDecode, ByteTokensBecomeOneRawByte) {
    engine::Tokenizer t = tiny({});
    EXPECT_EQ(t.decode(5, 0x0A + 3), "\n");
    EXPECT_EQ(t.decode(5, 0xF0 + 3), "\xF0");
    EXPECT_EQ(t.decode(5, 0x00 + 3), std::string(1, '\0'));  // one zero byte, not an empty string
}

TEST(TokenizerDecode, SpecialTokensPrintNothing) {
    engine::Tokenizer t = tiny({});
    for (size_t special : {0u, 1u, 2u}) EXPECT_EQ(t.decode(5, special), "");
}

TEST(TokenizerDecode, UnknownIdThrows) {
    EXPECT_THROW(tiny({}).decode(5, 259), std::out_of_range);
}

// ---- Step 2: encode ----

TEST(TokenizerEncode, EmptyTextIsJustStart) {
    EXPECT_EQ(tiny({{" ", 0.0f}}).encode(""), (Tokens{1}));
}

TEST(TokenizerEncode, AddsStartAndLeadingSpace) {
    EXPECT_EQ(tiny({{" ", 0.0f}, {"a", 0.0f}}).encode("a"), (Tokens{1, 259, 260}));
}

TEST(TokenizerEncode, BestScoreMergesFirst) {
    // "ab" comes first in the text, but "bc" has the better score.
    engine::Tokenizer t = tiny({{" ", -9.0f}, {"a", -9.0f}, {"b", -9.0f}, {"c", -9.0f},
                                {"ab", -2.0f}, {"bc", -1.0f}});
    EXPECT_EQ(t.encode("abc"), (Tokens{1, 259, 260, 264}));
}

TEST(TokenizerEncode, TieGoesToTheLeft) {
    engine::Tokenizer t = tiny({{" ", 0.0f}, {"a", 0.0f}, {"aa", -1.0f}});
    EXPECT_EQ(t.encode("aaa"), (Tokens{1, 259, 261, 260}));
}

TEST(TokenizerEncode, MergedPiecesCanMergeAgain) {
    engine::Tokenizer t = tiny({{" ", 0.0f}, {"a", 0.0f}, {"b", 0.0f}, {"c", 0.0f},
                                {"ab", -1.0f}, {"abc", -2.0f}, {" abc", -3.0f}});
    EXPECT_EQ(t.encode("abc"), (Tokens{1, 265}));
}

TEST(TokenizerEncode, UnknownCharacterFallsBackToBytes) {
    // é is two bytes in UTF-8, C3 A9. It isn't in this vocabulary, so it becomes two byte tokens.
    EXPECT_EQ(tiny({{" ", 0.0f}}).encode("\xC3\xA9"), (Tokens{1, 259, 0xC3 + 3, 0xA9 + 3}));
}

TEST(TokenizerEncode, KnownMultiByteCharacterIsOneToken) {
    EXPECT_EQ(tiny({{" ", 0.0f}, {"\xC3\xA9", 0.0f}}).encode("\xC3\xA9"), (Tokens{1, 259, 260}));
}

TEST(TokenizerEncode, CutOffCharacterStaysInBounds) {
    // F0 promises 4 bytes but only 2 are there. Run this one under ASan.
    EXPECT_EQ(tiny({{" ", 0.0f}}).encode("\xF0\x9F"), (Tokens{1, 259, 0xF0 + 3, 0x9F + 3}));
}

// ---- Step 3: the real Llama 2 vocabulary ----

class RealTokenizer : public ::testing::Test {
protected:
    void SetUp() override {
        std::ifstream file(std::string(MODELS_DIR) + "/tokenizer.bin", std::ios::binary);
        if (!file) GTEST_SKIP() << "models/tokenizer.bin is not downloaded";
        tokenizer.emplace(file, 32000);
    }
    std::optional<engine::Tokenizer> tokenizer;
};

TEST_F(RealTokenizer, EncodesTheStoryPrompt) {
    EXPECT_EQ(tokenizer->encode("Once upon a time"), (Tokens{1, 9038, 2501, 263, 931}));
}

// Expected IDs come from Meta's Llama 2 tokenizer, as published in llama2.c's test.c.
TEST_F(RealTokenizer, MatchesMetasTokenizer) {
    EXPECT_EQ(tokenizer->encode("I believe the meaning of life is"),
              (Tokens{1, 306, 4658, 278, 6593, 310, 2834, 338}));
    EXPECT_EQ(tokenizer->encode("Simply put, the theory of relativity states that "),
              (Tokens{1, 3439, 17632, 1925, 29892, 278, 6368, 310, 14215, 537, 5922, 393, 29871}));
    EXPECT_EQ(tokenizer->encode("A brief message congratulating the team on the launch:\n\n"
                                "        Hi everyone,\n\n        I just "),
              (Tokens{1, 319, 11473, 2643, 378, 629, 271, 18099, 278, 3815, 373, 278, 6826, 29901,
                      13, 13, 4706, 6324, 14332, 29892, 13, 13, 4706, 306, 925, 29871}));
}

TEST_F(RealTokenizer, DecodeUndoesEncode) {
    for (std::string text : {"Once upon a time", "Hi!\n\n  Two spaces", "caf\xC3\xA9 \xF0\x9F\x98\x80"}) {
        Tokens tokens = tokenizer->encode(text);
        std::string out;
        for (size_t i = 1; i < tokens.size(); ++i) out += tokenizer->decode(tokens[i - 1], tokens[i]);
        EXPECT_EQ(out, text);
    }
}
