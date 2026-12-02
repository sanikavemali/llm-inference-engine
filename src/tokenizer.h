#pragma once

// GPT-2 byte-level BPE tokenizer.
//
// Loads weights/gpt2-tokenizer.txt (scripts/export_tokenizer.py), where every token
// is stored as the raw bytes it stands for.
//
// encode(text):
//   1. Split out special tokens (<|endoftext|>) verbatim.
//   2. Pre-tokenize the rest with GPT-2's regex (matched by hand, see tokenizer.cpp):
//        's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+
//   3. For each piece: start from one token per byte, then repeatedly merge the
//      adjacent pair with the best (lowest) merge rank until no pair is mergeable.
// decode(ids): concatenate each token's bytes.

#include <cstdint>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

class Tokenizer {
public:
    void load(const std::string& path);  // throws std::runtime_error

    std::vector<int> encode(const std::string& text) const;
    std::string decode(const std::vector<int>& ids) const;
    const std::string& token_bytes(int id) const;  // raw bytes of one token

    int vocab_size() const { return int(vocab_.size()); }
    int eot_id() const { return eot_id_; }  // <|endoftext|>

    // Exposed for testing: the pre-tokenizer's split of `text` (no special-token handling).
    std::vector<std::string> pretokenize(const std::string& text) const;

private:
    void encode_ordinary(const std::string& text, std::vector<int>& out) const;
    void bpe(const std::string& piece, std::vector<int>& out) const;

    std::vector<std::string> vocab_;  // id -> raw bytes
    int byte_to_id_[256] = {};
    // (left_id << 32 | right_id) -> (rank, merged_id)
    std::unordered_map<uint64_t, std::pair<int, int>> merges_;
    std::vector<std::pair<std::string, int>> specials_;  // (literal text, id)
    int eot_id_ = -1;
};
