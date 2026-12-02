#include "tokenizer.h"

#include <algorithm>
#include <climits>
#include <fstream>
#include <sstream>
#include <stdexcept>

#include "unicode_tables.h"

// ---- Unicode helpers ---------------------------------------------------------

namespace {

template <size_t N>
bool in_table(const unicode::CodeRange (&table)[N], uint32_t cp) {
    // First range whose hi >= cp, then check lo.
    const unicode::CodeRange* it = std::lower_bound(
        table, table + N, cp, [](const unicode::CodeRange& r, uint32_t c) { return r.hi < c; });
    return it != table + N && it->lo <= cp;
}

bool is_letter(uint32_t cp) { return in_table(unicode::kLetter, cp); }
bool is_number(uint32_t cp) { return in_table(unicode::kNumber, cp); }
bool is_space(uint32_t cp) { return in_table(unicode::kWhiteSpace, cp); }
bool is_other(uint32_t cp) { return !is_space(cp) && !is_letter(cp) && !is_number(cp); }

constexpr uint32_t kInvalid = 0xFFFFFFFFu;  // an undecodable byte; classified as "other"

// Decode UTF-8 into code points, recording the byte offset where each one starts.
// offsets has one extra entry at the end (= text.size()).
void decode_utf8(const std::string& s, std::vector<uint32_t>& cps, std::vector<size_t>& offsets) {
    cps.clear();
    offsets.clear();
    const auto* p = reinterpret_cast<const unsigned char*>(s.data());
    const size_t n = s.size();
    size_t i = 0;
    while (i < n) {
        offsets.push_back(i);
        unsigned char c = p[i];
        int len = c < 0x80 ? 1 : (c >> 5) == 0x6 ? 2 : (c >> 4) == 0xE ? 3 : (c >> 3) == 0x1E ? 4 : 0;
        bool ok = len > 0 && i + len <= n;
        uint32_t cp = len == 1 ? c : len == 2 ? (c & 0x1F) : len == 3 ? (c & 0x0F) : (c & 0x07);
        for (int k = 1; ok && k < len; ++k) {
            if ((p[i + k] & 0xC0) != 0x80) ok = false;
            else cp = (cp << 6) | (p[i + k] & 0x3F);
        }
        if (ok) {
            cps.push_back(cp);
            i += len;
        } else {
            cps.push_back(kInvalid);  // keep the byte, tokenized like punctuation
            i += 1;
        }
    }
    offsets.push_back(n);
}

std::vector<uint8_t> from_hex(const std::string& h) {
    if (h.size() % 2) throw std::runtime_error("tokenizer: odd-length hex string");
    std::vector<uint8_t> out(h.size() / 2);
    for (size_t i = 0; i < out.size(); ++i) out[i] = uint8_t(std::stoi(h.substr(2 * i, 2), nullptr, 16));
    return out;
}

}  // namespace

// ---- loading -------------------------------------------------------------------

void Tokenizer::load(const std::string& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("cannot open tokenizer file " + path);

    auto expect_header = [&](const std::string& word) -> size_t {
        std::string w;
        size_t n = 0;
        if (!(f >> w >> n) || w != word)
            throw std::runtime_error("tokenizer file: expected '" + word + "' section");
        return n;
    };

    std::string magic;
    int version = 0;
    if (!(f >> magic >> version) || magic != "gpt2-bpe" || version != 1)
        throw std::runtime_error("tokenizer file: bad header (want 'gpt2-bpe 1')");

    const size_t n_vocab = expect_header("vocab");
    vocab_.assign(n_vocab, "");
    std::fill(std::begin(byte_to_id_), std::end(byte_to_id_), -1);
    for (size_t i = 0; i < n_vocab; ++i) {
        size_t id;
        std::string hex;
        if (!(f >> id >> hex) || id != i) throw std::runtime_error("tokenizer file: bad vocab line");
        auto bytes = from_hex(hex);
        vocab_[i].assign(bytes.begin(), bytes.end());
        if (bytes.size() == 1) byte_to_id_[bytes[0]] = int(i);
    }
    for (int b = 0; b < 256; ++b) {
        if (byte_to_id_[b] < 0) throw std::runtime_error("tokenizer file: missing single-byte token");
    }

    const size_t n_merges = expect_header("merges");
    merges_.clear();
    merges_.reserve(n_merges * 2);
    for (size_t r = 0; r < n_merges; ++r) {
        long long a, b, m;
        if (!(f >> a >> b >> m)) throw std::runtime_error("tokenizer file: bad merge line");
        if (a < 0 || b < 0 || m < 0 || a >= (long long)n_vocab || b >= (long long)n_vocab || m >= (long long)n_vocab)
            throw std::runtime_error("tokenizer file: merge id out of range");
        merges_.emplace((uint64_t(a) << 32) | uint64_t(b), std::make_pair(int(r), int(m)));
    }

    const size_t n_special = expect_header("special");
    specials_.clear();
    eot_id_ = -1;
    for (size_t s = 0; s < n_special; ++s) {
        int id;
        std::string hex;
        if (!(f >> id >> hex)) throw std::runtime_error("tokenizer file: bad special line");
        auto bytes = from_hex(hex);
        specials_.emplace_back(std::string(bytes.begin(), bytes.end()), id);
        if (specials_.back().first == "<|endoftext|>") eot_id_ = id;
    }
}

// ---- pre-tokenizer ------------------------------------------------------------
//
// Hand-written equivalent of GPT-2's regex. At each position the alternatives are
// tried in order and the first that matches wins (leftmost-first, like a regex engine):
//   1. 's 't 're 've 'm 'll 'd        (ASCII apostrophe, lowercase only)
//   2. optional ' ' + letters
//   3. optional ' ' + digits/numbers
//   4. optional ' ' + "other" (not space, letter or number)
//   5. \s+(?!\S): a whitespace run; if non-space follows, leave the run's last
//      char so it can prefix the next word (" word")
//   6. \s+: a single whitespace char followed by non-space (5 failed)

std::vector<std::string> Tokenizer::pretokenize(const std::string& text) const {
    std::vector<uint32_t> cps;
    std::vector<size_t> off;
    decode_utf8(text, cps, off);
    const size_t n = cps.size();
    std::vector<std::string> pieces;

    auto run = [&](size_t start, bool (*cls)(uint32_t)) {
        size_t j = start;
        while (j < n && cls(cps[j])) ++j;
        return j;
    };
    auto other = [](uint32_t cp) { return cp == kInvalid || is_other(cp); };
    auto letter = [](uint32_t cp) { return cp != kInvalid && is_letter(cp); };
    auto number = [](uint32_t cp) { return cp != kInvalid && is_number(cp); };
    auto space = [](uint32_t cp) { return cp != kInvalid && is_space(cp); };

    size_t i = 0;
    while (i < n) {
        size_t end = 0;
        const uint32_t c = cps[i];

        // 1. contractions
        if (c == '\'' && i + 1 < n) {
            const uint32_t c1 = cps[i + 1];
            const uint32_t c2 = i + 2 < n ? cps[i + 2] : 0;
            if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') end = i + 2;
            else if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) end = i + 3;
        }
        // 2-4. optional space + run of one class
        if (!end) {
            bool (*classes[3])(uint32_t) = {letter, number, other};
            const size_t s = (c == ' ' && i + 1 < n) ? i + 1 : i;
            for (auto cls : classes) {
                if (cls(cps[s])) {
                    end = run(s, cls);
                    break;
                }
            }
        }
        // 5-6. whitespace
        if (!end) {
            const size_t e = run(i, space);  // c is whitespace here, so e > i
            if (e == n || e - i == 1) end = e;  // end of text, or alternative 6
            else end = e - 1;                   // leave one space for the next word
        }

        pieces.emplace_back(text, off[i], off[end] - off[i]);
        i = end;
    }
    return pieces;
}

// ---- BPE ------------------------------------------------------------------------

void Tokenizer::bpe(const std::string& piece, std::vector<int>& out) const {
    std::vector<int> syms;
    syms.reserve(piece.size());
    for (unsigned char b : piece) syms.push_back(byte_to_id_[b]);

    std::vector<int> next;
    while (syms.size() > 1) {
        // Find the adjacent pair with the lowest merge rank.
        int best_rank = INT_MAX, best_left = -1, best_right = -1, best_merged = -1;
        for (size_t k = 0; k + 1 < syms.size(); ++k) {
            auto it = merges_.find((uint64_t(syms[k]) << 32) | uint64_t(syms[k + 1]));
            if (it != merges_.end() && it->second.first < best_rank) {
                best_rank = it->second.first;
                best_left = syms[k];
                best_right = syms[k + 1];
                best_merged = it->second.second;
            }
        }
        if (best_rank == INT_MAX) break;

        // Merge every non-overlapping occurrence of that pair, left to right.
        next.clear();
        for (size_t k = 0; k < syms.size();) {
            if (k + 1 < syms.size() && syms[k] == best_left && syms[k + 1] == best_right) {
                next.push_back(best_merged);
                k += 2;
            } else {
                next.push_back(syms[k]);
                k += 1;
            }
        }
        syms.swap(next);
    }
    out.insert(out.end(), syms.begin(), syms.end());
}

void Tokenizer::encode_ordinary(const std::string& text, std::vector<int>& out) const {
    for (const std::string& piece : pretokenize(text)) bpe(piece, out);
}

std::vector<int> Tokenizer::encode(const std::string& text) const {
    std::vector<int> out;
    size_t pos = 0;
    while (pos < text.size()) {
        // Earliest special token at or after pos.
        size_t best = std::string::npos;
        const std::pair<std::string, int>* which = nullptr;
        for (const auto& sp : specials_) {
            size_t f = text.find(sp.first, pos);
            if (f < best) {
                best = f;
                which = &sp;
            }
        }
        if (!which) {
            encode_ordinary(text.substr(pos), out);
            break;
        }
        if (best > pos) encode_ordinary(text.substr(pos, best - pos), out);
        out.push_back(which->second);
        pos = best + which->first.size();
    }
    return out;
}

// ---- decode ---------------------------------------------------------------------

const std::string& Tokenizer::token_bytes(int id) const {
    if (id < 0 || id >= int(vocab_.size())) throw std::runtime_error("token id out of range: " + std::to_string(id));
    return vocab_[id];
}

std::string Tokenizer::decode(const std::vector<int>& ids) const {
    std::string s;
    for (int id : ids) s += token_bytes(id);
    return s;
}
