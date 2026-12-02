// Tokenizer test: encode() must produce exactly HF's token IDs, and decode() must
// reproduce the original bytes, on curated tricky strings plus random ones
// (tests/data/tokenizer_ref.txt, from scripts/gen_tokenizer_refs.py).
//
//   test_tokenizer <gpt2-tokenizer.txt> <tokenizer_ref.txt>
//
// Exit codes: 0 pass, 1 fail, 77 tokenizer file missing (CTest: skipped).

#include <cstdio>
#include <exception>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "tokenizer.h"

static std::string from_hex(const std::string& h) {
    std::string s;
    for (size_t i = 0; i + 1 < h.size(); i += 2) s += char(std::stoi(h.substr(i, 2), nullptr, 16));
    return s;
}

// Printable form of a string for error messages: escapes control chars and non-ASCII.
static std::string show(const std::string& s) {
    std::string o = "\"";
    for (unsigned char c : s) {
        if (c == '\n') o += "\\n";
        else if (c == '\t') o += "\\t";
        else if (c == '"') o += "\\\"";
        else if (c >= 0x20 && c < 0x7F) o += char(c);
        else {
            char buf[8];
            std::snprintf(buf, sizeof buf, "\\x%02x", c);
            o += buf;
        }
    }
    return o + "\"";
}

static std::string ids_str(const std::vector<int>& v) {
    std::string s = "[";
    for (size_t i = 0; i < v.size(); ++i) s += (i ? " " : "") + std::to_string(v[i]);
    return s + "]";
}

int main(int argc, char** argv) {
    if (argc != 3) {
        std::fprintf(stderr, "usage: %s <gpt2-tokenizer.txt> <tokenizer_ref.txt>\n", argv[0]);
        return 1;
    }
    if (!std::ifstream(argv[1])) {
        std::fprintf(stderr, "SKIP: %s not found (run scripts/export_tokenizer.py)\n", argv[1]);
        return 77;
    }

    Tokenizer tok;
    try {
        tok.load(argv[1]);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: load: %s\n", e.what());
        return 1;
    }

    int failures = 0;
#define fail(...)                                         \
    do {                                                  \
        if (++failures <= 10) std::fprintf(stderr, __VA_ARGS__); \
    } while (0)

    // Basic facts about GPT-2's vocabulary.
    if (tok.vocab_size() != 50257) fail("FAIL vocab_size = %d\n", tok.vocab_size());
    if (tok.eot_id() != 50256) fail("FAIL eot_id = %d\n", tok.eot_id());
    if (tok.decode({15496, 995}) != "Hello world") fail("FAIL decode({15496, 995})\n");

    std::ifstream ref(argv[2]);
    if (!ref) {
        std::fprintf(stderr, "cannot open %s\n", argv[2]);
        return 1;
    }
    std::string line;
    int cases = 0;
    while (std::getline(ref, line)) {
        if (line.empty() || line[0] == '#') continue;
        const size_t bar = line.find('|');
        const std::string text = from_hex(line.substr(0, bar));
        std::vector<int> want;
        std::istringstream in(line.substr(bar + 1));
        for (int id; in >> id;) want.push_back(id);
        ++cases;

        std::vector<int> got = tok.encode(text);
        if (got != want) {
            std::string pieces;
            for (const auto& p : tok.pretokenize(text)) pieces += show(p) + " ";
            fail("FAIL encode(%s)\n  got  %s\n  want %s\n  pre-tokens: %s\n", show(text).c_str(),
                 ids_str(got).c_str(), ids_str(want).c_str(), pieces.c_str());
        }
        if (tok.decode(want) != text) fail("FAIL decode(HF ids of %s) != input\n", show(text).c_str());
        if (tok.decode(got) != text) fail("FAIL decode(encode(%s)) != input\n", show(text).c_str());
    }

    if (failures) {
        std::fprintf(stderr, "tokenizer test: FAIL (%d failures over %d cases)\n", failures, cases);
        return 1;
    }
    std::printf("tokenizer test: PASS (%d cases match HF; decode round-trips)\n", cases);
    return 0;
}
