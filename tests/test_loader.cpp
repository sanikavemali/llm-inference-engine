// Loader test: checks shapes and the first/last few floats of selected tensors
// against values taken directly from Hugging Face (tests/data/loader_ref.txt,
// produced by scripts/gen_test_refs.py).
//
//   test_loader <weights.bin> <loader_ref.txt>
//
// Exit codes: 0 = pass, 1 = fail, 77 = weights file missing (CTest: skipped).
//
// The export is bit-exact and %.9g round-trips float32, so floats are
// compared with ==, not a tolerance.

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "loader.h"

static int g_failures = 0;

#define CHECK(cond, ...)                                              \
    do {                                                              \
        if (!(cond)) {                                                \
            std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); \
            std::fprintf(stderr, __VA_ARGS__);                        \
            std::fprintf(stderr, "\n");                               \
            ++g_failures;                                             \
        }                                                             \
    } while (0)

struct Ref {
    std::string name;
    std::vector<uint32_t> shape;
    std::vector<float> head;  // first N floats
    std::vector<float> tail;  // last N floats
};

static std::vector<float> read_floats(std::istringstream& in) {
    size_t n = 0;
    in >> n;
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) {
        std::string tok;
        in >> tok;
        v[i] = std::strtof(tok.c_str(), nullptr);
    }
    return v;
}

static std::vector<Ref> read_refs(const std::string& path) {
    std::ifstream f(path);
    if (!f) {
        std::fprintf(stderr, "cannot open reference file %s\n", path.c_str());
        std::exit(1);
    }
    std::vector<Ref> refs;
    std::string line;
    while (std::getline(f, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream in(line);
        Ref r;
        size_t ndim = 0;
        in >> r.name >> ndim;
        r.shape.resize(ndim);
        for (auto& d : r.shape) in >> d;
        r.head = read_floats(in);
        r.tail = read_floats(in);
        if (!in) {
            std::fprintf(stderr, "malformed reference line: %s\n", line.c_str());
            std::exit(1);
        }
        refs.push_back(std::move(r));
    }
    return refs;
}

static void check_tensor(const Weights& w, const Ref& r) {
    const Tensor* t = nullptr;
    try {
        t = &w.get(r.name);
    } catch (const std::exception& e) {
        CHECK(false, "%s: get() threw: %s", r.name.c_str(), e.what());
        return;
    }

    CHECK(t->name == r.name, "get(\"%s\") returned tensor named \"%s\"", r.name.c_str(),
          t->name.c_str());
    CHECK(t->shape == r.shape, "%s: shape mismatch", r.name.c_str());
    if (t->shape != r.shape) return;  // indices below would be meaningless

    const size_t n = t->numel();
    for (size_t i = 0; i < r.head.size(); ++i) {
        CHECK(t->data[i] == r.head[i], "%s[%zu] = %.9g, expected %.9g", r.name.c_str(), i,
              t->data[i], r.head[i]);
    }
    for (size_t i = 0; i < r.tail.size(); ++i) {
        size_t idx = n - r.tail.size() + i;
        CHECK(t->data[idx] == r.tail[i], "%s[%zu] = %.9g, expected %.9g", r.name.c_str(), idx,
              t->data[idx], r.tail[i]);
    }
    std::printf("  %-26s shape ok, first %zu / last %zu floats checked\n", r.name.c_str(),
                r.head.size(), r.tail.size());
}

int main(int argc, char** argv) {
    if (argc != 3) {
        std::fprintf(stderr, "usage: %s <weights.bin> <loader_ref.txt>\n", argv[0]);
        return 1;
    }
    const std::string weights_path = argv[1];
    if (std::FILE* f = std::fopen(weights_path.c_str(), "rb")) {
        std::fclose(f);
    } else {
        std::fprintf(stderr, "SKIP: %s not found (run scripts/export_weights.py)\n",
                     weights_path.c_str());
        return 77;
    }

    Weights w;
    try {
        w.load(weights_path);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: load threw: %s\n", e.what());
        return 1;
    }

    // Config and table-level checks for GPT-2 small.
    CHECK(w.config.n_layer == 12, "n_layer = %u", w.config.n_layer);
    CHECK(w.config.n_head == 12, "n_head = %u", w.config.n_head);
    CHECK(w.config.n_embd == 768, "n_embd = %u", w.config.n_embd);
    CHECK(w.config.n_ctx == 1024, "n_ctx = %u", w.config.n_ctx);
    CHECK(w.config.vocab_size == 50257, "vocab_size = %u", w.config.vocab_size);
    CHECK(w.tensors.size() == 148, "tensor count = %zu", w.tensors.size());

    size_t total = 0;
    for (const Tensor& t : w.tensors) total += t.numel();
    CHECK(total == 124439808, "total params = %zu", total);

    // Every data pointer should be 64-byte aligned (file offsets are 64-aligned).
    for (const Tensor& t : w.tensors) {
        CHECK(reinterpret_cast<uintptr_t>(t.data) % 64 == 0, "%s: data not 64-byte aligned",
              t.name.c_str());
    }

    // Asking for a name that does not exist must throw.
    bool threw = false;
    try {
        w.get("no.such.tensor");
    } catch (const std::exception&) {
        threw = true;
    }
    CHECK(threw, "get(\"no.such.tensor\") did not throw");

    for (const Ref& r : read_refs(argv[2])) check_tensor(w, r);

    if (g_failures) {
        std::fprintf(stderr, "%d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("loader test: PASS\n");
    return 0;
}
