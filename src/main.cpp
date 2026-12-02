// Loads the exported weight file and prints every tensor's name and shape.
//
//   ./build/gpt2_main [weights/gpt2-124M.bin]

#include <cstdio>
#include <exception>
#include <string>

#include "loader.h"

static std::string shape_str(const Tensor& t) {
    std::string s = "[";
    for (size_t i = 0; i < t.shape.size(); ++i) {
        if (i) s += ", ";
        s += std::to_string(t.shape[i]);
    }
    return s + "]";
}

int main(int argc, char** argv) {
    const std::string path = argc > 1 ? argv[1] : "weights/gpt2-124M.bin";

    Weights w;
    try {
        w.load(path);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "failed to load %s: %s\n", path.c_str(), e.what());
        return 1;
    }

    const Config& c = w.config;
    std::printf("config: n_layer=%u n_head=%u n_embd=%u n_ctx=%u vocab_size=%u\n\n",
                c.n_layer, c.n_head, c.n_embd, c.n_ctx, c.vocab_size);

    size_t total = 0;
    for (const Tensor& t : w.tensors) {
        std::printf("%-28s %s\n", t.name.c_str(), shape_str(t).c_str());
        total += t.numel();
    }
    std::printf("\ntensors: %zu  params: %zu\n", w.tensors.size(), total);
    return 0;
}
