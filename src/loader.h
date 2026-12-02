#pragma once

// GPT-2 weight loader.
// Reads the .bin file made by scripts/export_weights.py using mmap.
// Tensors are lightweight views (name + shape + pointer) into the mapped file.

#include <cstdint>
#include <cstddef>
#include <string>
#include <vector>
#include <unordered_map>

struct Config {
    uint32_t n_layer;
    uint32_t n_head;
    uint32_t n_embd;
    uint32_t n_ctx;
    uint32_t vocab_size;
};

struct Tensor {
    std::string           name;
    std::vector<uint32_t> shape;
    const float*          data;     // points into memory owned by Weights
    size_t numel() const;           // product of shape
};

struct Weights {
    Config              config{};
    std::vector<Tensor> tensors;    // in file order

    Weights() = default;
    Weights(const Weights&) = delete;            // copying would leave dangling pointers
    Weights& operator=(const Weights&) = delete;
    ~Weights();                                  // munmap + close

    void load(const std::string& path);              // throws std::runtime_error
    const Tensor& get(const std::string& name) const; // throws if not found

private:
    const uint8_t* base_ = nullptr;   // start of the mmapped file
    size_t         size_ = 0;         // file size in bytes (needed for munmap)
    int            fd_   = -1;        // file descriptor (needed for close)
    std::unordered_map<std::string, size_t> index_;  // tensor name -> position in `tensors`
};