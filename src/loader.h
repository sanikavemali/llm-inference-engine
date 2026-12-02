#pragma once

// GPT-2 weight loader: YOU write this file.
//
// src/main.cpp and tests/test_loader.cpp are written against the interface
// below. If you change it, update those two files to match.
//
//   struct Config  { uint32_t n_layer, n_head, n_embd, n_ctx, vocab_size; };
//
//   struct Tensor {
//       std::string           name;
//       std::vector<uint32_t> shape;
//       const float*          data;     // points into memory owned by Weights
//       size_t numel() const;           // product of shape
//   };
//
//   struct Weights {
//       Config              config;
//       std::vector<Tensor> tensors;    // in file order
//
//       void load(const std::string& path);              // throws std::runtime_error
//       const Tensor& get(const std::string& name) const; // throws if not found
//       ~Weights();                                      // releases the file memory
//   };
