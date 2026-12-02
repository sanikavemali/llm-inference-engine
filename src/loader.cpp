#include "loader.h"

#include <cstring>      // memcpy, memcmp
#include <stdexcept>    // std::runtime_error
#include <fcntl.h>      // open
#include <sys/stat.h>   // fstat
#include <sys/mman.h>   // mmap, munmap
#include <unistd.h>     // close
#include <utility>      // std::move

// ---------- helpers: read little-endian ints from raw bytes ----------
static uint32_t read_u32(const uint8_t* p) {
    uint32_t v;
    std::memcpy(&v, p, 4);
    return v;
}

static uint64_t read_u64(const uint8_t* p) {
    uint64_t v;
    std::memcpy(&v, p, 8);
    return v;
}

// ---------- Tensor ----------
size_t Tensor::numel() const {
    size_t n = 1;
    for (uint32_t d : shape) n *= d;
    return n;
}

// ---------- Weights ----------
Weights::~Weights() {
    if (base_ != nullptr) munmap(const_cast<uint8_t*>(base_), size_);
    if (fd_ != -1)        close(fd_);
}

const Tensor& Weights::get(const std::string& name) const {
    auto it = index_.find(name);
    if (it == index_.end()) throw std::runtime_error("no tensor named " + name);
    return tensors[it->second];
}

void Weights::load(const std::string& path) {
    // ---------- Part A: map the file into memory ----------
    fd_ = open(path.c_str(), O_RDONLY);
    if (fd_ == -1) throw std::runtime_error("cannot open " + path);

    struct stat st;
    if (fstat(fd_, &st) != 0) throw std::runtime_error("fstat failed");
    size_ = static_cast<size_t>(st.st_size);
    if (size_ < 48) throw std::runtime_error("file too small");

    void* p = mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd_, 0);
    if (p == MAP_FAILED) throw std::runtime_error("mmap failed");
    base_ = static_cast<const uint8_t*>(p);

    // ---------- Part B: the 48-byte header ----------
    if (std::memcmp(base_, "GPT2", 4) != 0) throw std::runtime_error("bad magic");

    uint32_t version = read_u32(base_ + 4);
    if (version != 1) throw std::runtime_error("unsupported version");

    config.n_layer    = read_u32(base_ + 8);
    config.n_head     = read_u32(base_ + 12);
    config.n_embd     = read_u32(base_ + 16);
    config.n_ctx      = read_u32(base_ + 20);
    config.vocab_size = read_u32(base_ + 24);

    uint32_t n_tensors = read_u32(base_ + 28);

    uint32_t dtype = read_u32(base_ + 32);
    if (dtype != 0) throw std::runtime_error("expected float32 (dtype 0)");
    // bytes 36-39 are reserved, skip them

    uint64_t data_start = read_u64(base_ + 40);
    if (data_start > size_) throw std::runtime_error("data_start past end of file");

    // ---------- Part C: tensor table (next piece) ----------
        // ---------- Part C: tensor table ----------
    // Each entry: name_len(u32) | name(bytes) | ndim(u32) | shape(u32 x ndim) | offset(u64) | nbytes(u64)
    size_t pos = 48;   // the table starts right after the 48-byte header

    // make sure the next n bytes are still inside the table, not past it
    auto need = [&](size_t n) {
        if (pos + n > data_start) throw std::runtime_error("truncated tensor table");
    };

    tensors.clear();
    index_.clear();
    tensors.reserve(n_tensors);

    for (uint32_t i = 0; i < n_tensors; ++i) {
        Tensor t;

        // 1. name
        need(4);
        uint32_t name_len = read_u32(base_ + pos);
        pos += 4;
        need(name_len);
        t.name.assign(reinterpret_cast<const char*>(base_ + pos), name_len);
        pos += name_len;

        // 2. shape
        need(4);
        uint32_t ndim = read_u32(base_ + pos);
        pos += 4;
        if (ndim == 0 || ndim > 4) throw std::runtime_error("bad ndim for " + t.name);
        need(4 * ndim);
        t.shape.resize(ndim);
        for (uint32_t k = 0; k < ndim; ++k) {
            t.shape[k] = read_u32(base_ + pos + 4 * k);
        }
        pos += 4 * ndim;

        // 3. where the data lives
        need(16);
        uint64_t offset = read_u64(base_ + pos);
        uint64_t nbytes = read_u64(base_ + pos + 8);
        pos += 16;

        // 4. sanity checks
        if (nbytes != 4 * t.numel())
            throw std::runtime_error("size mismatch for " + t.name);
        if (offset < data_start || offset > size_ || nbytes > size_ - offset)
            throw std::runtime_error("out of bounds: " + t.name);

        // 5. point at the floats (no copying)
        t.data = reinterpret_cast<const float*>(base_ + offset);

        index_[t.name] = tensors.size();
        tensors.push_back(std::move(t));
    }
}