#include "decoder.h"

#include "ops_fast.h"

std::string CpuDecoder::describe() const {
    if (model_.exec().naive) return "cpu: naive (single-threaded)";
    std::string d = "cpu: fast, " + std::to_string(model_.threads()) + " threads";
    d += model_.exec().simd && matmul_has_simd() ? ", NEON" : ", no SIMD";
    return d;
}
