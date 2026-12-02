cmake_minimum_required(VERSION 3.20)
project(gpt2_engine LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# -O2 for every build. Leave CMAKE_BUILD_TYPE empty so it does not add -O3/-O0.
# Warning flags are for the C++ compiler only (nvcc does not accept them).
add_compile_options(-O2 $<$<COMPILE_LANGUAGE:CXX>:-g$<SEMICOLON>-Wall$<SEMICOLON>-Wextra$<SEMICOLON>-Wpedantic>)

# Optional CUDA backend: cmake -B build -DGPT2_CUDA=ON [-DCMAKE_CUDA_ARCHITECTURES=75]
# Off by default, so machines without the CUDA toolkit (e.g. macOS) build as before.
option(GPT2_CUDA "Build the CUDA backend (needs nvcc and an NVIDIA GPU to run)" OFF)
if(GPT2_CUDA)
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        set(CMAKE_CUDA_ARCHITECTURES 60 75)  # P100 = sm_60, T4 = sm_75
    endif()
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 17)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    find_package(CUDAToolkit REQUIRED)
endif()

set(GPT2_WEIGHTS "${CMAKE_SOURCE_DIR}/weights/gpt2-124M.bin"
    CACHE FILEPATH "Path to the exported GPT-2 weight file")
set(GPT2_ACTS "${CMAKE_SOURCE_DIR}/weights/gpt2-124M-acts.bin"
    CACHE FILEPATH "HF reference activations from scripts/gen_model_refs.py")
set(GPT2_TOKENIZER "${CMAKE_SOURCE_DIR}/weights/gpt2-tokenizer.txt"
    CACHE FILEPATH "BPE vocab/merges from scripts/export_tokenizer.py")

# Engine core: a library, so main and the tests link the same code.
add_library(gpt2_core
    src/loader.cpp
    src/ops.cpp
    src/attention.cpp
    src/attention_kv.cpp
    src/model.cpp
    src/tokenizer.cpp
    src/generate.cpp
    src/bench.cpp
    src/decoder.cpp
    src/threadpool.cpp
    src/ops_fast.cpp)
find_package(Threads REQUIRED)
target_include_directories(gpt2_core PUBLIC src)
target_link_libraries(gpt2_core PUBLIC Threads::Threads)

# CUDA backend: kernels (.cu, compiled by nvcc) and the GPU model (plain C++ on gpu.h).
if(GPT2_CUDA)
    add_library(gpt2_cuda
        src/cuda/gpu_runtime.cu
        src/cuda/kernels.cu
        src/cuda/gpu_model.cpp)
    target_include_directories(gpt2_cuda PUBLIC src/cuda)
    target_link_libraries(gpt2_cuda PUBLIC gpt2_core CUDA::cudart)
    target_compile_definitions(gpt2_cuda PUBLIC GPT2_WITH_CUDA)
endif()

# Text generation CLI: ./build/gpt2 "prompt" --max-tokens 50 --temperature 0.8 --top-k 40
add_executable(gpt2 src/cli.cpp)
target_link_libraries(gpt2 PRIVATE gpt2_core)
if(GPT2_CUDA)
    target_link_libraries(gpt2 PRIVATE gpt2_cuda)
endif()
target_compile_definitions(gpt2 PRIVATE
    GPT2_DEFAULT_WEIGHTS="${GPT2_WEIGHTS}"
    GPT2_DEFAULT_TOKENIZER="${GPT2_TOKENIZER}")

# Prints every tensor's name and shape.
add_executable(gpt2_main src/main.cpp)
target_link_libraries(gpt2_main PRIVATE gpt2_core)

# Tests
enable_testing()

add_executable(test_loader tests/test_loader.cpp)
target_link_libraries(test_loader PRIVATE gpt2_core)
add_test(NAME loader
         COMMAND test_loader ${GPT2_WEIGHTS} ${CMAKE_SOURCE_DIR}/tests/data/loader_ref.txt)
# Exit code 77 = weights file missing -> reported as "skipped" instead of failed.
set_tests_properties(loader PROPERTIES SKIP_RETURN_CODE 77)

# Reference values in tests/data/ops_ref.h come from scripts/gen_ops_refs.py.
add_executable(test_ops tests/test_ops.cpp)
target_link_libraries(test_ops PRIVATE gpt2_core)
target_include_directories(test_ops PRIVATE tests/data)
add_test(NAME ops COMMAND test_ops)

# attention() on small hand-checkable inputs (no weights needed).
add_executable(test_attention tests/test_attention.cpp)
target_link_libraries(test_attention PRIVATE gpt2_core)
target_include_directories(test_attention PRIVATE tests/data)
add_test(NAME attention COMMAND test_attention)

# Forward pass vs HF, stage by stage. Activations come from scripts/gen_model_refs.py.
add_executable(test_model tests/test_model.cpp)
target_link_libraries(test_model PRIVATE gpt2_core)
add_test(NAME model COMMAND test_model ${GPT2_WEIGHTS} ${GPT2_ACTS})
set_tests_properties(model PROPERTIES SKIP_RETURN_CODE 77)

# BPE tokenizer vs HF on tricky + random strings (tests/data/tokenizer_ref.txt).
add_executable(test_tokenizer tests/test_tokenizer.cpp)
target_link_libraries(test_tokenizer PRIVATE gpt2_core)
add_test(NAME tokenizer
         COMMAND test_tokenizer ${GPT2_TOKENIZER} ${CMAKE_SOURCE_DIR}/tests/data/tokenizer_ref.txt)
set_tests_properties(tokenizer PROPERTIES SKIP_RETURN_CODE 77)

# Greedy generation vs HF (with and without KV cache); reports tokens/sec.
add_executable(test_generate tests/test_generate.cpp)
target_link_libraries(test_generate PRIVATE gpt2_core)
add_test(NAME generate
         COMMAND test_generate ${GPT2_WEIGHTS} ${GPT2_TOKENIZER} ${CMAKE_SOURCE_DIR}/tests/data/generate_ref.txt)
set_tests_properties(generate PROPERTIES SKIP_RETURN_CODE 77)

# Optimized kernels vs the reference ops on many shapes and thread counts.
add_executable(test_ops_fast tests/test_ops_fast.cpp)
target_link_libraries(test_ops_fast PRIVATE gpt2_core)
add_test(NAME ops_fast COMMAND test_ops_fast)

# CUDA tests: each kernel vs the CPU ops, and the GPU forward pass vs HF.
# Exit code 77 (no GPU, or weights missing) -> skipped.
if(GPT2_CUDA)
    add_executable(test_cuda_kernels tests/test_cuda_kernels.cpp)
    target_link_libraries(test_cuda_kernels PRIVATE gpt2_cuda)
    add_test(NAME cuda_kernels COMMAND test_cuda_kernels)
    set_tests_properties(cuda_kernels PROPERTIES SKIP_RETURN_CODE 77)

    add_executable(test_cuda_model tests/test_cuda_model.cpp)
    target_link_libraries(test_cuda_model PRIVATE gpt2_cuda)
    add_test(NAME cuda_model
             COMMAND test_cuda_model ${GPT2_WEIGHTS} ${GPT2_ACTS} ${CMAKE_SOURCE_DIR}/tests/data/generate_ref.txt)
    set_tests_properties(cuda_model PROPERTIES SKIP_RETURN_CODE 77)
endif()
