cmake_minimum_required(VERSION 3.20)
project(gpt2_engine LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# -O2 for every build. Leave CMAKE_BUILD_TYPE empty so it does not add -O3/-O0.
add_compile_options(-O2 -g -Wall -Wextra -Wpedantic)

set(GPT2_WEIGHTS "${CMAKE_SOURCE_DIR}/weights/gpt2-124M.bin"
    CACHE FILEPATH "Path to the exported GPT-2 weight file")
set(GPT2_ACTS "${CMAKE_SOURCE_DIR}/weights/gpt2-124M-acts.bin"
    CACHE FILEPATH "HF reference activations from scripts/gen_model_refs.py")

# Engine core: a library, so main and the tests link the same code.
add_library(gpt2
    src/loader.cpp
    src/ops.cpp
    src/attention.cpp
    src/model.cpp)
target_include_directories(gpt2 PUBLIC src)

# Prints every tensor's name and shape.
add_executable(gpt2_main src/main.cpp)
target_link_libraries(gpt2_main PRIVATE gpt2)

# Tests
enable_testing()

add_executable(test_loader tests/test_loader.cpp)
target_link_libraries(test_loader PRIVATE gpt2)
add_test(NAME loader
         COMMAND test_loader ${GPT2_WEIGHTS} ${CMAKE_SOURCE_DIR}/tests/data/loader_ref.txt)
# Exit code 77 = weights file missing -> reported as "skipped" instead of failed.
set_tests_properties(loader PROPERTIES SKIP_RETURN_CODE 77)

# Reference values in tests/data/ops_ref.h come from scripts/gen_ops_refs.py.
add_executable(test_ops tests/test_ops.cpp)
target_link_libraries(test_ops PRIVATE gpt2)
target_include_directories(test_ops PRIVATE tests/data)
add_test(NAME ops COMMAND test_ops)

# attention() on small hand-checkable inputs (no weights needed).
add_executable(test_attention tests/test_attention.cpp)
target_link_libraries(test_attention PRIVATE gpt2)
target_include_directories(test_attention PRIVATE tests/data)
add_test(NAME attention COMMAND test_attention)

# Forward pass vs HF, stage by stage. Activations come from scripts/gen_model_refs.py.
add_executable(test_model tests/test_model.cpp)
target_link_libraries(test_model PRIVATE gpt2)
add_test(NAME model COMMAND test_model ${GPT2_WEIGHTS} ${GPT2_ACTS})
set_tests_properties(model PROPERTIES SKIP_RETURN_CODE 77)
