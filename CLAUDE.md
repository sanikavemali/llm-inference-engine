# Project: GPT-2 inference engine from scratch (C++ → CUDA)

## My role vs yours
- I write the core logic myself: matmul, attention, layernorm, GELU, CUDA kernels.
- For those parts, explain the concept, give pseudocode and a step-by-step
  trace with small example numbers. Do NOT write the implementation unless I ask.
- You may write: build setup (CMake), the Python weight-export script,
  test harnesses, benchmark scripts, and help me debug.

## Rules
- C++17, no external ML libraries (no PyTorch/Eigen in the engine).
- Every component gets a test that compares against Hugging Face outputs.
- Use python3.12 for the venv (python3.12 -m venv .venv).
- Small commits with clear messages.
