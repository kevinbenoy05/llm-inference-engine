# LLM Inference Engine

An LLM inference engine written from scratch in C++20, with no ML libraries in the engine. It loads a small Llama-style model and generates text on the CPU. PyTorch is used only to check that the answers are right.

**Status:** it runs [stories15M](https://huggingface.co/karpathy/tinyllamas), a 15M-parameter Llama-style model, and its outputs match PyTorch in automated tests. It is correct but not optimized yet.

```
$ ./build-release/story_demo 40 | python3 scripts/decode.py
Once upon a time, there was a little girl named Lily. She loved to play outside in the
sunshine. One day, she saw a big, red ball in the sky. It was the sun!
```

## What works
- **Tensor class** with shapes, strides and bounds checking
- **Model loading** from the llama2.c weight format
- **Llama building blocks:** RMSNorm, rotary position embeddings (RoPE), causal multi-head attention (with grouped-query support) and the SwiGLU feed-forward layer
- **Full forward pass** through all 6 layers
- **Text generation** with greedy sampling

## How it works

```
token IDs -> embedding -> 6 x (attention + feed-forward) -> scores for the next token
    ^                                                                  |
    +------------------- append the best-scoring token <---------------+
```

| File | What it does |
|---|---|
| `src/tensor.*` | Multi-dimensional array over one flat buffer |
| `src/ops.*` | Matmul, softmax, RMSNorm, RoPE, attention, feed-forward |
| `src/model.*` | Reads the weights and runs the forward pass |
| `src/sampler.*` | Picks the next token from the scores |
| `src/generate.*` | The generation loop |
| `tools/story_demo.cpp` | Demo program |
| `scripts/dump_reference.py` | Saves PyTorch's answers for the tests |

## Try it
Needs CMake 3.24+, a C++20 compiler and Python 3.9+. Developed on an Apple M5 with Apple clang.

```bash
# Download the model (about 60 MB) and its vocabulary
mkdir -p models
curl -L -o models/stories15M.bin https://huggingface.co/karpathy/tinyllamas/resolve/main/stories15M.bin
curl -L -o models/tokenizer.bin https://raw.githubusercontent.com/karpathy/llama2.c/master/tokenizer.bin

# Build with optimizations and generate 40 tokens
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release
cmake --build build-release -j8 --target story_demo
./build-release/story_demo 40 | python3 scripts/decode.py
```

The prompt is fixed for now, and a small Python script turns token IDs into words. A C++ tokenizer will replace both. Each new token takes longer than the last, because there is no KV cache yet.

## Tests
67 tests cover the engine. The math ops, the full model's logits and the generated tokens are compared with PyTorch's answers, which are saved in `tests/reference`.

```bash
cmake -S . -B build && cmake --build build -j8
ctest --test-dir build -j8 --output-on-failure

# Again with AddressSanitizer and UndefinedBehaviorSanitizer
cmake -S . -B build-asan -DSANITIZE=ON && cmake --build build-asan -j8
ctest --test-dir build-asan -j8 --output-on-failure
```

Tests that need the real model are skipped if it isn't downloaded.

## Roadmap
1. **Correct CPU engine (in progress):** C++ tokenizer, temperature and top-p sampling, then a second model, SmolLM2-135M
2. **Fast CPU engine:** KV cache, cache-friendly matmul, ARM NEON, multithreading, INT8/INT4 quantization, with measurements before and after each step
3. **Serving:** continuous batching, paged KV cache, streaming, latency under load
4. **GPU:** CUDA matmul and attention
