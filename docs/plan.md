# LLM Inference Engine — Week-by-Week Plan

_Written Dec 20, 2026. Update when a checkpoint is missed._

## Status
_Updated Dec 31, 2026_
- **Done:** the full stories15M forward pass, greedy sampling and the generation loop. Logits and the first 5 generated tokens match PyTorch in automated tests. 96/96 tests pass in both builds.
- **Written by Claude, Kevin still has to study and explain:** the tokenizer, temperature and top-p sampling, and connecting them to `generate` and the demo.
- **On schedule:** the Dec 31 checkpoint is met.
- **Next:** the Jan 1–15 block (cleanup, sanitizer pass, memory hierarchy reading, GPU-access email).

**Open "why" questions (Kevin deferred these; answer before mock interview #1):**
1. Why does softmax subtract the max, and why doesn't that change the answer?
2. What does `eps` protect against in RMSNorm? Why is there one weight per column?
3. In matmul, how far do you move in memory in A and in B as `p` goes up by 1? Which is slower to read, and why?
4. Why must `generate` take `tokens` by value and not by `const&`? (Cheap to copy is only half of it.)
5. Why don't old tokens' keys and values change when a new token is added?

## Setup
- **Machine:** Apple M5, 16 GB RAM, macOS → SIMD is **ARM NEON** (not AVX). Profiler is **Instruments** (no `perf` or valgrind on macOS).
- **NVIDIA GPU:** none yet. **Action:** ask a UVA professor/lab or UVA Research Computing about GPU cluster access **by Jan 31**. Have access confirmed by Mar 1 or M4 shrinks.
- **Time budget:**
  - Dec 21–31: about 5 hrs/day, so **~55 hrs** ← the most important stretch of the project
  - Jan 1–15: 1–5 hrs/week, so **~2–10 hrs**
  - Jan 16 on: 5–10 hrs/week (**~30–60 hrs** through Feb, **~60–120 hrs** for Mar–May)

## Honest feasibility
- Rough planning guesses (NOT benchmark numbers): M1 ≈ 55–70 hrs, M2 ≈ 45–60, M3 ≈ 40–50, M4 ≈ 30–50 for someone new to C++.
- **Resume version by Feb 28:** M1 + most of M2 (KV cache, matmul, SIMD, threads) is realistic. Quantization lands in early March unless the December sprint runs ahead.
- If "February" means **Feb 1**, the realistic resume version is **M1 only**.
- The full project fits only if hours stay near the top of your range. M4 is the first thing cut.

## Milestone 1: Correct CPU engine
| Dates | Hrs | Work | Checkpoint |
|---|---|---|---|
| Dec 21–22 | ~10 | Toolchain, C++ basics in context. **Task 1: Tensor class.** Task 2: Python reference harness (PyTorch dumps of reference tensors) + `allclose` helper | Tests green under ASan/UBSan |
| Dec 23–25 | ~10–15 | Load stories15M weights. Naive matmul, RMSNorm, softmax, SiLU, each tested against PyTorch | Each op matches the reference |
| Dec 26–28 | ~15 | RoPE, causal multi-head attention, SwiGLU FFN, full forward pass (no KV cache yet) | Full logits match PyTorch within tolerance |
| Dec 29–31 | ~15 | Llama-2 tokenizer (BPE), sampling (greedy/temperature/top-p), text generation from start to finish | **stories15M writes stories; logits test automated** |
| Jan 1–15 | ~2–10 | Cleanup, sanitizer pass, README skeleton, read up on the memory hierarchy, send the GPU-access email | — |
| Jan 16–31 | ~15 | Second model: **SmolLM2-135M** (Llama architecture, GQA, safetensors, byte-level BPE, tied embeddings) | **M1 done → mock interview #1** |

**Behind-schedule rule:** if stories15M isn't generating by **Jan 15**, we stop and re-plan. Feb 28 then becomes M1 + KV cache only.

## Milestone 2: Fast CPU engine (predict first, then measure)
| Dates | Work |
|---|---|
| Feb 1–7 | Benchmark harness (fixed prompt, N runs, hardware/flags recorded), Instruments profile, llama.cpp CPU baseline (same model and precision, **GPU off**, same threads). Optimization #1: **KV cache** |
| Feb 8–14 | Cache-friendly matmul (loop order, tiling) |
| Feb 15–21 | **NEON** SIMD kernels |
| Feb 22–28 | Thread pool (watch P-cores vs E-cores) → **Resume version v1** |
| Mar 1–14 | INT8, then INT4 block quantization → **M2 done → mock interview #2**, update resume |

## Milestone 3: Serving layer (Mar 15 – Apr 25, ~6 weeks)
Locked request queue → continuous batching → paged KV cache → streaming → load generator → TTFT and p50/p99 latency at several load levels → mock interview #3.

## Milestone 4: GPU backend (Apr 26 – late May, minus finals)
Needs NVIDIA access. Minimum version: naive then tiled CUDA matmul, simple attention kernel, output matches CPU, benchmark against the CPU engine and llama.cpp. Cut scope here first.

## Mac-specific benchmark notes
- llama.cpp uses Metal (the GPU) by default on Mac. For CPU comparisons, force CPU-only with matching thread counts.
- Laptop thermals vary, so do warm-up runs and report several runs, not the best one.
- Check your core layout with `sysctl hw.perflevel0.physicalcpu hw.perflevel1.physicalcpu` and record it in the README.
