# mini-vllm

A small, from-scratch LLM inference engine for a single consumer GPU
(currently Qwen2.5-0.5B-Instruct on an RTX 4050 laptop GPU).

The goal is not to clone vLLM but to build a fully instrumented engine whose
scheduler can explain every decision: each request gets a "latency receipt"
saying why it took as long as it did.

## Layout

```
mini_vllm/
  model/      our own Qwen2 forward pass (loads HF weights)
  memory/     paged KV cache: block manager + GPU pool
  engine/     sequences, request queue, engine loop
tests/        correctness tests (compared against HuggingFace)
bench/        demos and benchmarks
docs/         step-by-step explainers + research
```

## Roadmap

| Step | What | Status |
|---|---|---|
| F1 | Own Qwen2 forward pass, verified against HF | done |
| F2 | Paged KV cache + block manager with a memory cap | done |
| F3 | Engine loop + continuous batching + API server | next |
| F4 | CUDA graphs + benchmarks vs HF / Ollama | |
| B1–B4 | Latency receipts, scheduling policies, trace replay, demo | |

## Run the tests

```
.venv/Scripts/python -m pytest tests/ -v
```
