# mini-vllm

A from-scratch LLM inference engine for a single consumer GPU. It serves
Qwen2.5-0.5B-Instruct behind an OpenAI-compatible API, and on an RTX 4050
laptop GPU it **beats vLLM 0.35 at 1–8 concurrent users** and stays within
5% at 64.

Everything below the HuggingFace weights is our own: the model forward pass,
paged KV cache, scheduler, CUDA-graph runner, a Triton paged-attention
kernel, and the server.

## Results vs vLLM

Same laptop, same session, both servers on the GPU one at a time
(`python -m bench.compare`). Each request has a 256-token prompt and
generates 256 tokens (`ignore_eos`), streamed over HTTP.

| Concurrent users | mini-vllm | vLLM 0.35 | Throughput | Time to first token (median) | Time per output token (median) |
|---|---|---|---|---|---|
| 1 | **109 tok/s** | 92 tok/s | **+19%** | **37 ms** vs 57 ms | **9.05 ms** vs 10.72 ms |
| 8 | **702 tok/s** | 646 tok/s | **+9%** | 248 ms vs 212 ms | **10.73 ms** vs 11.76 ms |
| 32 | 1760 tok/s | 1777 tok/s | −1% | 609 ms vs 348 ms | **15.91 ms** vs 16.24 ms |
| 64 | 2676 tok/s | 2815 tok/s | −5% | 615 ms vs 509 ms | 21.27 ms vs 20.34 ms |

Raw data: [bench/results/compare-20261228-1826.md](bench/results/compare-20261228-1826.md).

What to keep in mind when reading these numbers:
- **Hardware.** RTX 4050 Laptop (6 GB), Windows 11. The GPU was power-capped
  during the run (about 50 W, SM clock well under its maximum). That slows
  both engines equally, but absolute numbers are lower than a desktop GPU
  would give.
- **vLLM setup.** vLLM runs in WSL2 (Ubuntu 24.04), because it doesn't run on
  native Windows: `--dtype bfloat16 --max-model-len 2048 --max-num-seqs 64
  --gpu-memory-utilization 0.85`. mini-vllm runs natively, with the same
  limits.
- **Known gap.** At 32 and 64 users our median time to first token is
  higher than vLLM's. That is the next thing to fix (see Roadmap).

## How it got there

Each row is one change, measured against the row before it (details in
[docs/f4-performance.md](docs/f4-performance.md)).

| Change | Effect |
|---|---|
| CUDA graphs for decode | Removes ~400 kernel launches per step from Python |
| KV pool laid out `[kv_heads, slots, dim]` | Batch-64 decode 2,007 → 3,607 tok/s (offline) |
| Fused element-wise ops (`torch.compile` + Triton) | Fewer, bigger kernels around each matmul |
| Prefill as padded causal batches on FlashAttention | 322 → 195 ms per 4,096 prompt tokens |
| **Triton paged-attention kernel** (reads KV blocks in place) | Batch-64 decode **+88%** (1,930 → 3,634 tok/s) |
| **Chunked prefill** (decodes and prompt chunks in one batch) | 64-user time to first token 1,405 → 432 ms |
| **Async scheduling** (CPU prepares step k+1 while GPU runs step k) | 1-user throughput +17%; GPU busy 96% of each step |

## Layout

```
mini_vllm/
  model/      our Qwen2 forward pass, fused ops, Triton paged attention
  memory/     paged KV cache: block manager + GPU pool
  engine/     sequences, scheduler, model runner (CUDA graphs), engine loop
  api/        OpenAI-compatible server (separate engine process)
tests/        correctness tests (exact match against HuggingFace / reference decoding)
bench/        serving benchmark and the vLLM head-to-head script
docs/         design notes for each step + research
```

## Run it

```
pip install -r requirements.txt
python -m mini_vllm.api.server --port 8000          # OpenAI-compatible server
python -m pytest tests/ -q                          # 32 correctness tests
python -m bench.compare                             # head-to-head vs vLLM (needs vLLM in WSL)
```

The tests run in fp32 and require **exact** token matches against
one-prompt-at-a-time greedy decoding. That covers the kernel, chunked
prefill with 5-token chunks, preemption and async scheduling. A difference
means a bug, not rounding.

## Roadmap

| Step | What | Status |
|---|---|---|
| F1 | Own Qwen2 forward pass, verified against HF | done |
| F2 | Paged KV cache + block manager with a memory cap | done |
| F3 | Engine loop, continuous batching, OpenAI-compatible server | done |
| F4 | CUDA graphs, fused ops, Triton paged attention, chunked prefill, async scheduling | done |
| F4+ | Fix time to first token at 32–64 users; close the last 5% | next |
| B1–B4 | Latency receipts: per-request explanation of delay, swappable scheduling policies | planned |
