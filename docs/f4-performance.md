# F4: making it fast

How mini-vllm went from far behind vLLM to beating it at low concurrency
on one laptop GPU. Each section covers what was slow, how we found it, what
changed and what it bought.

Terms used below:
- **Prefill**: processing a new prompt (many tokens at once).
- **Decode**: generating one new token per request per step.
- **KV cache**: the keys and values of every past token, kept so they
  aren't recomputed. Stored in fixed-size *blocks* of 16 tokens (F2).
- **TTFT / TPOT**: time to first token / time per output token after that.

## 1. Triton paged-attention kernel

**Problem.** In each decode step, every request's attention first
*gathered* all of its cached K/V blocks into a new contiguous tensor, then
ran a normal matmul on that copy. At 64 requests × 500 tokens, that copy
was the biggest single cost of the step.

**Change.** [paged_attention.py](../mini_vllm/model/paged_attention.py) has
one Triton program per (request, KV head):
- It walks that request's block table and loads each 16-token block
  straight from the pool. Nothing is copied.
- It keeps an *online softmax* (running max, running sum, running weighted
  sum of V), so it never needs all the scores at once.
- Qwen2 has 7 query heads per KV head (GQA). One program serves all 7, so
  each block is loaded once and used 7 times.

**Result.** Same GPU, A/B in one sitting:

| Batch | Gather path | Kernel |
|---|---|---|
| 8 | 627 tok/s | 747 |
| 32 | 1,408 | 2,129 |
| 64 | 1,930 | 3,634 (+88%) |

**Tested.** The kernel is compared against a PyTorch reference (fp32 and
bf16, block sizes 16 and 4). Block size 4 is below Triton's `tl.dot`
minimum, so the kernel falls back to plain multiply-and-sum there.

## 2. Chunked prefill

**Problem.** After the kernel, decode speed matched vLLM, but TTFT under
load was 3× worse. Profiling a prefill step showed matrix multiplies at 83%
of its time, already at ~75% of what the GPU can do. So the math wasn't the
problem. The problem was *scheduling*:
- Prompts ran as big separate prefill steps.
- Requests that were already generating waited during them.
- Batches were coarse, so a typical request waited for most of the queue.

**Change.** Every step is now one mixed batch under a token budget (2,048):
- Each running request gets the gap between the tokens it has cached
  (`num_computed_tokens`) and the tokens it has: 1 token while decoding,
  the next chunk of its prompt while prefilling.
- Leftover budget admits new requests.
- The model sees the step as one flat row of N tokens from any sequences
  ([`FlatContext`](../mini_vllm/model/qwen2.py)). Everything but attention is
  per-token, so mixing costs nothing.
- The Triton kernel gained a per-token "which block table, how many keys"
  input. One launch now serves decode tokens and causal prompt chunks.

**Side benefit.** The kernel loops only over the blocks each token needs,
so block-table width costs nothing. CUDA graphs went from 106 (batch ×
context buckets, plus prefill shapes) to 21 (one per token-count bucket),
and about 1 GB less memory is reserved.

**Result.** At 64 users, median TTFT went 1,405 → 432 ms, and throughput
went 2,421 → 2,712 tok/s.

## 3. Async scheduling

**Problem.** A CPU profile of a 64-request step: ~14 ms waiting for the GPU,
plus ~9 ms of CPU work (building inputs, launching the graph) that ran
*before* the GPU could start. CPU and GPU took turns.

**Change.** The engine schedules and launches step k+1 *before* reading
back step k's sampled tokens.
- The CPU doesn't know those tokens yet. Each one sits in its sequence as
  a placeholder (`-1`, with `pending_row` pointing at its row in step k's
  output). Before step k+1 runs, a small GPU index copy fills them into
  step k+1's inputs.
- A request that hits EOS is noticed one step late. Its extra token is
  dropped.
- A request that has reached `max_tokens` is never scheduled again.

**Result.** The GPU is now busy 96% of each step. Offline, 1-user
throughput rose 96 → 108 tok/s. In serving, mini-vllm beats vLLM by 19% at
1 user.

## Benchmark method

[bench/compare.py](../bench/compare.py) runs mini-vllm, then vLLM (in
WSL2), on the same GPU. Before starting it checks that the laptop is on AC
power and the GPU is idle. Workload: random-token prompts of 256 tokens,
256 output tokens with `ignore_eos`, streamed. Concurrency 1, 8, 32 and 64
(20 / 96 / 192 / 256 requests). This matches vLLM's own `random` benchmark
dataset.

Lessons learned about measuring on a laptop:
- The GPU is often power- or thermal-capped. Its speed swings ±5% between
  runs and much more on battery.
- Only compare runs from the same sitting, and alternate the order when
  A/B testing.
- Never run anything else on the GPU during a benchmark.

## What's still open

- **TTFT at 32–64 users** is higher than vLLM's (about 610 vs 350–510 ms).
  It rose after async scheduling. A likely cause is that new requests are
  admitted one step later than before. Not yet investigated.
- **The last 5% at 64 users** is now pure GPU time. vLLM's remaining edge
  is in its kernels and fusions.
