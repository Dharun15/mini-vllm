# F2: paged KV cache

> **TL;DR:** the KV cache is now one big pre-allocated pool cut into **blocks of 16 tokens**. Each request gets blocks **only as it grows**, and finished requests give them back right away. Result in the demo: **48% less memory** than reserving the maximum length per request, and 10 prompts decode **6.3× faster together** than one at a time.

## The idea in 3 lines

1. **Before (F1):** each request's cache was one tensor that grew with `torch.cat`, which copies everything on **every step**.
2. **Now:** one big pool is allocated **once** at startup. A request owns a list of block numbers, its **block table**.
3. Blocks don't need to be next to each other, so there are **no gaps and no copying**.

> **Analogy:** a binder with numbered pages. Each request owns some pages in order (its block table). When a page fills up, it takes the next free page from anywhere in the binder.

## The 3 new files

| File | Job | Touches the GPU? |
|---|---|---|
| `mini_vllm/memory/block_manager.py` | **Bookkeeping:** which block belongs to which request, the free list, `append`, `free` | ❌ plain Python |
| `mini_vllm/memory/kv_pool.py` | **Storage:** the big K and V tensors; `write` and `gather` rows by slot number | ✅ |
| `mini_vllm/model/batch.py` | **Glue:** turns a list of requests into one padded GPU batch (positions, slots, mask) | builds the tensors |

## Key words

| Word | Meaning |
|---|---|
| **Block** | 16 consecutive token slots in the pool |
| **Slot** | One token's K/V row: `slot = block_id × 16 + offset` |
| **Block table** | One request's list of block ids, in order, e.g. `[7, 2, 19]` |
| **slot_mapping** | Where to **write** this step's new K/V |
| **gather_slots** | Where to **read** all of a request's K/V from |
| **Padding** | Requests have different lengths, so shorter rows are padded. Padded tokens are never written (slot = -1). |

## What happens in one step (`run_step`)

1. `prepare_batch` asks the block manager for slots. It's **all-or-nothing**: if the step doesn't fit, it raises `OutOfBlocks` and changes nothing.
2. Each layer **writes** the new K/V into the pool at `slot_mapping`.
3. Each layer **gathers** every token of each request via `gather_slots`.
4. The attention **mask** makes sure each request only sees **its own** tokens, and only earlier ones.

**Prefill (a new prompt) and decode (1 token) can share the same step.** That's what continuous batching in F3 needs.

## Demo results (`.venv/Scripts/python -m bench.f2_demo`, RTX 4050 laptop)

| | Result |
|---|---|
| KV cost per token | **12 KB** (24 layers × 2 KV heads × 64 dims × 2 bytes × K+V) |
| Peak blocks: paged vs reserve-max-length | **31 vs 60** → 48% saved |
| 10 prompts: one at a time vs batched | 48.2 s vs 7.7 s → **6.3× faster** |
| Tiny pool (16 blocks) | `OutOfBlocks` raised cleanly, nothing leaked |

⚠️ **Honest note:** absolute speed is still slow. One decode step takes about 80–120 ms, and almost all of that is **Python and kernel-launch overhead**, not GPU math. Even a 1-token forward without the cache takes about 80 ms. That's exactly what **F4 (CUDA graphs)** fixes. Batching hides the overhead by sharing it across requests, which is why batching gives 6.3×.

## Tests (17 total, all passing)

| Test file | Checks |
|---|---|
| `test_block_manager.py` | Blocks allocated on demand, slot math, no block shared, freeing and reuse, all-or-nothing failure |
| `test_paged_attention.py` | Paged greedy matches no-cache recompute; **10 prompts together match each one alone**; prefill and decode mixed in one step; reused blocks carry no stale data; a full pool raises an error |
| `test_qwen2_matches_hf.py` | F1 tests, still passing on the new paged path |

## ✅ Verify kit (about 15 min)

**1. Run the tests and the demo**
```
.venv/Scripts/python -m pytest tests/ -v
.venv/Scripts/python -m bench.f2_demo
```

**2. Break it.** In `mini_vllm/memory/block_manager.py`, inside `slot()`, change
`return block * self.block_size + token_index % self.block_size`
to
`return token_index`, so every request writes to the same rows.

🔮 **Predict:** which tests fail? Will a **single** prompt still work? Then run them, and undo the change.

**3. Quiz** (answers below)
1. Why is the pool allocated once at startup instead of growing?
2. A request has 33 tokens and `block_size` is 16. How many blocks, and how many slots are wasted?
3. Why must a padded row in the attention mask see at least one key?
4. Why do 10 prompts batched run 6× faster when the GPU does 10× the math?

<details><summary>Answers</summary>

1. No copying every step, and a hard, predictable memory cap that we can use on purpose to create memory pressure.
2. 3 blocks (16 + 16 + 1), so 15 slots are wasted. Waste is at most one partly filled block per request.
3. If every key is masked, softmax divides 0 by 0 and gives NaN.
4. Each step is dominated by fixed overhead (Python and kernel launches), not math. Batching pays that overhead once for 10 requests.

</details>

## What's next (F3)

- An **engine loop** in a background thread: requests join and leave at every step (continuous batching).
- A **scheduler** that handles `OutOfBlocks` by making new requests **wait**, or by **pausing** running ones.
- The FastAPI server is back, now running on the new engine.
