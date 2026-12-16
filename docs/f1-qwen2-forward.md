# F1: our own Qwen2 forward pass

> **TL;DR:** we no longer let HuggingFace *run* the model. We load its weights, but the math is in `mini_vllm/model/qwen2.py`, about 250 lines. Tests prove our output matches HF's, with a max logit difference of about **0.00005**.

## Why we did this

- HF stores the KV cache in **its own format**. F2 needs a **paged** cache (fixed-size blocks), so we have to own the code that reads and writes the cache.
- Interview gold: *"I implemented the transformer forward pass myself and verified it against HF."*

## What one forward pass does (top to bottom)

| Step | Code | Plain meaning |
|---|---|---|
| 1. Embed | `embed_tokens` | Token id → a vector of 896 numbers |
| 2. ×24 layers | `DecoderLayer` | Each layer = attention + MLP, each with a "skip connection" (`x = x + ...`) |
| 2a. Norm | `RMSNorm` | Rescale each vector so the numbers don't blow up |
| 2b. Attention | `Attention` | Each token looks at earlier tokens and mixes in what's relevant |
| 2c. MLP | `MLP` (SwiGLU) | A per-token "thinking" step: `down(silu(gate(x)) * up(x))` |
| 3. Final norm + `lm_head` | | Vector → a score for each of the 151,936 vocabulary tokens (the **logits**) |

## The 4 tricky details (likely interview questions)

1. **RoPE (rotary position embedding):** the model knows *where* a token is by **rotating** pairs of numbers in q and k by an angle that depends on the position. Because of this, the **positions must continue** after the cache: the first decode token is position `S_past`, not 0.
2. **GQA (grouped-query attention):** 14 query heads but only **2** key/value heads, so each KV head is shared by 7 query heads. Result: the KV cache is **7× smaller**. That's why Qwen2.5-0.5B needs only about 12 KB of cache per token.
3. **Causal mask:** a token may only see itself and earlier tokens. During decode (1 new token) it can see everything, so no mask is needed.
4. **Tied embeddings:** the input embedding matrix is reused as the output `lm_head`. That saves about 136M parameters.

## How we know it's correct (`tests/test_qwen2_matches_hf.py`)

| Test | What it checks |
|---|---|
| `test_prefill_logits_match` | Same prompt → our logits equal HF's within 0.001 |
| `test_greedy_generation_matches` | 40 greedy tokens, identical to HF token for token |
| `test_cached_decode_equals_full_recompute` | Using the KV cache gives the same answer as recomputing everything; that's the cache's whole promise |

Run them with: `.venv/Scripts/python -m pytest tests/ -v`

## 🐛 A bug we hit (good interview story)

The first time, the generation test **failed**: HF wrote different text from ours. The cause was *not* our model. HF's `generate()` quietly applies Qwen's default **repetition penalty (1.1)** from `generation_config.json`, even in greedy mode. A step-by-step comparison showed our logits matched HF to 0.00005, and that **the reference itself was wrong**. Lesson: **check your baseline before trusting a failing test.**

## What's still simple (fixed in later steps)

- `KVCache` is just a growing tensor per layer, and `torch.cat` copies it every step. → **F2: paged blocks**
- Batch must be one prompt, or prompts of equal length (no padding support). → **F2/F3**
- No CUDA graphs, so there's lots of Python overhead per step. → **F4**
