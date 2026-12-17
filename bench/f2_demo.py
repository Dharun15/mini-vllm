"""F2 demo: 10 prompts share one capped KV pool and decode together.

Run:  .venv/Scripts/python -m bench.f2_demo

Shows:
  1. memory: blocks actually used vs. what reserving max length per
     request (the pre-paging approach) would need;
  2. speed: 10 prompts batched together vs. one after another;
  3. what happens when the pool is too small (OutOfBlocks).
"""

import time

import torch
from transformers import AutoTokenizer

from mini_vllm.memory import BlockManager, KVPool, OutOfBlocks
from mini_vllm.model import Qwen2ForCausalLM, run_step

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
MAX_NEW = 48
QUESTIONS = [
    "What is 2 + 2?",
    "Name a planet.",
    "Give me a word that rhymes with cat.",
    "What color is the sky on a clear day?",
    "Explain in one sentence what a GPU is.",
    "Write a haiku about memory.",
    "What is the capital of Japan?",
    "Summarize the plot of Romeo and Juliet in one sentence.",
    "Why do computers use binary? Answer briefly.",
    "List three fruits.",
]


def chat_ids(tok, q):
    msgs = [{"role": "user", "content": q}]
    text = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
    return tok(text).input_ids


def decode(model, pool, mgr, prompts, eos_ids):
    """Greedy-decode all prompts together; finished ones leave the batch."""
    logits = run_step(model, pool, mgr, list(enumerate(prompts)))
    outputs = {i: [] for i in range(len(prompts))}
    active = list(range(len(prompts)))
    peak_blocks = mgr.num_used_blocks
    for _ in range(MAX_NEW):
        next_ids = logits.argmax(-1).tolist()
        still = []
        for sid, t in zip(active, next_ids):
            if t in eos_ids:
                mgr.free(sid)  # finished: blocks go straight back to the pool
            else:
                outputs[sid].append(t)
                still.append((sid, t))
        if not still:
            break
        active = [sid for sid, _ in still]
        logits = run_step(model, pool, mgr, [(sid, [t]) for sid, t in still])
        peak_blocks = max(peak_blocks, mgr.num_used_blocks)
    for sid in active:
        mgr.free(sid)
    return outputs, peak_blocks


def main():
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = Qwen2ForCausalLM.from_pretrained(MODEL)  # bf16 on GPU
    eos_ids = {tok.eos_token_id, tok.convert_tokens_to_ids("<|endoftext|>")}
    prompts = [chat_ids(tok, q) for q in QUESTIONS]

    pool = KVPool.for_model(model, memory_gb=0.25, block_size=16)
    mgr = BlockManager(pool.num_blocks, pool.block_size)
    per_tok = KVPool.bytes_per_token(model.config.num_hidden_layers,
                                     model.config.num_key_value_heads,
                                     model.config.head_dim, torch.bfloat16)
    print(f"\nKV pool: {pool.memory_gb:.2f} GB = {pool.num_blocks} blocks x "
          f"{pool.block_size} tokens  ({per_tok / 1024:.0f} KB per token)\n")

    # warm-up so timings don't include CUDA start-up
    decode(model, pool, mgr, prompts[:1], eos_ids)

    torch.cuda.synchronize(); t0 = time.perf_counter()
    outputs, peak = decode(model, pool, mgr, prompts, eos_ids)
    torch.cuda.synchronize(); batched = time.perf_counter() - t0
    total_new = sum(len(o) for o in outputs.values())

    for i, q in enumerate(QUESTIONS):
        print(f"[{len(prompts[i]):>3} prompt tok] {q}\n    -> {tok.decode(outputs[i]).strip()!r}")

    # 1. memory
    max_len = max(len(p) for p in prompts) + MAX_NEW
    reserved = len(prompts) * -(-max_len // pool.block_size)
    print("\n--- memory ---")
    print(f"paged, peak blocks used            : {peak}")
    print(f"reserve-max-length-per-request     : {reserved}")
    print(f"saved                              : {100 * (1 - peak / reserved):.0f}%")

    # 2. speed
    torch.cuda.synchronize(); t0 = time.perf_counter()
    for p in prompts:
        decode(model, pool, mgr, [p], eos_ids)
    torch.cuda.synchronize(); sequential = time.perf_counter() - t0
    print("\n--- speed (same 10 prompts) ---")
    print(f"one at a time : {sequential:5.2f} s")
    print(f"batched       : {batched:5.2f} s  ({total_new / batched:.0f} tok/s)  "
          f"-> {sequential / batched:.1f}x faster")

    # 3. too-small pool
    tiny = KVPool.for_model(model, memory_gb=0.003, block_size=16)
    tiny_mgr = BlockManager(tiny.num_blocks, tiny.block_size)
    print(f"\n--- tiny pool: {tiny.num_blocks} blocks ---")
    try:
        decode(model, tiny, tiny_mgr, prompts, eos_ids)
    except OutOfBlocks as e:
        print(f"OutOfBlocks: {e}")
        print("(F3's scheduler will handle this by making requests wait or pausing them)")


if __name__ == "__main__":
    main()
