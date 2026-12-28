"""F2 GPU tests: the paged cache must not change any answer.

Strategy: "alone vs together". A prompt decoded by itself must produce the
same logits as when it shares a batch (and a memory pool) with other
prompts of different lengths. Any bug in slots, masks or padding shows up
as a mismatch.
"""

import pytest
import torch
from transformers import AutoTokenizer

from mini_vllm.memory import BlockManager, KVPool, OutOfBlocks
from mini_vllm.model import Qwen2ForCausalLM, greedy_generate, run_step

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
PROMPTS = [
    "Hi",
    "The capital of France is",
    "def fibonacci(n):\n    ",
    "Write a haiku about GPUs.",
    "List three prime numbers:",
    "In one sentence, what is paged attention and why does it help memory usage?",
    "1, 2, 3, 4,",
    "Translate to French: good morning",
    "The quick brown fox",
    "Q: What is 12 * 12?\nA:",
]
TOL = 2e-3


@pytest.fixture(scope="module")
def setup():
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = Qwen2ForCausalLM.from_pretrained(MODEL, device=DEVICE, dtype=torch.float32)
    ids = [tok(p).input_ids for p in PROMPTS]
    yield model, ids
    del model
    torch.cuda.empty_cache()


def fresh_pool(model, num_blocks=None, block_size=4):
    cfg = model.config
    if num_blocks is None:
        pool = KVPool.for_model(model, memory_gb=0.2, block_size=block_size)
    else:
        pool = KVPool(cfg.num_hidden_layers, cfg.num_key_value_heads, cfg.head_dim,
                      num_blocks, block_size, dtype=torch.float32, device=DEVICE)
    return pool, BlockManager(pool.num_blocks, block_size)


def decode_alone(model, ids, steps):
    """Greedy tokens and per-step logits for one prompt on its own."""
    pool, mgr = fresh_pool(model)
    logits = run_step(model, pool, mgr, [(0, ids)])[0]
    toks, all_logits = [], [logits]
    for _ in range(steps):
        t = logits.argmax().item()
        toks.append(t)
        logits = run_step(model, pool, mgr, [(0, [t])])[0]
        all_logits.append(logits)
    return toks, all_logits


def test_paged_greedy_matches_no_cache_recompute(setup):
    """Paged decoding == re-running the full sequence every step (no cache),
    which F1 already proved matches HuggingFace."""
    model, ids = setup
    prompt = ids[1]
    got = greedy_generate(model, torch.tensor([prompt], device=DEVICE), 20, block_size=4)[0].tolist()
    seq = list(prompt)
    for _ in range(20):
        seq.append(model(torch.tensor([seq], device=DEVICE))[0, -1].argmax().item())
    assert got == seq[len(prompt):]


def test_ten_prompts_together_match_alone(setup):
    """10 prompts of different lengths share one pool and one batch.
    Teacher-forced: each row is fed the tokens it chose when run alone, so
    we compare logits directly with no risk of near-tie token flips."""
    model, ids = setup
    steps = 15
    alone = [decode_alone(model, p, steps) for p in ids]

    pool, mgr = fresh_pool(model)
    logits = run_step(model, pool, mgr, list(enumerate(ids)))
    for step in range(steps + 1):
        for b in range(len(ids)):
            diff = (logits[b] - alone[b][1][step]).abs().max().item()
            assert diff < TOL, f"prompt {b} step {step}: diff {diff}"
        if step < steps:
            logits = run_step(model, pool, mgr,
                              [(b, [alone[b][0][step]]) for b in range(len(ids))])


def test_mixed_prefill_and_decode_in_one_step(setup):
    """A new prompt (prefill) joins while another sequence is decoding;
    this is what continuous batching will do every step in F3."""
    model, ids = setup
    toks_a, logits_a = decode_alone(model, ids[0], 3)
    _, logits_b = decode_alone(model, ids[5], 0)

    pool, mgr = fresh_pool(model)
    run_step(model, pool, mgr, [(0, ids[0])])
    out = run_step(model, pool, mgr, [(0, [toks_a[0]]), (1, ids[5])])
    assert (out[0] - logits_a[1]).abs().max().item() < TOL
    assert (out[1] - logits_b[0]).abs().max().item() < TOL


def test_freed_blocks_reused_without_stale_data(setup):
    """After a sequence is freed, a new one reusing its blocks must not
    see leftover keys/values."""
    model, ids = setup
    _, expected = decode_alone(model, ids[3], 0)
    pool, mgr = fresh_pool(model, num_blocks=8, block_size=4)
    run_step(model, pool, mgr, [(0, ids[5])])  # fill blocks with other data
    mgr.free(0)
    got = run_step(model, pool, mgr, [(1, ids[3])])[0]
    assert (got - expected[0]).abs().max().item() < TOL


def test_out_of_blocks_when_pool_is_full(setup):
    model, ids = setup
    pool, mgr = fresh_pool(model, num_blocks=2, block_size=4)  # room for 8 tokens
    with pytest.raises(OutOfBlocks):
        run_step(model, pool, mgr, [(0, ids[5])])  # prompt is longer than 8
    assert mgr.num_free_blocks == 2  # nothing leaked
