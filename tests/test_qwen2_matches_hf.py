"""F1 correctness: our Qwen2 forward pass must reproduce HuggingFace's.

Run:  .venv/Scripts/python -m pytest tests/test_qwen2_matches_hf.py -v
Uses float32 so differences reflect bugs, not bf16 rounding.
"""

import pytest
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from mini_vllm.memory import BlockManager, KVPool
from mini_vllm.model import Qwen2ForCausalLM, greedy_generate, run_step

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
PROMPTS = [
    "The capital of France is",
    "def fibonacci(n):",
    "Explain what a KV cache is in one sentence.",
]


@pytest.fixture(scope="module")
def models():
    tok = AutoTokenizer.from_pretrained(MODEL)
    ours = Qwen2ForCausalLM.from_pretrained(MODEL, device=DEVICE, dtype=torch.float32)
    hf = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float32).to(DEVICE).eval()
    yield tok, ours, hf
    del ours, hf
    torch.cuda.empty_cache()


def encode(tok, text):
    return tok(text, return_tensors="pt").input_ids.to(DEVICE)


@pytest.mark.parametrize("prompt", PROMPTS)
def test_prefill_logits_match(models, prompt):
    tok, ours, hf = models
    ids = encode(tok, prompt)
    with torch.no_grad():
        ref = hf(ids).logits
    got = ours(ids)
    max_diff = (got - ref).abs().max().item()
    assert max_diff < 1e-3, f"max logit diff {max_diff}"


@pytest.mark.parametrize("prompt", PROMPTS)
def test_greedy_generation_matches(models, prompt):
    tok, ours, hf = models
    ids = encode(tok, prompt)
    n = 40
    # Reference: plain greedy loop over HF's model, re-running the full
    # sequence each step (no cache). We avoid hf.generate() because it merges
    # Qwen's generation_config.json defaults back in (repetition_penalty=1.1),
    # so it isn't pure greedy decoding.
    seq = ids
    with torch.no_grad():
        for _ in range(n):
            next_id = hf(seq).logits[:, -1].argmax(-1, keepdim=True)
            seq = torch.cat([seq, next_id], dim=1)
    ref = seq[:, ids.shape[1]:]
    got = greedy_generate(ours, ids, n)
    assert got.tolist() == ref.tolist(), (
        f"\nours: {tok.decode(got[0])!r}\nhf:   {tok.decode(ref[0])!r}"
    )


def test_cached_decode_equals_full_recompute(models):
    """Decoding with the paged KV cache must give the same logits as
    re-running the whole sequence from scratch: that's the cache's promise."""
    tok, ours, _ = models
    ids = encode(tok, PROMPTS[0])[0].tolist()
    pool = KVPool.for_model(ours, memory_gb=0.05, block_size=4)
    manager = BlockManager(pool.num_blocks, pool.block_size)
    run_step(ours, pool, manager, [(0, ids[:-1])])
    cached = run_step(ours, pool, manager, [(0, ids[-1:])])[0]
    full = ours(torch.tensor([ids], device=DEVICE))[0, -1]
    assert (cached - full).abs().max().item() < 1e-3
