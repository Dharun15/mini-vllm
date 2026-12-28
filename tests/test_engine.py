"""F3/F4 engine tests: the full engine (scheduler, packed prefill, CUDA-graph
decode, preemption) must produce exactly what simple one-prompt-at-a-time
greedy decoding produces. fp32 so differences mean bugs, not rounding."""

import gc

import pytest
import torch

from mini_vllm.engine import LLMEngine, SamplingParams
from mini_vllm.model import greedy_generate

PROMPTS = [
    "The capital of France is",
    "def fibonacci(n):",
    "List three prime numbers:",
    "Write one sentence about GPUs and why they are fast at matrix math.",
    "Hi",
]
MAX_NEW = 24


def make_engine(**kw):
    return LLMEngine(dtype=torch.float32, max_num_seqs=8, max_model_len=256, **kw)


def reference(engine):
    """One prompt at a time, F2's paged path (already checked against HF)."""
    out = []
    for p in PROMPTS:
        ids = torch.tensor([engine.encode(p)], device="cuda")
        out.append(greedy_generate(engine.model, ids, MAX_NEW)[0].tolist())
    return out


def cleanup(engine):
    del engine
    gc.collect()
    torch.cuda.empty_cache()


@pytest.mark.parametrize("chunked", [True, False])
@pytest.mark.parametrize("cuda_graph", [True, False])
def test_engine_matches_reference(cuda_graph, chunked):
    engine = make_engine(kv_cache_gb=0.2, use_cuda_graph=cuda_graph, chunked_prefill=chunked)
    expected = reference(engine)
    seqs = engine.generate(PROMPTS, SamplingParams(max_tokens=MAX_NEW, ignore_eos=True))
    for s, exp in zip(seqs, expected):
        assert s.output_token_ids == exp, engine.decode_text(s)
    cleanup(engine)


@pytest.mark.parametrize("async_scheduling", [True, False])
def test_tiny_chunks_match_reference(async_scheduling):
    """A 5-token budget cuts every prompt into many chunks, spread over many
    steps and mixed with other requests' decodes. Outputs must not change."""
    engine = make_engine(kv_cache_gb=0.2, max_num_batched_tokens=5,
                         async_scheduling=async_scheduling)
    expected = reference(engine)
    seqs = engine.generate(PROMPTS, SamplingParams(max_tokens=MAX_NEW, ignore_eos=True))
    for s, exp in zip(seqs, expected):
        assert s.output_token_ids == exp
    cleanup(engine)


@pytest.mark.parametrize("chunked", [True, False])
def test_preemption_keeps_outputs_correct(chunked):
    """A KV cache too small for all prompts at once forces the scheduler to
    preempt (free + later recompute) requests. Outputs must not change."""
    engine = make_engine(kv_cache_gb=0.0025, block_size=4,  # ~26 blocks of 4 tokens
                         chunked_prefill=chunked)
    expected = reference(engine)
    seqs = engine.generate(PROMPTS, SamplingParams(max_tokens=MAX_NEW, ignore_eos=True))
    assert engine.scheduler.num_preemptions > 0, "test should force preemption"
    for s, exp in zip(seqs, expected):
        assert s.output_token_ids == exp
    assert engine.manager.num_free_blocks == engine.manager.num_blocks  # no leaks
    cleanup(engine)


def test_stops_at_eos_and_max_tokens():
    engine = make_engine(kv_cache_gb=0.1)
    # Chat format, so the instruct model ends its answer with <|im_end|>.
    chat = engine.tokenizer.apply_chat_template(
        [{"role": "user", "content": "Say hi."}], add_generation_prompt=True, tokenize=False)
    s1 = engine.generate([chat], SamplingParams(max_tokens=200))[0]
    s3 = engine.generate(["Count: 1, 2, 3,"], SamplingParams(max_tokens=5))[0]
    assert s1.finish_reason == "stop" and s1.output_token_ids[-1] in engine.eos_ids
    assert s3.finish_reason == "length" and len(s3.output_token_ids) == 5
    # EOS is seen one step late in async mode; the extra token must be dropped.
    s4 = engine.generate([chat, "Count: 1, 2, 3,"], SamplingParams(max_tokens=200))[0]
    assert s4.output_token_ids == s1.output_token_ids
    cleanup(engine)
