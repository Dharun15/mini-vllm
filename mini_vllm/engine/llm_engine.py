"""LLMEngine: ties model, KV pool, scheduler and runner together.

    engine = LLMEngine()
    outs = engine.generate(["Hello"], SamplingParams(max_tokens=32))

The core is step(): ask the scheduler what to run, run it, sample one token
per sequence, retire finished sequences. Requests join (prefill) and leave
(finish) between any two steps; that's continuous batching.
"""

import time

import torch
from transformers import AutoTokenizer

from mini_vllm.engine.model_runner import ModelRunner
from mini_vllm.engine.sampler import sample
from mini_vllm.engine.scheduler import Scheduler
from mini_vllm.engine.sequence import SamplingParams, Sequence, SequenceStatus
from mini_vllm.memory import BlockManager, KVPool
from mini_vllm.model import Qwen2ForCausalLM

DEFAULT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


class LLMEngine:
    def __init__(self, model_name: str = DEFAULT_MODEL, kv_cache_gb: float = 2.0,
                 block_size: int = 16, max_num_seqs: int = 64, max_model_len: int = 2048,
                 max_num_batched_tokens: int = 2048, use_cuda_graph: bool = True,
                 dtype=torch.bfloat16, chunked_prefill: bool = True):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = Qwen2ForCausalLM.from_pretrained(model_name, dtype=dtype)
        self.pool = KVPool.for_model(self.model, kv_cache_gb, block_size)
        self.manager = BlockManager(self.pool.num_blocks, block_size)
        self.scheduler = Scheduler(self.manager, max_num_seqs, max_num_batched_tokens,
                                   max_model_len, chunked=chunked_prefill)
        self.runner = ModelRunner(self.model, self.pool, self.manager, max_num_seqs,
                                  max_model_len, max_num_batched_tokens, use_cuda_graph,
                                  chunked=chunked_prefill)
        if not chunked_prefill:
            self.scheduler.prefill_shape = self.runner.prefill_shape
        self.eos_ids = {i for i in (self.tokenizer.eos_token_id,
                                    self.tokenizer.convert_tokens_to_ids("<|endoftext|>"),
                                    self.tokenizer.convert_tokens_to_ids("<|im_end|>"))
                        if isinstance(i, int)}
        self.max_model_len = max_model_len

    # ----- requests -------------------------------------------------------

    def encode(self, prompt) -> list:
        return prompt if isinstance(prompt, list) else self.tokenizer(prompt).input_ids

    def add_request(self, prompt, params: SamplingParams | None = None) -> Sequence:
        seq = Sequence(self.encode(prompt), params or SamplingParams())
        self.scheduler.add(seq)
        return seq

    def has_work(self) -> bool:
        return self.scheduler.has_work()

    # ----- one engine iteration ------------------------------------------

    @torch.no_grad()
    def step(self) -> list:
        """Run one step. Returns [(sequence, new_token_id)] for this step."""
        kind, seqs = self.scheduler.schedule()
        if not seqs:
            return []
        if kind == "mixed":
            logits, sampled = self.runner.step_flat(seqs)
            for seq, n in seqs:
                seq.num_computed_tokens += n
            seqs = sampled
            if not seqs:  # only mid-prompt chunks this step
                return []
        elif kind == "prefill":
            logits = self.runner.prefill(seqs)
        else:
            logits = self.runner.decode(seqs)

        token_ids = sample(logits, [s.params.temperature for s in seqs],
                           [s.params.top_p for s in seqs]).tolist()

        now = time.perf_counter()
        out = []
        for seq, tok in zip(seqs, token_ids):
            seq.output_token_ids.append(tok)
            if seq.first_token_time is None:
                seq.first_token_time = now
            reason = self._finish_reason(seq, tok)
            if reason:
                seq.status, seq.finish_reason, seq.finish_time = SequenceStatus.FINISHED, reason, now
                self.scheduler.finish(seq)
            out.append((seq, tok))
        return out

    def _finish_reason(self, seq: Sequence, tok: int):
        p = seq.params
        if not p.ignore_eos and (tok in self.eos_ids or tok in p.stop_token_ids):
            return "stop"
        if len(seq.output_token_ids) >= p.max_tokens or seq.num_tokens >= self.max_model_len:
            return "length"
        return None

    # ----- offline batch API ---------------------------------------------

    def generate(self, prompts, params: SamplingParams | None = None) -> list:
        seqs = [self.add_request(p, params) for p in prompts]
        while self.has_work():
            self.step()
        return seqs

    def decode_text(self, seq: Sequence) -> str:
        return self.tokenizer.decode(seq.output_token_ids, skip_special_tokens=True)
