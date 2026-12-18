"""Scheduler: decides, every step, which requests run.

Policy (first-come-first-served, prefill first, like vLLM's original
scheduler):
  1. If requests are waiting and there's room (batch slots + KV blocks),
     admit them in arrival order and run a PREFILL step for them.
  2. Otherwise run a DECODE step: every running request gets 1 new token.
     If KV blocks run out mid-decode, PREEMPT the newest running request:
     free its blocks and put it back at the front of the queue. It is
     recomputed (re-prefilled with prompt + tokens so far) when space frees.

Prefill and decode steps are kept separate so that decode steps always
have the same shape and can be replayed as CUDA graphs (model_runner.py).
"""

from collections import deque

from mini_vllm.engine.sequence import Sequence, SequenceStatus
from mini_vllm.memory import BlockManager


class Scheduler:
    def __init__(self, manager: BlockManager, max_num_seqs: int,
                 max_num_batched_tokens: int, max_model_len: int):
        self.manager = manager
        self.max_num_seqs = max_num_seqs
        self.max_num_batched_tokens = max_num_batched_tokens
        self.max_model_len = max_model_len
        # Optional: runner.prefill_shape(num_seqs, max_len) -> shape | None.
        # Lets the scheduler only build prefill batches that fit a graph.
        self.prefill_shape = None
        self.waiting: deque[Sequence] = deque()
        self.running: list[Sequence] = []
        self.num_preemptions = 0

    def add(self, seq: Sequence):
        n = len(seq.prompt_token_ids)
        if n == 0:
            raise ValueError("empty prompt")
        if n + seq.params.max_tokens > self.max_model_len:
            raise ValueError(f"prompt ({n}) + max_tokens ({seq.params.max_tokens}) "
                             f"exceeds max_model_len ({self.max_model_len})")
        if self._blocks_for(n + seq.params.max_tokens) > self.manager.num_blocks:
            raise ValueError("request can never fit in the KV cache; raise kv_cache_gb")
        if n > self.max_num_batched_tokens:
            raise ValueError(f"prompt ({n}) exceeds max_num_batched_tokens")
        self.waiting.append(seq)

    def has_work(self) -> bool:
        return bool(self.waiting or self.running)

    def _blocks_for(self, num_tokens: int) -> int:
        return -(-num_tokens // self.manager.block_size)

    def schedule(self):
        """Returns ("prefill" | "decode", [sequences]) or (None, [])."""
        # 1. Admit waiting requests (prefill).
        batch, tokens, blocks = [], 0, 0
        # Keep one block per running request in reserve for its next decode.
        free = self.manager.num_free_blocks - len(self.running)
        while self.waiting and len(self.running) + len(batch) < self.max_num_seqs:
            seq = self.waiting[0]
            n = seq.num_tokens  # prompt + any tokens generated before preemption
            need = self._blocks_for(n)
            if batch and tokens + n > self.max_num_batched_tokens:
                break
            if batch and self.prefill_shape is not None and self.prefill_shape(
                    len(batch) + 1, max(n, max(s.num_tokens for s in batch))) is None:
                break
            if blocks + need > free:
                break
            self.waiting.popleft()
            batch.append(seq)
            tokens += n
            blocks += need
        if batch:
            for seq in batch:
                seq.status = SequenceStatus.RUNNING
            self.running.extend(batch)
            return "prefill", batch

        if not self.running:
            return None, []

        # 2. Decode. Make sure every running request can store 1 more token.
        while True:
            need = sum(self.manager.blocks_needed(s.seq_id, 1) for s in self.running)
            if need <= self.manager.num_free_blocks:
                break
            self._preempt(self.running.pop())  # newest first
        return "decode", list(self.running)

    def _preempt(self, seq: Sequence):
        self.manager.free(seq.seq_id)
        seq.status = SequenceStatus.WAITING
        seq.num_preemptions += 1
        self.num_preemptions += 1
        self.waiting.appendleft(seq)

    def finish(self, seq: Sequence):
        self.manager.free(seq.seq_id)
        self.running.remove(seq)
