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

With chunked=True (the default in LLMEngine) the policy becomes vLLM's
chunked prefill: every step is ONE mixed batch under a token budget.
  1. Every running request gets its next tokens, oldest first: 1 token if
     it is decoding, the next prompt chunk if it is still prefilling.
  2. Leftover budget admits waiting requests (their first prompt chunk).
Requests that are generating never stall behind a big prefill, and a long
prompt can't hog a step: it is cut into chunks that fit the budget.
"""

from collections import deque

from mini_vllm.engine.sequence import Sequence, SequenceStatus
from mini_vllm.memory import BlockManager


class Scheduler:
    def __init__(self, manager: BlockManager, max_num_seqs: int,
                 max_num_batched_tokens: int, max_model_len: int, chunked: bool = False):
        self.manager = manager
        self.chunked = chunked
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
        if not self.chunked and n > self.max_num_batched_tokens:
            raise ValueError(f"prompt ({n}) exceeds max_num_batched_tokens")
        self.waiting.append(seq)

    def has_work(self) -> bool:
        return bool(self.waiting or self.running)

    def _blocks_for(self, num_tokens: int) -> int:
        return -(-num_tokens // self.manager.block_size)

    def schedule(self):
        """Returns ("prefill" | "decode", [sequences]) or (None, []).
        Chunked mode: ("mixed", [(sequence, num_tokens_to_feed)])."""
        if self.chunked:
            return self._schedule_chunked()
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

    def _schedule_chunked(self):
        budget = self.max_num_batched_tokens
        bs = self.manager.block_size
        batch, used = [], 0  # used = blocks promised to this step

        def fits(seq, n):
            """Largest m <= n new tokens of seq whose blocks are free."""
            free = self.manager.num_free_blocks - used
            stored = self.manager.num_tokens(seq.seq_id)
            room = (len(self.manager.block_table(seq.seq_id)) + free) * bs - stored
            return max(0, min(n, room))

        # 1. Running requests, oldest first.
        i, blocked = 0, False
        while i < len(self.running) and budget > 0:
            seq = self.running[i]
            if self._done(seq):  # hit max_tokens; waiting for its last read-back
                i += 1
                continue
            want = min(seq.num_tokens - seq.num_computed_tokens, budget)
            n = fits(seq, want)
            if want == 1 and n == 0:
                # A decode can't fit: free the newest request (maybe this one).
                victim = self.running.pop()
                self._preempt(victim)
                if victim is seq:
                    break
                continue
            if n > 0:
                used += self.manager.blocks_needed(seq.seq_id, n)
                batch.append((seq, n))
                budget -= n
            else:
                blocked = True
            i += 1

        # 2. Admit waiting requests with what's left. Keep one block per
        #    running request in reserve so next step's decodes still fit.
        while self.waiting and budget > 0 and len(self.running) < self.max_num_seqs:
            seq = self.waiting[0]
            reserve = len(self.running)
            free = self.manager.num_free_blocks - used - reserve
            n = min(seq.num_tokens, budget, max(0, free) * bs)
            if n == 0:
                break
            self.waiting.popleft()
            seq.status = SequenceStatus.RUNNING
            self.running.append(seq)
            used += self._blocks_for(n)
            batch.append((seq, n))
            budget -= n
        if not batch and blocked and len(self.running) > 1:
            # Only half-prefilled requests, none with room: free the newest.
            self._preempt(self.running.pop())
            return self._schedule_chunked()
        return ("mixed", batch) if batch else (None, [])

    def _done(self, seq: Sequence) -> bool:
        return (len(seq.output_token_ids) >= seq.params.max_tokens
                or seq.num_tokens >= self.max_model_len)

    def _preempt(self, seq: Sequence):
        seq.num_computed_tokens = 0  # its cache is dropped; recompute later
        self.manager.free(seq.seq_id)
        seq.status = SequenceStatus.WAITING
        seq.num_preemptions += 1
        self.num_preemptions += 1
        self.waiting.appendleft(seq)

    def finish(self, seq: Sequence):
        self.manager.free(seq.seq_id)
        if seq in self.running:
            self.running.remove(seq)
        else:  # async: preempted after its last token was already sampled
            self.waiting.remove(seq)
