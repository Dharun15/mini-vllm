"""Runs the model for a scheduled step. Decode steps replay CUDA graphs.

Why CUDA graphs: for a 0.5B model the GPU math of one decode step takes
~5-8 ms, but launching its ~400 small kernels from Python costs far more.
A CUDA graph records the whole step once; replaying it is a single launch.

A graph only works for the exact shapes it was recorded with, so we record
one per (batch-size bucket, context-length bucket) and pad each real batch
up to the nearest bucket. Padding rows point at the pool's scratch block.
"""

import torch

from mini_vllm.memory import BlockManager, KVPool
from mini_vllm.model.batch import run_step
from mini_vllm.model.qwen2 import build_decode_context, build_prefill_context


def _buckets(limit, candidates):
    out = sorted({c for c in candidates if c < limit} | {limit})
    return out


class ModelRunner:
    def __init__(self, model, pool: KVPool, manager: BlockManager,
                 max_num_seqs: int, max_model_len: int, max_num_batched_tokens: int = 4096,
                 use_cuda_graph: bool = True):
        self.model = model
        self.pool = pool
        self.manager = manager
        self.device = pool.k.device
        bs = pool.block_size
        self.max_blocks = -(-max_model_len // bs)
        self.batch_buckets = _buckets(max_num_seqs, [1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128])
        # Context-length buckets every 256 tokens: a 560-token context pays for
        # 768 slots of attention, not 1024.
        self.block_buckets = _buckets(self.max_blocks, [t // bs for t in range(256, 8193, 256)])

        maxB = self.batch_buckets[-1]
        self.input_ids = torch.zeros(maxB, 1, dtype=torch.long, device=self.device)
        self.positions = torch.zeros(maxB, 1, dtype=torch.long, device=self.device)
        self.block_tables = torch.full((maxB, self.max_blocks), pool.scratch_block,
                                       dtype=torch.long, device=self.device)
        self.seq_lens = torch.ones(maxB, dtype=torch.long, device=self.device)

        # Packed-prefill buffers: up to maxN prompt tokens in one row.
        self.token_buckets = _buckets(max_num_batched_tokens, [64, 128, 256, 512, 1024, 2048, 4096])
        maxN = self.token_buckets[-1]
        self.p_ids = torch.zeros(1, maxN, dtype=torch.long, device=self.device)
        self.p_pos = torch.zeros(1, maxN, dtype=torch.long, device=self.device)
        self.p_seq_idx = torch.full((maxN,), -1, dtype=torch.long, device=self.device)
        self.p_slots = torch.zeros(maxN, dtype=torch.long, device=self.device)
        self.p_last = torch.zeros(max_num_seqs, dtype=torch.long, device=self.device)
        self.prefill_graphs = {}
        self.graphs = {}
        if use_cuda_graph:
            self.capture()

    # ----- prefill (eager: shapes vary too much to graph) -----------------

    def _forward_prefill(self, N):
        ctx = build_prefill_context(self.pool, self.p_slots[:N], self.p_seq_idx[:N],
                                    self.p_pos[0, :N])
        return self.model(self.p_ids[:, :N], positions=self.p_pos[:, :N], ctx=ctx,
                          logits_index=self.p_last)

    @torch.no_grad()
    def prefill(self, seqs):
        """All prompts packed into one row (no padding between them), padded
        at the end up to a token bucket, then one graph replay."""
        total = sum(s.num_tokens for s in seqs)
        if total > self.token_buckets[-1]:
            items = [(s.seq_id, s.all_token_ids) for s in seqs]
            return run_step(self.model, self.pool, self.manager, items)
        N = next(n for n in self.token_buckets if n >= total)

        bs, scratch = self.pool.block_size, self.pool.scratch_block
        ids, pos, seq_idx, slots, last = [], [], [], [], []
        for i, s in enumerate(seqs):
            toks = s.all_token_ids
            slots += self.manager.append(s.seq_id, len(toks))
            ids += toks
            pos += range(len(toks))
            seq_idx += [i] * len(toks)
            last.append(len(ids) - 1)
        pad = N - total
        ids += [0] * pad
        pos += [0] * pad
        seq_idx += [-1] * pad
        slots += [scratch * bs + j % bs for j in range(pad)]
        last += [0] * (self.p_last.shape[0] - len(last))

        self.p_ids[0, :N].copy_(torch.tensor(ids), non_blocking=True)
        self.p_pos[0, :N].copy_(torch.tensor(pos), non_blocking=True)
        self.p_seq_idx[:N].copy_(torch.tensor(seq_idx), non_blocking=True)
        self.p_slots[:N].copy_(torch.tensor(slots), non_blocking=True)
        self.p_last.copy_(torch.tensor(last), non_blocking=True)

        if N in self.prefill_graphs:
            graph, out = self.prefill_graphs[N]
            graph.replay()
            return out[: len(seqs)]
        return self._forward_prefill(N)[: len(seqs)]

    # ----- decode ---------------------------------------------------------

    def _forward_decode(self, B, NB):
        ctx = build_decode_context(self.pool, self.block_tables[:B, :NB], self.seq_lens[:B])
        return self.model(self.input_ids[:B], positions=self.positions[:B], ctx=ctx)[:, 0]

    @torch.no_grad()
    def capture(self):
        pool_handle = torch.cuda.graph_pool_handle()
        # Warm up (lazy CUDA/cuBLAS init must not happen during capture).
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        # Run every shape once first: lazy CUDA/cuBLAS init and torch.compile
        # (re)compilation must not happen while a graph is being recorded.
        with torch.cuda.stream(stream):
            for N in self.token_buckets:
                self._forward_prefill(N)
            for NB in self.block_buckets:
                for B in self.batch_buckets:
                    self._forward_decode(B, NB)
        torch.cuda.current_stream().wait_stream(stream)

        # Largest first so smaller graphs reuse its memory pool.
        for N in reversed(self.token_buckets):
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=pool_handle):
                out = self._forward_prefill(N)
            self.prefill_graphs[N] = (g, out)
        for NB in reversed(self.block_buckets):
            for B in reversed(self.batch_buckets):
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, pool=pool_handle):
                    out = self._forward_decode(B, NB)
                self.graphs[(B, NB)] = (g, out)
        torch.cuda.synchronize()

    @torch.no_grad()
    def decode(self, seqs):
        n = len(seqs)
        tables = []
        for s in seqs:
            self.manager.append(s.seq_id, 1)  # scheduler made sure this fits
            tables.append(self.manager.block_table(s.seq_id))
        B = next(b for b in self.batch_buckets if b >= n)
        NB = next(b for b in self.block_buckets if b >= max(len(t) for t in tables))

        scratch = self.pool.scratch_block
        bt = torch.full((B, NB), scratch, dtype=torch.long)
        ids = torch.zeros(B, 1, dtype=torch.long)
        lens = torch.ones(B, dtype=torch.long)
        for i, (s, t) in enumerate(zip(seqs, tables)):
            bt[i, : len(t)] = torch.tensor(t)
            ids[i, 0] = s.output_token_ids[-1]
            lens[i] = s.num_tokens  # includes the token being fed now
        self.block_tables[:B, :NB].copy_(bt, non_blocking=True)
        self.input_ids[:B].copy_(ids, non_blocking=True)
        self.seq_lens[:B].copy_(lens, non_blocking=True)
        self.positions[:B, 0].copy_(lens - 1, non_blocking=True)

        if (B, NB) in self.graphs:
            graph, out = self.graphs[(B, NB)]
            graph.replay()
            return out[:n]
        return self._forward_decode(B, NB)[:n]
