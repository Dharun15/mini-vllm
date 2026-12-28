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
from mini_vllm.model.qwen2 import FlatContext, PrefillContext, build_decode_context


def _buckets(limit, candidates):
    out = sorted({c for c in candidates if c < limit} | {limit})
    return out


class ModelRunner:
    def __init__(self, model, pool: KVPool, manager: BlockManager,
                 max_num_seqs: int, max_model_len: int, max_num_batched_tokens: int = 4096,
                 use_cuda_graph: bool = True, chunked: bool = False):
        self.model = model
        self.chunked = chunked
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

        # Prefill graphs: padded batches of B prompts x T tokens, both powers
        # of two, with B*T <= max_num_batched_tokens.
        self.max_num_batched_tokens = max_num_batched_tokens
        self.prefill_rows = _buckets(max_num_seqs, [1, 2, 4, 8, 16, 32, 64, 128])
        self.prefill_lens = _buckets(max_model_len, [32, 64, 128, 256, 512, 1024, 2048, 4096, 8192])
        self.prefill_shapes = [(b, t) for t in self.prefill_lens for b in self.prefill_rows
                               if b * t <= max_num_batched_tokens]
        maxN = max_num_batched_tokens
        self.p_ids = torch.zeros(maxN, dtype=torch.long, device=self.device)
        self.p_pos = torch.zeros(maxN, dtype=torch.long, device=self.device)
        self.p_slots = torch.zeros(maxN, dtype=torch.long, device=self.device)
        self.p_last = torch.zeros(max_num_seqs, dtype=torch.long, device=self.device)
        self.prefill_graphs = {}
        self.graphs = {}

        # Chunked prefill: one graph per total-token bucket N. The kernel only
        # walks as many blocks as each token needs, so the block-table width
        # (max_blocks) costs nothing and needs no bucket of its own.
        self.flat_buckets = _buckets(max_num_batched_tokens,
                                     [1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384,
                                      512, 768, 1024, 1536, 2048, 3072, 4096, 6144, 8192])
        self.max_rows = max_num_seqs
        self.pad_row = max_num_seqs  # all-scratch block-table row for padding tokens
        self.f_ids = torch.zeros(maxN, dtype=torch.long, device=self.device)
        self.f_pos = torch.zeros(maxN, dtype=torch.long, device=self.device)
        self.f_slots = torch.zeros(maxN, dtype=torch.long, device=self.device)
        self.f_rows = torch.full((maxN,), self.pad_row, dtype=torch.long, device=self.device)
        self.f_ctx = torch.ones(maxN, dtype=torch.long, device=self.device)
        self.f_tables = torch.full((max_num_seqs + 1, self.max_blocks), pool.scratch_block,
                                   dtype=torch.long, device=self.device)
        self.f_logits = torch.zeros(max_num_seqs, dtype=torch.long, device=self.device)
        self.flat_graphs = {}
        if use_cuda_graph and chunked:
            self.capture_flat()
        elif use_cuda_graph:
            self.capture()

    # ----- prefill --------------------------------------------------------

    def prefill_shape(self, num_seqs: int, max_len: int):
        """Smallest captured (B, T) that holds num_seqs prompts of up to
        max_len tokens, or None. The scheduler uses this to size batches."""
        T = next((t for t in self.prefill_lens if t >= max_len), None)
        B = next((b for b in self.prefill_rows if b >= num_seqs), None)
        if T is None or B is None or B * T > self.max_num_batched_tokens:
            return None
        return B, T

    def _forward_prefill(self, B, T):
        n = B * T
        ctx = PrefillContext(self.pool, self.p_slots[:n].view(B, T))
        return self.model(self.p_ids[:n].view(B, T), positions=self.p_pos[:n].view(B, T),
                          ctx=ctx, logits_index=self.p_last)

    @torch.no_grad()
    def prefill(self, seqs):
        """One prompt per row, padded to a captured (B, T) shape, one replay."""
        shape = self.prefill_shape(len(seqs), max(s.num_tokens for s in seqs))
        if shape is None:  # too big for any graph: slower eager path
            items = [(s.seq_id, s.all_token_ids) for s in seqs]
            return run_step(self.model, self.pool, self.manager, items)
        B, T = shape

        bs, scratch = self.pool.block_size, self.pool.scratch_block
        ids = torch.zeros(B, T, dtype=torch.long)
        slots = (scratch * bs + torch.arange(T) % bs).repeat(B, 1)  # padding -> scratch
        last = torch.zeros(self.p_last.shape[0], dtype=torch.long)
        for i, s in enumerate(seqs):
            toks = s.all_token_ids
            n = len(toks)
            ids[i, :n] = torch.tensor(toks)
            slots[i, :n] = torch.tensor(self.manager.append(s.seq_id, n))
            last[i] = i * T + n - 1
        pos = torch.arange(T).repeat(B, 1)

        n = B * T
        self.p_ids[:n].copy_(ids.view(-1), non_blocking=True)
        self.p_pos[:n].copy_(pos.view(-1), non_blocking=True)
        self.p_slots[:n].copy_(slots.view(-1), non_blocking=True)
        self.p_last.copy_(last, non_blocking=True)

        if (B, T) in self.prefill_graphs:
            graph, out = self.prefill_graphs[(B, T)]
            graph.replay()
            return out[: len(seqs)]
        return self._forward_prefill(B, T)[: len(seqs)]

    # ----- chunked prefill: one mixed batch per step ----------------------

    def _forward_flat(self, N):
        ctx = FlatContext(self.pool, self.f_slots[:N], self.f_tables, self.f_rows[:N],
                          self.f_ctx[:N])
        L = min(N, self.max_rows)
        return self.model(self.f_ids[:N].view(1, N), positions=self.f_pos[:N].view(1, N),
                          ctx=ctx, logits_index=self.f_logits[:L])

    @torch.no_grad()
    def capture_flat(self):
        pool_handle = torch.cuda.graph_pool_handle()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):  # compile + lazy init outside capture
            for N in self.flat_buckets:
                self._forward_flat(N)
        torch.cuda.current_stream().wait_stream(stream)
        for N in reversed(self.flat_buckets):  # largest first: shared memory pool
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=pool_handle):
                out = self._forward_flat(N)
            self.flat_graphs[N] = (g, out)
        torch.cuda.synchronize()

    @torch.no_grad()
    def step_flat(self, items, prev_tokens=None):
        """items: [(seq, n)] = feed tokens num_computed..num_computed+n of seq.
        Returns (logits, seqs): one logits row per seq whose step reaches its
        last token (those get a new token sampled); prompt chunks that don't
        finish the prompt produce nothing.

        prev_tokens: the previous step's sampled tokens, still on the GPU.
        Tokens the CPU doesn't know yet (-1, see Sequence.pending_row) are
        copied from there on the GPU, so this step can be launched before
        the previous one has finished."""
        total = sum(n for _, n in items)
        N = next(b for b in self.flat_buckets if b >= total)
        bs = self.pool.block_size
        ids, pos, slots, rows, logit_idx, sample_seqs = [], [], [], [], [], []
        fill_dst, fill_src = [], []
        tables = torch.full((len(items), self.max_blocks), self.pool.scratch_block,
                            dtype=torch.long)
        for r, (seq, n) in enumerate(items):
            start = seq.num_computed_tokens
            chunk = seq.all_token_ids[start:start + n]
            if seq.pending_row is not None:
                j = seq.num_tokens - 1 - start  # the pending token is the newest one
                if 0 <= j < n:
                    chunk[j] = 0
                    fill_dst.append(len(ids) + j)
                    fill_src.append(seq.pending_row)
            ids += chunk
            pos += range(start, start + n)
            slots += self.manager.append(seq.seq_id, n)
            rows += [r] * n
            t = self.manager.block_table(seq.seq_id)
            tables[r, : len(t)] = torch.tensor(t)
            if start + n == seq.num_tokens:
                logit_idx.append(len(ids) - 1)
                sample_seqs.append(seq)
        pad = N - total
        pos_t = torch.tensor(pos + [0] * pad)
        self.f_ids[:N].copy_(torch.tensor(ids + [0] * pad), non_blocking=True)
        if fill_dst:
            dst = torch.tensor(fill_dst).to(self.device, non_blocking=True)
            src = torch.tensor(fill_src).to(self.device, non_blocking=True)
            self.f_ids[dst] = prev_tokens[src]
        self.f_pos[:N].copy_(pos_t, non_blocking=True)
        self.f_ctx[:N].copy_(pos_t + 1, non_blocking=True)
        self.f_slots[:N].copy_(torch.tensor(
            slots + [self.pool.scratch_block * bs] * pad), non_blocking=True)
        self.f_rows[:N].copy_(torch.tensor(rows + [self.pad_row] * pad), non_blocking=True)
        self.f_tables[: len(items)].copy_(tables, non_blocking=True)
        L = min(N, self.max_rows)
        self.f_logits[:L].copy_(torch.tensor(logit_idx + [0] * (L - len(logit_idx))),
                                non_blocking=True)

        if N in self.flat_graphs:
            graph, out = self.flat_graphs[N]
            graph.replay()
        else:
            out = self._forward_flat(N)
        return out[: len(sample_seqs)], sample_seqs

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
            for B, T in self.prefill_shapes:
                self._forward_prefill(B, T)
            for NB in self.block_buckets:
                for B in self.batch_buckets:
                    self._forward_decode(B, NB)
        torch.cuda.current_stream().wait_stream(stream)

        # Largest first so smaller graphs reuse its memory pool.
        for B, T in sorted(self.prefill_shapes, key=lambda bt: -bt[0] * bt[1]):
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=pool_handle):
                out = self._forward_prefill(B, T)
            self.prefill_graphs[(B, T)] = (g, out)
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
