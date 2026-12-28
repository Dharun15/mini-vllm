"""Paged decode attention as one Triton kernel: reads KV blocks in place.

The plain-PyTorch decode path first GATHERS every key/value a row needs
out of the block pool into a new tensor, then does the math on that copy.
This kernel skips the copy: each GPU program walks one sequence's block
table and loads its K/V blocks straight from the pool.

One program per (row b, KV head h). It handles the G = 7 query heads that
share that KV head, so each K/V block is loaded once and used 7 times.
Softmax is computed "online" (running max and sum), so the kernel never
needs all the scores at once: it works block by block.

The same kernel serves chunked prefill (paged_attention_varlen): there each
program is one query TOKEN, which may belong to any sequence (TOK_ROWS says
whose block table to walk) and sees only keys 0..position (TOK_CTX), so a
prompt chunk gets causal attention over its own cached prefix.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _paged_decode_kernel(
    Q, K, V, BLOCK_TABLES, SEQ_LENS, TOK_ROWS, OUT, scale,
    stride_qb, stride_qh,      # q:   [B, H, D]
    stride_kh, stride_ks,      # k/v: [KVH, slots, D] (one layer of the pool)
    stride_btb,                # block_tables: [B, max_blocks]
    stride_ob, stride_oh,      # out: [B, H, D]
    G: tl.constexpr,           # query heads per KV head (7)
    GP: tl.constexpr,          # G padded to >= 16 (tl.dot needs 16)
    D: tl.constexpr,           # head dim (64)
    BS: tl.constexpr,          # tokens per KV block (16)
    PRECISION: tl.constexpr,   # "ieee" for fp32 tests, "tf32" otherwise
    USE_DOT: tl.constexpr,     # tensor-core matmul; needs BS >= 16
    HAS_ROWS: tl.constexpr,    # token b uses block-table row TOK_ROWS[b]
):
    b = tl.program_id(0)
    h = tl.program_id(1)
    g = tl.arange(0, GP)
    d = tl.arange(0, D)
    t = tl.arange(0, BS)
    heads = h * G + g          # the query heads this program serves
    gmask = g < G

    q = tl.load(Q + b * stride_qb + heads[:, None] * stride_qh + d[None, :],
                mask=gmask[:, None], other=0.0)
    seq_len = tl.load(SEQ_LENS + b)        # keys this token may see
    if HAS_ROWS:
        row = tl.load(TOK_ROWS + b)
    else:
        row = b

    m = tl.full([GP], float("-inf"), tl.float32)   # running max score
    l = tl.zeros([GP], tl.float32)                 # running sum of exp
    acc = tl.zeros([GP, D], tl.float32)            # running weighted sum of V

    for i in range(0, tl.cdiv(seq_len, BS)):
        block = tl.load(BLOCK_TABLES + row * stride_btb + i)
        offs = h * stride_kh + (block * BS + t)[:, None] * stride_ks + d[None, :]
        k = tl.load(K + offs)                                    # [BS, D]
        v = tl.load(V + offs)

        if USE_DOT:
            s = tl.dot(q, tl.trans(k), input_precision=PRECISION)   # [GP, BS]
        else:  # tiny blocks (tests): tl.dot needs >= 16 per side
            s = tl.sum(q[:, None, :].to(tl.float32) * k[None, :, :].to(tl.float32), 2)
        s = s * scale
        s = tl.where((i * BS + t)[None, :] < seq_len, s, float("-inf"))

        m_new = tl.maximum(m, tl.max(s, 1))
        p = tl.exp(s - m_new[:, None])
        alpha = tl.exp(m - m_new)       # shrink old sums to the new max
        l = l * alpha + tl.sum(p, 1)
        if USE_DOT:
            pv = tl.dot(p.to(v.dtype), v, input_precision=PRECISION)
        else:
            pv = tl.sum(p[:, :, None] * v[None, :, :].to(tl.float32), 1)
        acc = acc * alpha[:, None] + pv
        m = m_new

    out = acc / l[:, None]
    tl.store(OUT + b * stride_ob + heads[:, None] * stride_oh + d[None, :],
             out.to(OUT.dtype.element_ty), mask=gmask[:, None])


def paged_decode_attention(q, k_cache, v_cache, block_tables, seq_lens, scale, block_size,
                           tok_rows=None):
    """q [B, H, D]; k_cache/v_cache [KVH, slots, D]; block_tables [B, NB];
    seq_lens [B] (tokens per row, including the new one). Returns [B, H, D].

    With tok_rows [B], "row" b is any query token: it walks block-table row
    tok_rows[b] and sees its first seq_lens[b] keys."""
    if q.stride(-1) != 1:
        q = q.contiguous()
    B, H, D = q.shape
    KVH = k_cache.shape[0]
    G = H // KVH
    out = torch.empty((B, H, D), dtype=q.dtype, device=q.device)
    _paged_decode_kernel[(B, KVH)](
        q, k_cache, v_cache, block_tables, seq_lens,
        seq_lens if tok_rows is None else tok_rows, out, scale,
        q.stride(0), q.stride(1),
        k_cache.stride(0), k_cache.stride(1),
        block_tables.stride(0),
        out.stride(0), out.stride(1),
        G=G, GP=max(16, triton.next_power_of_2(G)), D=D, BS=block_size,
        PRECISION="ieee" if q.dtype == torch.float32 else "tf32",
        USE_DOT=block_size >= 16, HAS_ROWS=tok_rows is not None,
    )
    return out
