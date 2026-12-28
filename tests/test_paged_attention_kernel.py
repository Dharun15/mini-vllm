"""The Triton paged-attention kernel must match a plain PyTorch reference
(gather the K/V, then ordinary softmax attention) on random data."""

import math

import pytest
import torch

from mini_vllm.model.paged_attention import paged_decode_attention


def reference(q, k_cache, v_cache, block_tables, seq_lens, block_size):
    B, H, D = q.shape
    KVH = k_cache.shape[0]
    G = H // KVH
    out = torch.empty_like(q)
    for b in range(B):
        n = int(seq_lens[b])
        j = torch.arange(n, device=q.device)
        slots = block_tables[b, j // block_size] * block_size + j % block_size
        k = k_cache[:, slots].repeat_interleave(G, 0).float()  # [H, n, D]
        v = v_cache[:, slots].repeat_interleave(G, 0).float()
        s = (q[b].float()[:, None, :] @ k.transpose(1, 2))[:, 0] / math.sqrt(D)  # [H, n]
        out[b] = (s.softmax(-1)[:, None, :] @ v)[:, 0].to(q.dtype)
    return out


@pytest.mark.parametrize("BS", [16, 4])
@pytest.mark.parametrize("dtype,tol", [(torch.float32, 1e-4), (torch.bfloat16, 2e-2)])
def test_kernel_matches_reference(dtype, tol, BS):
    torch.manual_seed(0)
    B, H, KVH, D, num_blocks = 6, 14, 2, 64, 512
    k_cache = torch.randn(KVH, num_blocks * BS, D, device="cuda", dtype=dtype)
    v_cache = torch.randn(KVH, num_blocks * BS, D, device="cuda", dtype=dtype)
    q = torch.randn(B, H, D, device="cuda", dtype=dtype)
    # Lengths that start, end, and fall inside blocks.
    seq_lens = torch.tensor([1, 15, 16, 17, 100, 250], device="cuda")
    # Each row gets its own shuffled (non-contiguous) blocks, like the real pool.
    perm = torch.randperm(num_blocks, device="cuda")
    block_tables = perm[: B * (256 // BS)].view(B, 256 // BS).contiguous()

    got = paged_decode_attention(q, k_cache, v_cache, block_tables, seq_lens,
                                 1 / math.sqrt(D), BS)
    exp = reference(q, k_cache, v_cache, block_tables, seq_lens, BS)
    assert (got.float() - exp.float()).abs().max().item() < tol


@pytest.mark.parametrize("BS", [16, 4])
def test_varlen_tokens_are_causal(BS):
    """Tokens from different sequences in one launch: a decode token, and a
    prompt chunk (positions 30..39) that must only see keys up to itself."""
    torch.manual_seed(1)
    H, KVH, D, num_blocks = 14, 2, 64, 256
    k_cache = torch.randn(KVH, num_blocks * BS, D, device="cuda")
    v_cache = torch.randn(KVH, num_blocks * BS, D, device="cuda")
    tables = torch.randperm(num_blocks, device="cuda")[: 2 * (64 // BS)].view(2, -1)
    rows = torch.tensor([0] + [1] * 10, device="cuda")
    ctx = torch.tensor([50] + list(range(31, 41)), device="cuda")
    q = torch.randn(len(rows), H, D, device="cuda")
    got = paged_decode_attention(q, k_cache, v_cache, tables, ctx, 1 / math.sqrt(D), BS,
                                 tok_rows=rows)
    exp = reference(q, k_cache, v_cache, tables[rows], ctx, BS)
    assert (got - exp).abs().max().item() < 1e-4
