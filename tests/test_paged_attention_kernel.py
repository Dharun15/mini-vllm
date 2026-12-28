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
