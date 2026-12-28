"""Our own Qwen2 forward pass.

We load HuggingFace's weights, but every computation here is ours.
Owning the forward pass is what lets us control how the KV cache is
stored (paged blocks, F2) and make decode capturable as a CUDA graph (F4).

Shapes used in comments:
    B = batch size, T = tokens in this step, S = total tokens seen so far
    H = query heads (14), KVH = key/value heads (2), G = H / KVH (7),
    D = head dim (64)

Three ways to call forward():
    ctx=None            no cache; plain causal attention (correctness checks)
    ctx=BatchContext    prefill / mixed batches through the paged pool (batch.py)
    ctx=DecodeContext   exactly 1 new token per row, fixed shapes, so the whole
                        step can be recorded once and replayed as a CUDA graph
    ctx=FlatContext     chunked prefill: input_ids [1, N] is any mix of decode
                        tokens and prompt chunks from many sequences
"""

import json
import math
import os
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

from mini_vllm.model import fused

try:  # Triton kernel that reads KV blocks in place (no gather copy).
    from mini_vllm.model.paged_attention import paged_decode_attention
    USE_PAGED_KERNEL = os.environ.get("MINI_VLLM_PAGED_KERNEL", "1") != "0"
except ImportError:
    USE_PAGED_KERNEL = False


@dataclass
class Qwen2Config:
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    rms_norm_eps: float
    rope_theta: float
    tie_word_embeddings: bool
    max_position_embeddings: int

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @classmethod
    def from_pretrained(cls, model_name: str) -> "Qwen2Config":
        path = hf_hub_download(model_name, "config.json")
        with open(path) as f:
            raw = json.load(f)
        return cls(**{k: raw[k] for k in cls.__dataclass_fields__})


@dataclass
class DecodeContext:
    """Inputs for a fixed-shape decode step (see build_decode_context)."""
    pool: object  # KVPool
    write_slots: torch.Tensor  # [B] where each row's new K/V goes
    block_tables: torch.Tensor  # [B, NB] pool blocks of each row
    seq_lens: torch.Tensor  # [B] tokens per row, including the new one
    gather_slots: torch.Tensor | None = None  # [B, S] (PyTorch path only)
    key_mask: torch.Tensor | None = None  # [B, S] True = real token (PyTorch path only)
    is_decode: bool = True


def build_decode_context(pool, block_tables, seq_lens):
    """block_tables [B, NB] (padded with the pool's scratch block),
    seq_lens [B] = tokens per row *including* the new one.

    Pure tensor math, no Python per row, so it can live inside a CUDA graph.
    """
    bs = pool.block_size
    B, NB = block_tables.shape
    last = seq_lens - 1
    write_slots = block_tables.gather(1, (last // bs)[:, None])[:, 0] * bs + last % bs
    ctx = DecodeContext(pool, write_slots, block_tables, seq_lens)
    if not USE_PAGED_KERNEL:
        offsets = torch.arange(bs, device=block_tables.device)
        ctx.gather_slots = (block_tables[:, :, None] * bs + offsets).reshape(B, NB * bs)
        ctx.key_mask = torch.arange(NB * bs, device=block_tables.device)[None, :] < seq_lens[:, None]
    return ctx


@dataclass
class PrefillContext:
    """Fresh prompts laid out as a padded batch [B, T] (one prompt per row).

    Nothing is cached yet, so each prompt only attends to its own tokens:
    plain causal attention, which runs on PyTorch's FlashAttention kernel.
    (Packing all prompts into ONE row with a block-diagonal mask looked
    clever, but the kernel still computed the full N x N grid: 15x slower
    for 16 prompts of 256 tokens.) Padding tokens sit after the real ones,
    so causal masking already hides them from real tokens; their K/V go to
    the pool's scratch block.
    """
    pool: object  # KVPool
    slot_mapping: torch.Tensor  # [B, T] pool slot for each token's K/V
    is_prefill: bool = True


@dataclass
class FlatContext:
    """One step = N tokens from any sequences, laid out as input_ids [1, N].

    A decode token and a 500-token prompt chunk are the same thing here: each
    token writes its K/V to slots[i], then attends over the first tok_ctx[i]
    keys of block-table row tok_rows[i] (its own sequence, up to itself).
    Everything except attention is per-token, so mixing them is free.
    """
    pool: object  # KVPool
    slots: torch.Tensor  # [N] where each token's K/V goes
    block_tables: torch.Tensor  # [R, NB] one row per sequence in the step
    tok_rows: torch.Tensor  # [N] which row each token belongs to
    tok_ctx: torch.Tensor  # [N] keys visible to the token (= its position + 1)
    is_flat: bool = True


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------


class RMSNorm(nn.Module):
    """Scale each token vector so its root-mean-square is 1, then apply a
    learned per-channel weight. Computed in float32 for stability, like HF."""

    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return fused.rms_norm(x, self.weight, self.eps)


class RotaryEmbedding(nn.Module):
    """RoPE: encodes a token's position by rotating pairs of channels in
    q and k by an angle that grows with the position."""

    def __init__(self, head_dim: int, theta: float):
        super().__init__()
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, positions: torch.Tensor, dtype: torch.dtype):
        # positions: [B, T] -> cos, sin: [B, 1, T, D]
        freqs = positions[..., None].float() * self.inv_freq  # [B, T, D/2]
        emb = torch.cat([freqs, freqs], dim=-1)
        return emb.cos()[:, None].to(dtype), emb.sin()[:, None].to(dtype)


class Attention(nn.Module):
    def __init__(self, cfg: Qwen2Config, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.num_heads = cfg.num_attention_heads
        self.num_kv_heads = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        self.scale = 1.0 / math.sqrt(self.head_dim)
        # q, k and v projections fused into ONE matmul (fewer, bigger kernels).
        # Qwen2 quirk: they have a bias, the output projection doesn't.
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.qkv_proj = nn.Linear(cfg.hidden_size, self.q_size + 2 * self.kv_size, bias=True)
        self.o_proj = nn.Linear(self.q_size, cfg.hidden_size, bias=False)

    def forward(self, x, cos, sin, ctx, attn_mask):
        B, T, _ = x.shape
        q, k, v = self.qkv_proj(x).split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        q = q.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)
        q, k = fused.apply_rope(q, k, cos, sin)

        if getattr(ctx, "is_flat", False):
            pool, layer = ctx.pool, self.layer_idx
            pool.k[layer][:, ctx.slots] = k[0]  # [KVH, N, D]
            pool.v[layer][:, ctx.slots] = v[0]
            out = paged_decode_attention(q[0].transpose(0, 1), pool.k[layer], pool.v[layer],
                                         ctx.block_tables, ctx.tok_ctx, self.scale,
                                         pool.block_size, tok_rows=ctx.tok_rows)
            out = out.reshape(1, T, self.q_size)
        elif getattr(ctx, "is_decode", False):
            out = self._decode_attention(q, k, v, ctx)
        elif getattr(ctx, "is_prefill", False):
            # Fresh prompts: store K/V in the pool, then causal attention
            # within each row (nothing cached yet, so no gather needed).
            slots = ctx.slot_mapping.reshape(-1)
            ctx.pool.k[self.layer_idx][:, slots] = k.transpose(0, 1).reshape(self.num_kv_heads, B * T, -1)
            ctx.pool.v[self.layer_idx][:, slots] = v.transpose(0, 1).reshape(self.num_kv_heads, B * T, -1)
            out = self._sdpa(q, k, v, None, causal=True)
            out = out.transpose(1, 2).reshape(B, T, self.q_size)
        else:
            if ctx is not None:
                # Paged cache: store this step's K/V in their slots, then read
                # back every token of each sequence (cached + new) from the pool.
                k_flat = k.transpose(1, 2).reshape(B * T, self.num_kv_heads, self.head_dim)
                v_flat = v.transpose(1, 2).reshape(B * T, self.num_kv_heads, self.head_dim)
                slots = ctx.slot_mapping.reshape(-1)
                valid = slots >= 0  # skip padding tokens
                ctx.pool.write(self.layer_idx, slots[valid], k_flat[valid], v_flat[valid])
                k, v = ctx.pool.gather(self.layer_idx, ctx.gather_slots)  # [B, KVH, S, D]
            out = self._sdpa(q, k, v, attn_mask)
            out = out.transpose(1, 2).reshape(B, T, self.q_size)
        return self.o_proj(out)

    def _sdpa(self, q, k, v, mask, causal=False):
        """Grouped-query attention: 14 query heads share 2 KV heads.
        We expand K/V to 14 heads ourselves instead of passing enable_gqa=True:
        with a mask, enable_gqa makes PyTorch fall back to its slow "math"
        kernel (measured: 577 MB and 17 ms vs 20 MB and 1.7 ms per layer at
        2,048 tokens on an RTX 4050)."""
        g = self.num_heads // self.num_kv_heads
        k, v = k.repeat_interleave(g, dim=1), v.repeat_interleave(g, dim=1)
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=causal,
                                              scale=self.scale)

    def _decode_attention(self, q, k, v, ctx: DecodeContext):
        """One new token per row; every shape is fixed so it can be graphed.

        The pool is laid out [KVH, slots, D], so gathering gives [KVH, B, S, D]:
        already the layout a batched matmul wants. (With [slots, KVH, D] the
        gathered blocks had to be re-arranged first, which cost ~25% of a
        batch-64 decode step.)"""
        B = q.shape[0]
        pool, layer = ctx.pool, self.layer_idx
        pool.k[layer][:, ctx.write_slots] = k[:, :, 0].transpose(0, 1)  # [KVH, B, D]
        pool.v[layer][:, ctx.write_slots] = v[:, :, 0].transpose(0, 1)
        if ctx.gather_slots is None:
            # Triton kernel: walks each row's block table and reads K/V
            # straight from the pool (see paged_attention.py).
            out = paged_decode_attention(q[:, :, 0], pool.k[layer], pool.v[layer],
                                         ctx.block_tables, ctx.seq_lens,
                                         self.scale, pool.block_size)
            return out.reshape(B, 1, self.q_size)
        keys = pool.k[layer][:, ctx.gather_slots]  # [KVH, B, S, D]
        values = pool.v[layer][:, ctx.gather_slots]

        # Group the 14 query heads as 2 KV heads x 7, so no KV copy is needed.
        qg = q[:, :, 0].view(B, self.num_kv_heads, -1, self.head_dim).transpose(0, 1)  # [KVH,B,G,D]
        scores = qg @ keys.transpose(-1, -2)  # [KVH, B, G, S]
        probs = fused.masked_softmax(scores, ctx.key_mask[None, :, None, :], self.scale, q.dtype)
        out = (probs @ values).transpose(0, 1)  # [B, KVH, G, D]
        return out.reshape(B, 1, self.q_size)


class MLP(nn.Module):
    """SwiGLU: down( silu(gate(x)) * up(x) ), with gate+up fused in one matmul."""

    def __init__(self, cfg: Qwen2Config):
        super().__init__()
        self.intermediate_size = cfg.intermediate_size
        self.gate_up_proj = nn.Linear(cfg.hidden_size, 2 * cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)

    def forward(self, x):
        return self.down_proj(fused.silu_mul(self.gate_up_proj(x), self.intermediate_size))


class DecoderLayer(nn.Module):
    def __init__(self, cfg: Qwen2Config, layer_idx: int):
        super().__init__()
        self.input_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.self_attn = Attention(cfg, layer_idx)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.mlp = MLP(cfg)

    def forward(self, x, cos, sin, ctx, attn_mask):
        h = self.self_attn(self.input_layernorm(x), cos, sin, ctx, attn_mask)
        # Residual add and the next norm in one fused kernel.
        norm = self.post_attention_layernorm
        x, h = fused.add_rms_norm(h, x, norm.weight, norm.eps)
        return x + self.mlp(h)


class Qwen2Body(nn.Module):
    def __init__(self, cfg: Qwen2Config):
        super().__init__()
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList(DecoderLayer(cfg, i) for i in range(cfg.num_hidden_layers))
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)


# ---------------------------------------------------------------------------
# Full model
# ---------------------------------------------------------------------------


def _fuse_checkpoint(state: dict, num_layers: int) -> dict:
    """Rename HF's separate q/k/v and gate/up weights into our fused ones."""
    for i in range(num_layers):
        a = f"model.layers.{i}.self_attn."
        for kind in ("weight", "bias"):
            state[a + f"qkv_proj.{kind}"] = torch.cat(
                [state.pop(a + f"{p}_proj.{kind}") for p in "qkv"], dim=0)
        m = f"model.layers.{i}.mlp."
        state[m + "gate_up_proj.weight"] = torch.cat(
            [state.pop(m + "gate_proj.weight"), state.pop(m + "up_proj.weight")], dim=0)
    return state


class Qwen2ForCausalLM(nn.Module):
    def __init__(self, cfg: Qwen2Config):
        super().__init__()
        self.config = cfg
        self.model = Qwen2Body(cfg)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        self.rotary = RotaryEmbedding(cfg.head_dim, cfg.rope_theta)
        if cfg.tie_word_embeddings:
            # Input embedding and output projection share one matrix.
            self.lm_head.weight = self.model.embed_tokens.weight

    @torch.no_grad()
    def forward(self, input_ids: torch.Tensor, positions=None, ctx=None, logits_index=None):
        """input_ids: [B, T] new tokens. Returns logits [B, T, vocab].

        logits_index: optional index into the flattened [B*T] tokens. Only
        those rows get logits (e.g. each prompt's last token): projecting
        every prompt token onto the 151,936-word vocabulary is wasted work.
        """
        B, T = input_ids.shape
        device = input_ids.device

        attn_mask = None
        if ctx is None:
            positions = torch.arange(T, device=device).expand(B, T)
            if T > 1:
                idx = torch.arange(T, device=device)
                attn_mask = idx[None, :] <= idx[:, None]  # [T, T], True = may attend
        else:
            attn_mask = getattr(ctx, "attn_mask", None)

        x = self.model.embed_tokens(input_ids)
        cos, sin = self.rotary(positions, x.dtype)

        for layer in self.model.layers:
            x = layer(x, cos, sin, ctx, attn_mask)

        if logits_index is not None:
            x = x.reshape(B * T, -1)[logits_index]
        return self.lm_head(self.model.norm(x))

    @classmethod
    def from_pretrained(cls, model_name: str, device="cuda", dtype=torch.bfloat16):
        cfg = Qwen2Config.from_pretrained(model_name)
        with torch.device("meta"):
            model = cls(cfg)

        state = load_file(hf_hub_download(model_name, "model.safetensors"))
        if cfg.tie_word_embeddings:
            state.pop("lm_head.weight", None)
        state = _fuse_checkpoint(state, cfg.num_hidden_layers)

        # assign=True swaps the empty "meta" tensors for the real ones.
        missing, unexpected = model.load_state_dict(state, strict=False, assign=True)
        missing = [m for m in missing if m != "lm_head.weight"]
        if missing or unexpected:
            raise RuntimeError(f"weight mismatch: missing={missing} unexpected={unexpected}")

        if cfg.tie_word_embeddings:
            model.lm_head.weight = model.model.embed_tokens.weight
        # Buffers created under "meta" must be rebuilt on a real device.
        model.rotary = RotaryEmbedding(cfg.head_dim, cfg.rope_theta)
        return model.to(device=device, dtype=dtype).eval()
