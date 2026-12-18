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
"""

import json
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file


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
    gather_slots: torch.Tensor  # [B, S] every slot the row may read
    key_mask: torch.Tensor  # [B, S] True = real token
    is_decode: bool = True


def build_decode_context(pool, block_tables, seq_lens):
    """block_tables [B, NB] (padded with the pool's scratch block),
    seq_lens [B] = tokens per row *including* the new one.

    Pure tensor math, no Python per row, so it can live inside a CUDA graph.
    """
    bs = pool.block_size
    B, NB = block_tables.shape
    offsets = torch.arange(bs, device=block_tables.device)
    gather_slots = (block_tables[:, :, None] * bs + offsets).reshape(B, NB * bs)
    key_mask = torch.arange(NB * bs, device=block_tables.device)[None, :] < seq_lens[:, None]
    last = seq_lens - 1
    write_slots = block_tables.gather(1, (last // bs)[:, None])[:, 0] * bs + last % bs
    return DecodeContext(pool, write_slots, gather_slots, key_mask)


@dataclass
class PrefillContext:
    """Inputs for a fixed-shape *packed* prefill step (see build_prefill_context)."""
    pool: object  # KVPool
    slot_mapping: torch.Tensor  # [N] where each token's K/V goes (padding -> scratch)
    attn_mask: torch.Tensor  # [1, 1, N, N]
    is_prefill: bool = True


def build_prefill_context(pool, slot_mapping, seq_idx, positions):
    """Several fresh prompts packed back to back into ONE row of N tokens.

    seq_idx[i] says which prompt token i belongs to (padding gets its own id),
    positions[i] is its position inside that prompt. A token may attend to
    earlier tokens of the same prompt only: a block-diagonal causal mask.
    Pure tensor math, so it can be captured in a CUDA graph.
    """
    same = seq_idx[:, None] == seq_idx[None, :]
    causal = positions[None, :] <= positions[:, None]
    return PrefillContext(pool, slot_mapping, (same & causal)[None, None])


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
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * x.to(dtype)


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


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


def apply_rope(q, k, cos, sin):
    return q * cos + rotate_half(q) * sin, k * cos + rotate_half(k) * sin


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
        q, k = apply_rope(q, k, cos, sin)

        if getattr(ctx, "is_decode", False):
            out = self._decode_attention(q, k, v, ctx)
        elif getattr(ctx, "is_prefill", False):
            # Fresh prompts: store K/V in the pool, attend among the packed
            # tokens themselves (nothing cached yet, so no gather needed).
            ctx.pool.k[self.layer_idx][:, ctx.slot_mapping] = k[0]  # [KVH, N, D]
            ctx.pool.v[self.layer_idx][:, ctx.slot_mapping] = v[0]
            out = self._sdpa(q, k, v, ctx.attn_mask)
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

    def _sdpa(self, q, k, v, mask):
        """Grouped-query attention: 14 query heads share 2 KV heads.
        We expand K/V to 14 heads ourselves instead of passing enable_gqa=True:
        with a mask, enable_gqa makes PyTorch fall back to its slow "math"
        kernel (measured: 577 MB and 17 ms vs 20 MB and 1.7 ms per layer at
        2,048 tokens on an RTX 4050)."""
        g = self.num_heads // self.num_kv_heads
        k, v = k.repeat_interleave(g, dim=1), v.repeat_interleave(g, dim=1)
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=self.scale)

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
        keys = pool.k[layer][:, ctx.gather_slots]  # [KVH, B, S, D]
        values = pool.v[layer][:, ctx.gather_slots]

        # Group the 14 query heads as 2 KV heads x 7, so no KV copy is needed.
        qg = q[:, :, 0].view(B, self.num_kv_heads, -1, self.head_dim).transpose(0, 1)  # [KVH,B,G,D]
        scores = (qg @ keys.transpose(-1, -2)).float() * self.scale  # [KVH, B, G, S]
        scores = scores.masked_fill(~ctx.key_mask[None, :, None, :], float("-inf"))
        probs = scores.softmax(-1).to(q.dtype)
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
        gate, up = self.gate_up_proj(x).split(self.intermediate_size, dim=-1)
        return self.down_proj(F.silu(gate) * up)


class DecoderLayer(nn.Module):
    def __init__(self, cfg: Qwen2Config, layer_idx: int):
        super().__init__()
        self.input_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.self_attn = Attention(cfg, layer_idx)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.mlp = MLP(cfg)

    def forward(self, x, cos, sin, ctx, attn_mask):
        x = x + self.self_attn(self.input_layernorm(x), cos, sin, ctx, attn_mask)
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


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
        elif not getattr(ctx, "is_decode", False) and not getattr(ctx, "is_prefill", False):
            attn_mask = ctx.attn_mask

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
