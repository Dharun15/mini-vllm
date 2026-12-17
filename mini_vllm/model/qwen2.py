"""Our own Qwen2 forward pass.

We load HuggingFace's weights, but every computation here is ours.
Owning the forward pass is what lets us control how the KV cache is
stored (paged blocks in F2) instead of being stuck with HF's cache format.

Shapes used in comments:
    B = batch size, T = tokens in this step, S = total tokens seen so far
    H = query heads (14), KVH = key/value heads (2), D = head dim (64)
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
        # Qwen2 quirk: q/k/v projections have a bias, the output one doesn't.
        self.q_proj = nn.Linear(cfg.hidden_size, self.num_heads * self.head_dim, bias=True)
        self.k_proj = nn.Linear(cfg.hidden_size, self.num_kv_heads * self.head_dim, bias=True)
        self.v_proj = nn.Linear(cfg.hidden_size, self.num_kv_heads * self.head_dim, bias=True)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, cfg.hidden_size, bias=False)

    def forward(self, x, cos, sin, ctx, attn_mask):
        B, T, _ = x.shape
        q = self.q_proj(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)

        q, k = apply_rope(q, k, cos, sin)

        if ctx is not None:
            # Paged cache: store this step's K/V in their slots, then read back
            # every token of each sequence (cached + new) from the pool.
            k_flat = k.transpose(1, 2).reshape(B * T, self.num_kv_heads, self.head_dim)
            v_flat = v.transpose(1, 2).reshape(B * T, self.num_kv_heads, self.head_dim)
            slots = ctx.slot_mapping.reshape(-1)
            valid = slots >= 0  # skip padding tokens
            ctx.pool.write(self.layer_idx, slots[valid], k_flat[valid], v_flat[valid])
            k, v = ctx.pool.gather(self.layer_idx, ctx.gather_slots)  # [B, S, KVH, D]
            k, v = k.transpose(1, 2), v.transpose(1, 2)

        # Grouped-query attention: 14 query heads share 2 key/value heads,
        # so each KV head serves 7 query heads. Expand KV to match.
        groups = self.num_heads // self.num_kv_heads
        k = k.repeat_interleave(groups, dim=1)
        v = v.repeat_interleave(groups, dim=1)

        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, scale=1.0 / math.sqrt(self.head_dim)
        )
        out = out.transpose(1, 2).reshape(B, T, self.num_heads * self.head_dim)
        return self.o_proj(out)


class MLP(nn.Module):
    """SwiGLU: down( silu(gate(x)) * up(x) )."""

    def __init__(self, cfg: Qwen2Config):
        super().__init__()
        self.gate_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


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


class Qwen2ForCausalLM(nn.Module):
    # Module names mirror HF's so the checkpoint loads with no renaming.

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
    def forward(self, input_ids: torch.Tensor, positions=None, ctx=None):
        """input_ids: [B, T] new tokens. Returns logits [B, T, vocab].

        Two modes:
          * ctx is None: no cache. The batch is T fresh tokens per row,
            positions 0..T-1, plain causal mask. (Used to check correctness.)
          * ctx given (see model/batch.py): K/V go into the paged pool and
            positions / mask come from ctx, so rows may have different
            lengths and different amounts of cached history.
        """
        B, T = input_ids.shape
        device = input_ids.device

        if ctx is None:
            positions = torch.arange(T, device=device).expand(B, T)
            attn_mask = None
            if T > 1:
                idx = torch.arange(T, device=device)
                attn_mask = idx[None, :] <= idx[:, None]  # [T, T], True = may attend
        else:
            attn_mask = ctx.attn_mask

        x = self.model.embed_tokens(input_ids)
        cos, sin = self.rotary(positions, x.dtype)

        for layer in self.model.layers:
            x = layer(x, cos, sin, ctx, attn_mask)

        return self.lm_head(self.model.norm(x))

    @classmethod
    def from_pretrained(cls, model_name: str, device="cuda", dtype=torch.bfloat16):
        cfg = Qwen2Config.from_pretrained(model_name)
        with torch.device("meta"):
            model = cls(cfg)

        state = load_file(hf_hub_download(model_name, "model.safetensors"))
        if cfg.tie_word_embeddings:
            state.pop("lm_head.weight", None)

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
