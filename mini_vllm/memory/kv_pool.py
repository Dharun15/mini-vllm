"""KVPool: the GPU-memory half of the paged KV cache.

One big pre-allocated tensor each for keys and values:

    k[layer]: [num_blocks * block_size, KVH, D]   (same for v)

Each row is one *slot* = one token's key (or value) for one layer.
BlockManager decides which slots a sequence owns; KVPool just reads and
writes rows by slot number.

Allocating everything up front (instead of growing tensors with torch.cat
like F1 did) means:
  * no copying on every decode step;
  * a hard, predictable memory cap, which we set on purpose to create the
    memory pressure that scheduling research needs.
"""

import torch


class KVPool:
    def __init__(self, num_layers, num_kv_heads, head_dim, num_blocks, block_size,
                 dtype=torch.bfloat16, device="cuda"):
        self.num_blocks = num_blocks
        self.block_size = block_size
        # One extra "scratch" block that the BlockManager never hands out.
        # Padding rows in fixed-shape (CUDA-graph) batches read/write it, so
        # they can never touch a real request's data.
        self.scratch_block = num_blocks
        shape = (num_layers, (num_blocks + 1) * block_size, num_kv_heads, head_dim)
        self.k = torch.zeros(shape, dtype=dtype, device=device)
        self.v = torch.zeros(shape, dtype=dtype, device=device)

    @staticmethod
    def bytes_per_token(num_layers, num_kv_heads, head_dim, dtype) -> int:
        # 2 = one key + one value
        return 2 * num_layers * num_kv_heads * head_dim * torch.finfo(dtype).bits // 8

    @classmethod
    def for_model(cls, model, memory_gb: float, block_size: int = 16):
        """Size the pool to a memory budget (the 'cap' knob)."""
        cfg = model.config
        dtype = model.lm_head.weight.dtype
        per_token = cls.bytes_per_token(cfg.num_hidden_layers, cfg.num_key_value_heads,
                                        cfg.head_dim, dtype)
        num_blocks = int(memory_gb * 1024**3) // (per_token * block_size)
        if num_blocks < 1:
            raise ValueError(f"{memory_gb} GB is too small for even one block")
        return cls(cfg.num_hidden_layers, cfg.num_key_value_heads, cfg.head_dim,
                   num_blocks, block_size, dtype=dtype, device=model.lm_head.weight.device)

    @property
    def memory_gb(self) -> float:
        return 2 * self.k.numel() * self.k.element_size() / 1024**3

    def write(self, layer: int, slots: torch.Tensor, k: torch.Tensor, v: torch.Tensor):
        """slots: [N] slot ids; k, v: [N, KVH, D]."""
        self.k[layer, slots] = k
        self.v[layer, slots] = v

    def gather(self, layer: int, slots: torch.Tensor):
        """slots: [B, S] -> k, v: [B, S, KVH, D]."""
        return self.k[layer, slots], self.v[layer, slots]
