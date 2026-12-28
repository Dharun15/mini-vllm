"""Turning a list of sequences into one padded GPU batch.

Each item in a step is (seq_id, new_token_ids):
  * a *prefill* item has many new tokens (the prompt);
  * a *decode* item has exactly one (the token sampled last step).
Both kinds can be mixed in one batch; the attention mask keeps every
sequence looking only at its own tokens.

The pieces built here, per sequence b:
  positions[b, t]     position of new token t (continues after cached ones)
  slot_mapping[b, t]  pool slot to write new token t's K/V into (-1 = padding)
  gather_slots[b, j]  pool slot of token j, for every token so far
  attn_mask[b,0,t,j]  True if new token t may look at token j
"""

from dataclasses import dataclass

import torch

from mini_vllm.memory import BlockManager, KVPool, OutOfBlocks


@dataclass
class BatchContext:
    pool: KVPool
    slot_mapping: torch.Tensor  # [B, T] long
    gather_slots: torch.Tensor  # [B, S] long
    attn_mask: torch.Tensor  # [B, 1, T, S] bool


def prepare_batch(items, manager: BlockManager, pool: KVPool, device):
    """Reserve KV slots for every item and build the padded batch tensors.

    Returns input_ids [B, T], positions [B, T], ctx, last_index [B].
    Raises OutOfBlocks (changing nothing) if the whole step doesn't fit.
    """
    needed = sum(manager.blocks_needed(sid, len(toks)) for sid, toks in items)
    if needed > manager.num_free_blocks:
        raise OutOfBlocks(f"step needs {needed} blocks, only {manager.num_free_blocks} free")

    B = len(items)
    T = max(len(toks) for _, toks in items)
    pasts = [manager.num_tokens(sid) for sid, _ in items]
    new_slots = [manager.append(sid, len(toks)) for sid, toks in items]
    totals = [manager.num_tokens(sid) for sid, _ in items]
    S = max(totals)

    input_ids = torch.zeros(B, T, dtype=torch.long)
    positions = torch.zeros(B, T, dtype=torch.long)
    slot_mapping = torch.full((B, T), -1, dtype=torch.long)
    gather_slots = torch.zeros(B, S, dtype=torch.long)
    attn_mask = torch.zeros(B, 1, T, S, dtype=torch.bool)
    last_index = torch.zeros(B, dtype=torch.long)

    k_pos = torch.arange(S)
    for b, ((sid, toks), past, slots, total) in enumerate(zip(items, pasts, new_slots, totals)):
        n = len(toks)
        input_ids[b, :n] = torch.tensor(toks)
        positions[b, :n] = torch.arange(past, past + n)
        slot_mapping[b, :n] = torch.tensor(slots)
        table = torch.tensor(manager.block_table(sid))
        j = torch.arange(total)
        gather_slots[b, :total] = table[j // manager.block_size] * manager.block_size + j % manager.block_size
        # Causal: token at position p sees positions 0..p of its own sequence.
        q_pos = torch.arange(past, past + n)[:, None]
        attn_mask[b, 0, :n] = (k_pos[None, :] <= q_pos) & (k_pos[None, :] < total)
        # Padding rows must see at least one key, or attention returns NaN.
        attn_mask[b, 0, n:, 0] = True
        last_index[b] = n - 1

    ctx = BatchContext(pool, slot_mapping.to(device), gather_slots.to(device),
                       attn_mask.to(device))
    return input_ids.to(device), positions.to(device), ctx, last_index.to(device)


@torch.no_grad()
def run_step(model, pool: KVPool, manager: BlockManager, items):
    """One forward pass over a mixed batch. Returns last-token logits [B, vocab]."""
    device = pool.k.device
    input_ids, positions, ctx, last_index = prepare_batch(items, manager, pool, device)
    T = input_ids.shape[1]
    flat_last = torch.arange(len(items), device=device) * T + last_index
    return model(input_ids, positions=positions, ctx=ctx, logits_index=flat_last)


@torch.no_grad()
def greedy_generate(model, input_ids: torch.Tensor, max_new_tokens: int,
                    eos_id=None, block_size: int = 16):
    """Greedy-decode each row of input_ids [B, T] using the paged cache.

    Builds a pool just big enough for this call. The engine loop (F3) will
    instead share one capped pool between all requests.
    """
    B, T = input_ids.shape
    blocks_per_seq = -(-(T + max_new_tokens) // block_size)
    cfg = model.config
    pool = KVPool(cfg.num_hidden_layers, cfg.num_key_value_heads, cfg.head_dim,
                  B * blocks_per_seq, block_size,
                  dtype=model.lm_head.weight.dtype, device=input_ids.device)
    manager = BlockManager(pool.num_blocks, block_size)

    logits = run_step(model, pool, manager, [(b, input_ids[b].tolist()) for b in range(B)])
    out = []
    for step in range(max_new_tokens):
        next_ids = logits.argmax(-1)  # [B]
        out.append(next_ids)
        if eos_id is not None and (next_ids == eos_id).all():
            break
        if step < max_new_tokens - 1:
            logits = run_step(model, pool, manager,
                              [(b, [next_ids[b].item()]) for b in range(B)])
    return torch.stack(out, dim=1)
