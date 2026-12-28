"""Pick the next token for every row, on the GPU.

temperature 0 -> greedy (argmax). Otherwise softmax(logits / T), optionally
restricted to the smallest set of tokens whose probability sums to top_p,
then a random draw.
"""

import torch


def sample(logits: torch.Tensor, temperatures: list, top_ps: list) -> torch.Tensor:
    """logits [B, V] -> token ids [B]."""
    greedy = logits.argmax(-1)
    if all(t == 0 for t in temperatures):
        return greedy

    device = logits.device
    temps = torch.tensor(temperatures, device=device, dtype=torch.float32)
    probs = torch.softmax(logits.float() / temps.clamp(min=1e-5)[:, None], dim=-1)

    if any(p < 1.0 for p in top_ps):
        top_p = torch.tensor(top_ps, device=device, dtype=torch.float32)
        sorted_p, idx = probs.sort(dim=-1, descending=True)
        # Drop a token if the tokens *before* it already reach top_p.
        drop = (sorted_p.cumsum(-1) - sorted_p) > top_p[:, None]
        sorted_p = sorted_p.masked_fill(drop, 0.0)
        probs = torch.zeros_like(probs).scatter_(-1, idx, sorted_p)

    sampled = torch.multinomial(probs, 1)[:, 0]
    return torch.where(temps == 0, greedy, sampled)
