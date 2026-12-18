"""Small element-wise ops, fused into single GPU kernels with torch.compile.

For a 0.5B model each decode step is made of ~35 kernels per layer, and most
of them are tiny element-wise ops (casts, squares, means, multiplies, adds).
Each kernel costs a few microseconds just to start, even inside a CUDA
graph. torch.compile turns each function below into ONE generated (Triton)
kernel. The big matrix multiplies are left to cuBLAS.

Needs Triton. On Windows that's the community `triton-windows` package. If
it's missing, or MINI_VLLM_COMPILE=0, the plain PyTorch versions run instead
(same results, just more kernels).
"""

import os

import torch
import torch.nn.functional as F


def _compile_enabled() -> bool:
    if os.environ.get("MINI_VLLM_COMPILE", "1") == "0":
        return False
    try:
        import triton  # noqa: F401
    except ImportError:
        return False
    return True


COMPILE = _compile_enabled()
if COMPILE:
    # Many (batch, context) shapes get captured; don't give up recompiling.
    torch._dynamo.config.cache_size_limit = 128


def maybe_compile(fn):
    return torch.compile(fn, dynamic=True, fullgraph=True) if COMPILE else fn


@maybe_compile
def rms_norm(x, weight, eps: float):
    dtype = x.dtype
    xf = x.float()
    xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return weight * xf.to(dtype)


@maybe_compile
def add_rms_norm(x, residual, weight, eps: float):
    """(x + residual, rms_norm(x + residual)) in one kernel."""
    s = x + residual
    dtype = s.dtype
    sf = s.float()
    sf = sf * torch.rsqrt(sf.pow(2).mean(-1, keepdim=True) + eps)
    return s, weight * sf.to(dtype)


def _rotate_half(x):
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


@maybe_compile
def apply_rope(q, k, cos, sin):
    return q * cos + _rotate_half(q) * sin, k * cos + _rotate_half(k) * sin


@maybe_compile
def silu_mul(gate_up, n: int):
    gate, up = gate_up.split(n, dim=-1)
    return F.silu(gate) * up


@maybe_compile
def masked_softmax(scores, mask, scale: float, out_dtype: torch.dtype):
    s = scores.float() * scale
    s = s.masked_fill(~mask, float("-inf"))
    return s.softmax(-1).to(out_dtype)
