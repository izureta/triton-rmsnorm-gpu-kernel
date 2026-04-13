"""
Naive RMSNorm in pure PyTorch — baseline for later Triton/CUDA kernels.

RMSNorm (e.g. Llama-style): for x shaped (*, D) and weight (D,),
  rms = sqrt(mean(x^2) + eps)   along last dim
  y = x / rms * weight
Equivalently: y = x * rsqrt(mean(x^2) + eps) * weight
"""

from __future__ import annotations

import torch


def rms_norm_naive(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """
    Elementwise ops only — typical baseline (multiple kernel launches, extra memory).

    Args:
        x: (*, hidden_size)
        weight: (hidden_size,) same device/dtype as x expected
        eps: numerical stability
    """
    if x.shape[-1] != weight.shape[0]:
        raise ValueError(
            f"last dim of x ({x.shape[-1]}) must match weight ({weight.shape[0]})"
        )
    variance = x.pow(2).mean(dim=-1, keepdim=True)
    x_norm = x * torch.rsqrt(variance + eps)
    return x_norm * weight


def rms_norm_reference_fp32(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """
    Same math in float32, then cast back — use as correctness oracle for fp16/bf16.
    """
    dtype = x.dtype
    xf = x.float()
    wf = weight.float()
    variance = xf.pow(2).mean(dim=-1, keepdim=True)
    out = xf * torch.rsqrt(variance + eps) * wf
    return out.to(dtype)


def rms_norm_torch_api(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """
    torch.nn.functional.rms_norm if available (PyTorch 2.4+), else falls back to naive.
    """
    if hasattr(torch.nn.functional, "rms_norm"):
        return torch.nn.functional.rms_norm(x, (x.shape[-1],), weight, eps)
    return rms_norm_naive(x, weight, eps)
