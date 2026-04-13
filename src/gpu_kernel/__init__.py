"""GPU kernel playground: baseline PyTorch + future Triton kernels."""

from gpu_kernel.baseline import rms_norm_naive, rms_norm_reference_fp32

__all__ = ["rms_norm_naive", "rms_norm_reference_fp32"]
