"""
Usage (from repo root, after pip install -e .):
  python benchmarks/bench_baseline.py
"""

from __future__ import annotations

import argparse
import time

import torch

from gpu_kernel.baseline import rms_norm_naive


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def bench(fn, n_warmup: int, n_iter: int):
    for _ in range(n_warmup):
        fn()
    sync()
    t0 = time.perf_counter()
    for _ in range(n_iter):
        fn()
    sync()
    t1 = time.perf_counter()
    return (t1 - t0) / n_iter


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--seq", type=int, default=512)
    p.add_argument("--hidden", type=int, default=768)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--iters", type=int, default=50)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but not available")

    b, t, h = args.batch, args.seq, args.hidden
    x = torch.randn(b, t, h, device=device, dtype=torch.float16)
    w = torch.ones(h, device=device, dtype=torch.float16)

    def one():
        return rms_norm_naive(x, w)

    ms = bench(one, args.warmup, args.iters) * 1000
    print(f"device={device} dtype=fp16 shape=({b},{t},{h})")
    print(f"rms_norm_naive: {ms:.4f} ms/iter ({args.iters} iters after {args.warmup} warmup)")


if __name__ == "__main__":
    main()
