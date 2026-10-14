# Copyright (c) 2026 Darrell Thomas. MIT License. See LICENSE file.
#
# Benchmark flash attention vs cuDNN SDPA and vs PyTorch FlashAttention-2.
#
# IMPORTANT: PyTorch's default F.scaled_dot_product_attention on sm_120
# dispatches to its built-in FlashAttention-2 kernel, NOT cuDNN. Every
# "vs cuDNN" number recorded before 2026-10-13 was actually vs FA2.
# This script forces the backend explicitly so the two are never confused:
#   ref  = SDPBackend.CUDNN_ATTENTION  (the primary reference, drives vs_ref)
#   fa2  = SDPBackend.FLASH_ATTENTION  (secondary column)
#
# Usage: CUDA_VISIBLE_DEVICES=1 PYTHONPATH=python python3 benchmarks/bench_comfy_render.py
#        add --json <path> to also write the full table as JSON

import argparse
import json
import sys
import torch
import torch.nn.functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend

sys.path.insert(0, "python")
from blackwell_kernels import flash_attention

device = "cuda"
dtype = torch.bfloat16

WARMUP = 20
TIMED = 100


def bench(fn, warmup=WARMUP, timed=TIMED):
    """CUDA-event timed, ms per call."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(timed):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / timed


def sdpa_with(backend, q, k, v, causal):
    def fn():
        with sdpa_kernel(backend):
            return F.scaled_dot_product_attention(q, k, v, is_causal=causal)
    return fn


def run_config(b, h, n, d, causal):
    q = torch.randn(b, h, n, d, device=device, dtype=dtype)
    k = torch.randn(b, h, n, d, device=device, dtype=dtype)
    v = torch.randn(b, h, n, d, device=device, dtype=dtype)
    custom = lambda: flash_attention(q, k, v, causal=causal)
    cudnn = sdpa_with(SDPBackend.CUDNN_ATTENTION, q, k, v, causal)
    fa2 = sdpa_with(SDPBackend.FLASH_ATTENTION, q, k, v, causal)

    ref32 = F.scaled_dot_product_attention(q.float(), k.float(), v.float(), is_causal=causal)
    err = (custom().float() - ref32).abs().max().item()

    out = dict(B=b, H=h, N=n, D=d, causal=causal, max_err=err,
               custom_ms=bench(custom), cudnn_ms=bench(cudnn))
    try:
        out["fa2_ms"] = bench(fa2)
    except RuntimeError as ex:  # FA2 may reject some head dims
        out["fa2_ms"] = None
        out["fa2_error"] = str(ex)[:80]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=None, help="write full results to this path")
    args = ap.parse_args()

    torch.manual_seed(0)
    print(f"Benchmarking on {torch.cuda.get_device_name()}")
    print(f"torch {torch.__version__}  cuDNN {torch.backends.cudnn.version()}  "
          f"reference = SDPBackend.CUDNN_ATTENTION (forced), secondary = FLASH_ATTENTION")
    print()

    # Primary config: B=4, H=32, N=1024, D=64 (GPT-2 style), non-causal
    primary = run_config(4, 32, 1024, 64, False)
    vs_ref = primary["cudnn_ms"] / primary["custom_ms"]
    vs_fa2 = primary["fa2_ms"] / primary["custom_ms"] if primary["fa2_ms"] else float("nan")

    # Required output lines for eval.sh
    print(f"primary_custom_ms: {primary['custom_ms']:.3f}")
    print(f"primary_vs_ref: {vs_ref:.2f}x")
    print(f"primary_vs_fa2: {vs_fa2:.2f}x")
    print(f"primary_max_err: {primary['max_err']:.4f}")

    configs = [
        ("B4 H32 N1024 D64", 4, 32, 1024, 64, False),
        ("B4 H32 N1024 D64 causal", 4, 32, 1024, 64, True),
        ("B1 H8 N2048 D64", 1, 8, 2048, 64, False),
        ("B2 H8 N2048 D64 causal", 2, 8, 2048, 64, True),
        ("B1 H8 N4096 D64", 1, 8, 4096, 64, False),
        ("B1 H8 N4096 D64 causal", 1, 8, 4096, 64, True),
        ("B8 H16 N4096 D64", 8, 16, 4096, 64, False),
        ("B2 H16 N512 D128", 2, 16, 512, 128, False),
        ("B2 H8 N2048 D128 causal", 2, 8, 2048, 128, True),
        ("B1 H8 N4096 D128", 1, 8, 4096, 128, False),
        ("B1 H8 N4096 D128 causal", 1, 8, 4096, 128, True),
        ("B1 H12 N1024 D40", 1, 12, 1024, 40, False),
        ("B2 H16 N4096 D40 causal", 2, 16, 4096, 40, True),
        ("B1 H1 N16384 D64 causal", 1, 1, 16384, 64, True),
    ]

    print(f"\n{'Config':<28} {'Custom':>9} {'cuDNN':>9} {'FA2':>9} {'vs cuDNN':>9} {'vs FA2':>8} {'max_err':>8}")
    print("─" * 86)
    rows = [primary]
    for name, b, h, n, d, causal in configs:
        r = run_config(b, h, n, d, causal)
        r["name"] = name
        rows.append(r)
        fa2 = f"{r['fa2_ms']:9.3f}" if r["fa2_ms"] else "      n/a"
        vfa2 = f"{r['fa2_ms'] / r['custom_ms']:7.2f}x" if r["fa2_ms"] else "     n/a"
        print(f"{name:<28} {r['custom_ms']:9.3f} {r['cudnn_ms']:9.3f} {fa2} "
              f"{r['cudnn_ms'] / r['custom_ms']:8.2f}x {vfa2} {r['max_err']:8.4f}")

    import math
    gm = lambda xs: math.exp(sum(map(math.log, xs)) / len(xs))
    sub = rows[1:]
    print("─" * 86)
    print(f"geomean vs cuDNN: {gm([r['cudnn_ms'] / r['custom_ms'] for r in sub]):.3f}x   "
          f"causal {gm([r['cudnn_ms'] / r['custom_ms'] for r in sub if r['causal']]):.3f}x   "
          f"non-causal {gm([r['cudnn_ms'] / r['custom_ms'] for r in sub if not r['causal']]):.3f}x")

    if args.json:
        meta = dict(torch=torch.__version__, cudnn=torch.backends.cudnn.version(),
                    gpu=torch.cuda.get_device_name(), reference="SDPBackend.CUDNN_ATTENTION")
        json.dump(dict(meta=meta, primary=primary, rows=rows), open(args.json, "w"), indent=1)
        print(f"wrote {args.json}")


if __name__ == "__main__":
    main()
