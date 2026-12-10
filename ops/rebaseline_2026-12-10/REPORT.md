# Shelf re-baseline — 2026-12-10

Every project's benchmark script, run once each, sequentially, on GPU 1 (RTX 5090)
with the existing built extensions. PyTorch 2.10.0+cu130, cuDNN 9.15.1, driver
595.112.07. Raw logs are in this directory. Differences under 2% are noise.

"Recorded" is the figure in the factory DB / shelf README / STATUS.md before this run.

## Held up

| Kernel | Recorded | Now | Reference |
|---|---|---|---|
| GEMM FP8 @ 4096³ | 1.34x | 1.57x (1.15–2.04x across shapes) | cuBLAS |
| GEMM FP32 (BF16 MMA) @ 4096³ | 1.77x | 1.75x | cuBLAS |
| DGEMM FP64 ≥ 1024³ | 1.11–1.14x | 1.01–1.14x | cuBLAS |
| Batched GEMM BF16 | 1.44–1.82x | 1.80–3.07x | cuBLAS |
| SYRK BF16 / FP32 / FP64 @ 4096 | 1.70 / 2.13 / 2.12x | 1.75 / 1.87 / 2.15x | cuBLAS |
| TRMM BF16 / FP64 @ 4096 | 1.75 / 2.11x | 1.84 / 2.23x | cuBLAS |
| GEMV BF16 / FP64 | 1.75 / 1.03x | 1.98 / 1.04x | cuBLAS |
| DSYMM / DSYR2K / DSYMV | — | 1.13 / 1.12 / 1.53x | cuBLAS |
| DSYR / DROT | 7.17 / 17.28x | 5.80 / 5.72x | cuBLAS |
| swap_rows / permute_rows | 6.6–7.1 / 1.25–2.57x | 6.77–7.04 / 1.42–2.50x | cuBLAS |
| LU dgetrf N=4096 / 8192 | 1.13–1.15x | 1.17 / 1.09x | cuSOLVER |
| QR FP32 | 2.17x | 1.91x primary, 2.63–2.92x other shapes | cuSOLVER |
| QR FP64 | ≥1.0x | 1.00–1.32x | cuSOLVER |
| SpMV | 1.9x FP32 / 1.57x FP64 | 1.07–3.03x depending on format and density | cuSPARSE |
| Flash Attention BF16 (primary) | 1.76x | 1.76x | SDPA |
| Flash Attention FP8 (primary) | 2.33x | 2.44x | SDPA |
| MLA Attention forward | 1.33x | 1.36x primary, 1.23–1.92x | SDPA |
| Fused MLP | 1.08x | 1.06x primary, 1.03–1.71x | cuBLAS |
| Chess MDN loss backward | 10.5x | 10.55x (mlp_bwd 1.87x, conv2d_bwd 1.67x) | autograd |
| cuQuantum single gate Q=20 | 9.8x | 35x (2-qubit 47x, measure 4.9x, exp_z 6.5x) | PyTorch |
| comfy MHA (job 65) | NC 1.03x, causal ~1.27x | NC 1.032x, causal 1.290x, geomean 1.154x | cuDNN forced |
| comfy GroupNorm+Linear (job 66) | 1.14–3.2x | 1.09–3.05x; GroupNorm alone 2.81–5.67x | PyTorch |

## Shrank

| Kernel | Recorded | Now | Note |
|---|---|---|---|
| RMSNorm forward | 4.02x | 1.00–1.22x | The 4.02x was against torch.compile; this benchmark compares with eager PyTorch. Parity at 8k/16k rows. |
| Dot product (standalone project) | 1.55x | 0.98–1.04x | torch.dot now runs at ~92% of peak bandwidth; nothing left to win. |
| BLAS L1 FP32 dot / nrm2 / scal | 2.06 / 1.56 / 1.97x | 1.35 / 1.59 / 1.55x | |
| BLAS L1 FP64 ddot / dasum / idamax / dswap | 1.49–1.67 / 5.63 / 6.49 / 2.25x | 1.19 / 2.01 / 2.75 / 2.42x | cuBLAS reference got faster. |

## Below 1.0x on the shelf

| Kernel | Now | Note |
|---|---|---|
| GEMM BF16 | 0.82x @1024³, 0.96x @2048³, 0.98x @4096³, 0.90x @8192x4096x8192, 1.21x @4096x1024x4096 | Settles the STATUS.md discrepancy: the 1.57x / 1.84x there were wrong. BF16 loses on most shapes. |
| Batched GEMM FP8 B=64 128x64x64 | 0.93x | |
| TRMM BF16 N=512 K=256 | 0.83x | Wins at N=4096. Needs a size crossover to cuBLAS. |
| DGEMM 512³ | 0.54x | Needs a size crossover to cuBLAS. |
| Flash Attention BF16 v2, N=1024 D64 / D128 | 0.97x / 0.99x | Within noise of parity. |
| comfy MHA B2 H16 N512 D128 | 0.94x | Only config under 1.0x; tracked in job 75. |

## Parity (1.00x ± 2%)

TRSM (all precisions, cuBLAS delegation), DTRSM small, DTRMM N=512, batched GEMV,
batched DGEMM, DGER, DTRSV, DSCAL, SYRK BF16 N=512.
DTRSM N=4096 NRHS=4096 measured 1.20x and TRSM FP32 N=4096 1.05x.

## Not measured

- Cholesky FP64 (the recorded 0.90x @ N=4096): `bench_numerical.py` is a stub and
  `bench_cholesky_blocked.py` is an FP32 exploration (0.46–0.74x vs cuSOLVER), not
  the converged kernel. Job 22 has to build the benchmark first.
- MLA backward, RMSNorm backward, Octave stack: no standalone benchmark was run.
