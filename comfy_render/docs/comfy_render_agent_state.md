# Flash Attention — Optimization State (Job #65)

**Last updated:** 2026-10-20
**Status:** complete (halted — target met; exp19/exp20 follow-ups applied on user request 2026-10-20)
**Reference:** cuDNN 9.15.1 via `SDPBackend.CUDNN_ATTENTION` (forced; FA2 shown as 2nd column).
Everything before 2026-10-14 was measured against FA2 — see reports/2026-10-13-bwk-vs-cudnn-attention.md.

-----

## Current Performance (bench_comfy_render.py, GPU 1, commit after exp20)

| Slice | Start of session | Now |
|---|---|---|
| Primary B4H32N1024 D64 | 0.98x | 1.08x |
| Non-causal geomean (7) | 0.867x | 1.030x |
| Causal geomean (7) | 1.133x | 1.263–1.289x |
| All 14 | 0.991x | 1.140x |

Non-causal per config: B4H32N1024 1.08, B1H8N2048 1.02, B1H8N4096 1.01,
B8H16N4096 1.00, D128 B2H16N512 0.96, D128 B1H8N4096 1.09, D40 B1H12N1024 1.08.

-----

## Kept This Session (commits on watchdog/comfy_render/job-65-bwk)

- **exp11** D64: unrolled branchless tile loads (`cp.async` src-size zfill = 1 instr,
  hoisted per-thread offsets) + masking only on last-N / causal-diagonal tiles
  (CTA-uniform branch). Removed ~160 dynamic instr + 64 FSEL per tile. NC 0.867→0.91.
- **exp12** Same for D128/D40 via generic `load_tile64<DS,DG>`. NC →0.947.
- **exp17** Split-KV for D64 non-causal when `B*H*ceil(N/64) < 680` CTAs:
  `flash_attn_mma_d64<false,true>` (blockIdx.z = KV range, fp32 O + log2-sum-exp) +
  `split_combine_d64`. B1H8N2048/N4096 0.90→1.00x. NC →0.981.
- **exp18** `empty_like` instead of `zeros_like` for O (drops a memset kernel). NC →1.007.
- **exp19** exp16 L2 grid order rebased over split-KV (QFAST is the 3rd template param on D64,
  2nd on D40; split path keeps heads-fastest). NC →1.023, B8H16N4096 0.90→1.00x.
  Below the 2% bar on bench; applied on user request for the high-res workloads.
- **exp20** Split-KV for D128 non-causal (`flash_attn_mma_d128<CAUSAL,SPLIT,QFAST>`,
  combine generalized to `split_combine<D>`; D128 runs in natural-log domain so LSE is
  stored as `m*log2e + log2(l)`). Key finding: one D128 CTA (206 regs, 2 CTA/SM) nearly
  saturates an SM — 128 CTAs and 256 CTAs give the same TFLOPS — so the win is wave-tail
  balancing, not under-fill. S picked by cost model
  `ceil(CTAs*S/170) * (ceil(tiles/S)+1) * (1+0.02S)`, split only for >3% modelled gain.
  The naive "fill 340 slots" rule regressed B2H16N512 0.95→0.81x. Isolated: B1H8N4096
  466→394us (S=4), B1H8N2048 121→109us (S=3), the other 5 sweep shapes unchanged.
  NC →1.030 (+0.7%, below the 2% bar; applied on user request).

## Discarded (with reasons)

- **exp13** ldmatrix.x4 for K/V B-fragments: D64 slower (−5%), D128 +2%. LDSM count isn't the D64 limiter.
- **exp14** K+V double-buffer, one barrier/tile (32KB smem): occupancy 4→3 CTA/SM cancels barrier saving.
- **exp15** Br=128 / 8 warps (same per-warp code, 124 regs, 2 CTA/SM): wins only at >=4096 CTAs, loses on small grids.
- **exp16** L2-aware grid order (QFAST template, q-block fastest when K+V bytes > 96MB L2):
  +1.5% on bench geomean (below 2% bar) BUT **1.10–1.61x on large shapes**
  (B4H32N8192 16.6→10.4ms). Root cause: heads-fastest grid makes resident CTAs span every
  head, so K/V working set blows L2 and streams from DRAM. Must be a template param
  (runtime arg cost 2–15% on small shapes); unconditional swap hot-spots L2 slices on small grids.
  Patch: `docs/patches/exp16_l2_grid_order.patch` (historical; now applied as exp19).

## Profiling facts (ncu, B1H8N4096 D64 NC, after exp12)

- Instructions: bwk 54.1M vs cuDNN 56.2M — the 2.7x non-MMA gap from the report is gone.
- Tensor pipe active 86% vs cuDNN 96%. Barrier stall 25k vs 2.2k; short scoreboard 35k vs 14k.
- Loop hot path per 64 HMMA: 64 LDSM, ~70 FADD, 34 MUFU, 32 FMUL, 16 F2FP, few int ops.

## Next candidates (not done)

1. D128 B2H16N512 (0.96x): split can't help (256 CTAs x 8 tiles, already 1 wave). Needs a cheaper
   prologue/epilogue or a smaller register footprint for 3 CTA/SM.
2. Split-KV for causal low-parallelism (B1H1N16384 causal still 0.58x vs FA2 split-KV).
   The D128 wave-tail cost model may also pick better S for D64 than the current fill-680 rule.
3. Barrier stall reduction without losing occupancy (named-barrier arrive/wait split).
4. P-conversion precision to match cuDNN error profile (report §5).

-----

# Fused GroupNorm+Linear — Optimization State (Job #66)

**Last updated:** 2026-04-22
**Status:** hw_optimizing
**Goal:** >1.2x vs PyTorch GroupNorm+Linear across SD1.5/SDXL/Flux shapes

-----

## Current Performance

| Config | Custom (ms) | Ref (ms) | Speedup |
|--------|-------------|----------|---------|
| SD1.5 M=4096 C=320->320 (primary) | 0.048 | 0.154 | 3.19x |
| SD1.5 M=1024 C=320->320 | 0.023 | 0.048 | 2.06x |
| SD1.5 M=1024 C=640->640 | 0.030 | 0.066 | 2.21x |
| SDXL M=1024 C=1280->1280 | 0.052 | 0.087 | 1.68x |
| SDXL M=256 C=2560->2560 | 0.052 | 0.069 | 1.31x |
| Flux M=1024 C=3072->3072 | 0.236 | 0.280 | 1.18x |
| Flux M=256 C=3072->3072 | 0.092 | 0.105 | 1.14x |

GroupNorm-only: 2.2-5.5x vs PyTorch's F.group_norm

-----

## Architecture

**Strategy: Custom GroupNorm kernel + cuBLAS GEMM (torch::linear)**

The prior approach (hand-rolled MMA GEMM with on-the-fly normalization) was
2-5x slower than cuBLAS for C>=640, making fusion net-negative. Dropped the
custom GEMM entirely.

**GroupNorm kernel:**
- 1 block per row, 256 threads (8 warps)
- Warp-shuffle per-group reductions (no cross-warp sync for stats)
- 128-bit vectorized loads/stores (int4)
- Adaptive dispatch:
  - M >= 512: no-cache variant (stats from global, normalize from L2). One __syncthreads.
  - M < 512: cached variant (row in smem). Two __syncthreads.
- Smem: 256 bytes (no-cache) or C*2 + 256 bytes (cached)

**Linear:** torch::linear → cuBLAS, unbeatable for compute-bound GEMMs.

-----

## Experiments

| # | Description | Primary Speedup | Notes |
|---|-------------|-----------------|-------|
| Prior worker | Hand-rolled MMA GEMM | 0.87-1.00x | GEMM 2-5x slower than cuBLAS for C>=640 |
| v1 | Custom GN + cuBLAS (torch::addmm) | 2.70x | All positive except M=256 regressions |
| v1.1 | Switch to torch::linear | 2.33x | Fixed M=256 regressions |
| v2 | Adaptive dispatch (nocache/cached) | 3.19x | Best of both worlds for all M |

-----

## Key Architectural Decisions

1. **Dropped hand-rolled GEMM.** cuBLAS is unbeatable for large C (640+). The ~5us fusion
   saving from eliminating the intermediate write-read doesn't justify a 2-5x GEMM regression.
2. **torch::linear over torch::addmm.** F.linear uses a more optimized cuBLAS code path.
3. **Adaptive dispatch at M=512.** No-cache variant wins for large M (warm L2, one sync).
   Cached variant wins for small M (cold L2, avoid re-reading from global).
4. **Per-group warp reductions.** Each warp handles ceil(groups/8) groups with full warp
   shuffle — no shared memory cross-warp reduce needed.

-----

## Remaining Gaps

- Flux M=256 C=3072: 1.14x (below 1.2x target, GEMM-dominated, at theoretical limit)
- Flux M=1024 C=3072: 1.18x (borderline 1.2x, confirmed ~1.20x on some runs)
- Would need cuBLAS prologue fusion or cuBLASDx to improve further — both experimental on sm_120

-----

## Dead Ends

1. **Hand-rolled MMA GEMM with on-the-fly normalization** — 2-5x slower than cuBLAS for C>=640
2. **No-cache kernel for all M** — worse for M<512 with large C (cold L2 re-reads)
3. **torch::addmm** — less optimized cuBLAS path vs torch::linear
