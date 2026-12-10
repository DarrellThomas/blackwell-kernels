# Blackwell Kernels — Status

Custom CUDA kernel factory for RTX 5090 (sm_120). DB-driven autonomous optimization loop. Results vs cuDNN/cuBLAS/cuSOLVER: see ops/rebaseline_2026-12-10/REPORT.md.

## Last Touched

2026-12-10 — Landed job 65/66 work on main, re-baselined every kernel, cleaned the factory DB, queued jobs 72–77 and the Octave backlog, restarted the factory.

## Progress

Current measured numbers for every kernel: `ops/rebaseline_2026-12-10/REPORT.md` (supersedes any figure quoted elsewhere).

### Shipped to Primitives Shelf (28 files, `verify-primitives.sh` clean)
- [x] GEMM: FP8 1.57x @ 4096³, FP32 1.75x, DGEMM 1.13x; **BF16 is 0.82–0.98x on most shapes**
- [x] SYRK / TRMM (BF16, FP32, FP64): 1.75–2.23x @ 4096; TRSM is still cuBLAS delegation (job 76)
- [x] BLAS L1/L2, batched GEMM/GEMV, permute/swap
- [x] LAPACK: LU 1.09–1.17x, QR 1.9–2.9x FP32 / ≥1.0x FP64
- [x] SpMV 1.07–3.0x
- [x] MLA Attention forward 1.36x SDPA + backward (correct, slow; job 73)

### Merged, awaiting test suites before shipping
- [-] Multi-Head Attention (job 65) — vs forced cuDNN 9.15: non-causal 1.03x, causal 1.29x, geomean 1.15x
- [-] GroupNorm + Linear (job 66) — 1.09–3.05x PyTorch; GroupNorm alone 2.8–5.7x
- Both stopped at the `tests_writing` gate: stress, corner, security and accuracy suites are missing.

### Queued in the factory
- mla_attention: job 72 BTHD layout (OpenMythos blocker) → job 73 tiled backward
- comfy_render: 65/66 test suites → 67 weight streaming → 68 Conv2d+GroupNorm → 74 ComfyUI node + Windows build → 75 barrier-stall follow-up
- linalg: job 76 real TRSM → 77 parity-kernel sweep
- numerical: job 22 DPOTRF rebuild (needs an FP64 benchmark first)
- octave-gpu: jobs 40–43, 48, 47, 53 (dlange norms, det, eig, pinv)

### Factory Infrastructure
- [x] factory_brain.py — SQLite DB + HTTP API (port 8421) + job state machine
- [x] watchdog.sh — bash coordinator; worker list is the `LOOPS` array (workers `--model opus`, researcher `--model sonnet`)
- [ ] Python watchdog (`watchdog_main.py`) — written, never run in production

## Blocked / Waiting

- Jobs 52, 62, 63, 69 are stuck at the shipping gate ("invalid shipping plan": they need a single `.cu` source_file or to be reclassified as algorithm jobs).
- Windows binaries for the ComfyUI node cannot be built on this host.

## Key Files

| File | What |
|------|------|
| `.claude/CLAUDE.md` | Factory reference: architecture, DB schema, job state machine |
| `common/memory/factory_brain.py` | THE BRAIN: DB CLI + HTTP API + job state machine (4,509 LOC) |
| `common/scripts/watchdog.sh` | Autonomous coordinator: gates, research, worker restarts |
| `common/claude/04_HARD_WON_LESSONS.md` | Optimization playbook (24.8 KB) |
| `.claude/phase_context.md` | Autokernel loop workflow, bottleneck quick-ref |
| `comfy_render/csrc/comfy_render/flash_attn_sm120a.cu` | Production attention kernel (1,283 LOC) |
| `gemm/csrc/gemm/bf16_gemm_sm120.cu` | GEMM reference kernel (456 LOC) |
| `common/csrc/primitives/MANIFEST.json` | Shipped kernels registry (25 entries) |
| `common/memory/research.db` | Research knowledge base (56 MB SQLite) |

## Stats

- **Remote:** `origin` = `git@github.com:DarrellThomas/blackwell-kernels.git` (private); kernel worktrees live in the separate `main/` repo (`backup` remote = blackwell-kernels-dev)
- **Build requires:** `CUDA_HOME=/usr/local/cuda-13`
- **GPU:** RTX 5090 sm_120 (CUDA_VISIBLE_DEVICES=1)
