# bwk Flash Attention vs NVIDIA cuDNN 9.15 on RTX 5090

**Date:** 2026-10-13
**Kernel under test:** `/data/src/bwk/comfy_render/csrc/comfy_render/flash_attn_sm120a.cu` (job-65, commit a52601c lineage)
**Reference:** cuDNN 9.15.1.9 (cu13) as loaded by PyTorch 2.10.0+cu130, forced via `SDPBackend.CUDNN_ATTENTION`
**Secondary reference:** PyTorch's built-in FlashAttention-2 (`SDPBackend.FLASH_ATTENTION`)
**Hardware:** RTX 5090, 170 SMs, sm_120, driver 595.91 kernel / 595.99 userspace (NVML mismatch, CUDA unaffected), GPU index 1
**Raw data:** `h2h.json`, `h2h_sweep2.json`, `ncu_inst_*.txt` in `/data/src/bwk/comfy_render/reports/data/2026-10-13/`

---

## 1. Verdict

Across 34 configurations the two are a statistical tie overall, with a clear split by workload:

| Slice | Geomean bwk speedup vs cuDNN | Reading |
|---|---|---|
| All 34 configs | 0.99x | tie |
| Causal (17) | 1.06x | bwk ahead |
| Non-causal (17) | 0.92x | cuDNN ahead |
| Configs where bwk >= cuDNN | 16 of 34 | |

bwk's best wins are causal attention at D=64 and D=128 with sequence length 2048 to 4096, where it beats cuDNN by 13 to 20 percent and PyTorch's Flash kernel by 20 to 60 percent. Its worst losses are non-causal attention at moderate size, where it runs at 83 to 85 percent of cuDNN, and single-head very long sequences, where neither bwk nor cuDNN splits the KV dimension and PyTorch Flash wins by 2x.

Both are numerically correct. bwk's max error is about 2 to 4x larger than cuDNN's on non-causal inputs, still within the project's tolerance.

---

## 2. Two findings that change how past results should be read

### 2.1 The "cuDNN" baseline in bwk's history was actually FlashAttention-2

PyTorch's default `scaled_dot_product_attention` on sm_120 dispatches to its built-in FlashAttention-2 kernel, not cuDNN. Timings for the default path match the FLASH backend exactly and differ from the CUDNN backend:

| B2 H8 N2048 D64 | DEFAULT | CUDNN | FLASH |
|---|---|---|---|
| non-causal | 0.119 ms | 0.116 ms | 0.119 ms |
| causal | 0.117 ms | 0.086 ms | 0.119 ms |

`bench_comfy_render.py` calls the default path, so every "x cuDNN" number in the commit log and factory DB for job-65 is really "x PyTorch FA2". The real cuDNN is faster than FA2 on causal workloads by up to 28 percent, which is why the 1.17x and 1.05x figures in STATUS.md shrink to roughly 1.0x in this report. The kernel did not get slower. The bar moved.

**Action:** benchmark must wrap the reference in `sdpa_kernel(SDPBackend.CUDNN_ATTENTION)` and report FA2 as a second column.

### 2.2 cuDNN's sm_120 attention kernels are generated at runtime, not shipped

cuDNN 9.15 ships 680 sm_120 cubins in `libcudnn_engines_precompiled.so`, but none of them is an SDPA forward kernel. The only sm_120 attention symbols in the precompiled library are the `fmha_reduce_head_*` split-K reducers. The kernel PyTorch actually runs is

```
cudnn_generated_fort_native_sdpa_sm120_flash_fprop_f16_knob_3_64x64x{64,128}_4x1x1_cga1x1x1_kernel0_0
```

whose name only appears in `libcudnn_engines_runtime_compiled.so`. NVIDIA builds the Blackwell-consumer attention kernel with NVRTC at first use from a template plus a knob set. Consequences:

- There is no cubin to disassemble offline. Its behavior has to be read through Nsight Compute, which is what this report does.
- A Ghidra pass on `libcudnn_engines_runtime_compiled.so` (27 MB) would find the CUDA C++ template text and the knob table. That is the real "decompile cuDNN" target if we want to see the source-level structure. Not done here.

Architecture histogram of the precompiled library, for reference: sm_100 972, sm_120 680, sm_80 637, sm_75 451, sm_86 353, sm_90a 288, sm_90 274, sm_121 99. sm_120 is a first-class target in 9.15.

---

## 3. Head-to-head results

Times are per call, CUDA-event timed, 20 warmup, 100 iterations, BF16 inputs, no mask tensor. TFLOPS uses 4·B·H·N²·D (halved for causal) against the 209.5 TFLOPS BF16 dense peak.

### 3.1 Original bwk configs plus common shapes

| Config | bwk ms | cuDNN ms | FA2 ms | bwk/cuDNN | bwk/FA2 |
|---|---|---|---|---|---|
| B4 H32 N1024 D64 full | 0.206 | 0.202 | 0.203 | 0.98x | 0.98x |
| B4 H32 N1024 D64 causal | 0.123 | 0.123 | 0.132 | 1.00x | 1.07x |
| B1 H8 N2048 D64 full | 0.069 | 0.058 | 0.063 | 0.83x | 0.91x |
| B1 H8 N2048 D64 causal | 0.061 | 0.058 | 0.063 | 0.95x | 1.03x |
| B2 H8 N2048 D64 full | 0.136 | 0.116 | 0.119 | 0.85x | 0.88x |
| B2 H8 N2048 D64 causal | 0.074 | 0.086 | 0.119 | **1.16x** | **1.60x** |
| B1 H8 N4096 D64 full | 0.263 | 0.220 | 0.230 | 0.84x | 0.88x |
| B1 H8 N4096 D64 causal | 0.149 | 0.169 | 0.233 | **1.13x** | **1.56x** |
| B8 H16 N4096 D64 full | 3.141 | 2.596 | 2.544 | 0.83x | 0.81x |
| B8 H16 N4096 D64 causal | 1.519 | 1.375 | 1.398 | 0.91x | 0.92x |
| B2 H16 N512 D128 full | 0.033 | 0.028 | 0.031 | 0.84x | 0.94x |
| B2 H16 N512 D128 causal | 0.029 | 0.029 | 0.029 | 1.02x | 1.03x |
| B2 H8 N2048 D128 full | 0.237 | 0.199 | 0.227 | 0.84x | 0.96x |
| B2 H8 N2048 D128 causal | 0.150 | 0.181 | 0.182 | **1.20x** | **1.21x** |
| B1 H8 N4096 D128 full | 0.512 | 0.435 | 0.479 | 0.85x | 0.93x |
| B1 H8 N4096 D128 causal | 0.277 | 0.331 | 0.339 | **1.20x** | **1.22x** |
| B1 H12 N1024 D40 full | 0.034 | 0.031 | 0.039 | 0.91x | 1.17x |
| B1 H12 N1024 D40 causal | 0.031 | 0.031 | 0.029 | 0.99x | 0.95x |
| B2 H16 N4096 D40 full | 0.696 | 0.775 | 0.795 | **1.11x** | **1.14x** |
| B2 H16 N4096 D40 causal | 0.379 | 0.438 | 0.483 | **1.16x** | **1.28x** |

### 3.2 Extended sweep (parallelism extremes)

| Config | bwk ms | cuDNN ms | FA2 ms | bwk/cuDNN | bwk/FA2 |
|---|---|---|---|---|---|
| B1 H4 N2048 D64 full | 0.046 | 0.057 | 0.040 | 1.24x | 0.87x |
| B1 H4 N2048 D64 causal | 0.046 | 0.058 | 0.029 | 1.25x | 0.62x |
| B1 H8 N8192 D64 full | 0.843 | 0.870 | 0.903 | 1.03x | 1.07x |
| B1 H8 N8192 D64 causal | 0.465 | 0.491 | 0.578 | 1.06x | 1.24x |
| B4 H8 N8192 D64 full | 2.774 | 2.752 | 2.647 | 0.99x | 0.95x |
| B4 H8 N8192 D64 causal | 1.416 | 1.395 | 1.427 | 0.99x | 1.01x |
| B1 H8 N8192 D128 full | 1.518 | 1.602 | 1.729 | 1.05x | 1.14x |
| B1 H8 N8192 D128 causal | 0.794 | 0.866 | 0.946 | 1.09x | 1.19x |
| B16 H16 N1024 D64 full | 0.377 | 0.369 | 0.374 | 0.98x | 0.99x |
| B16 H16 N1024 D64 causal | 0.233 | 0.238 | 0.248 | 1.02x | 1.06x |
| B1 H16 N1024 D128 full | 0.068 | 0.058 | 0.064 | 0.84x | 0.93x |
| B1 H16 N1024 D128 causal | 0.058 | 0.061 | 0.062 | 1.06x | 1.08x |
| B1 H1 N16384 D64 full | 0.535 | 0.435 | 0.417 | 0.81x | 0.78x |
| B1 H1 N16384 D64 causal | 0.468 | 0.445 | 0.239 | 0.95x | **0.51x** |

Peak achieved: bwk 198 TFLOPS (94.6 percent of peak) at B4 H8 N8192 D64 non-causal. cuDNN 212 TFLOPS and FA2 216 TFLOPS at B8 H16 N4096 D64, slightly above the nominal 209.5 figure, which means the clock was boosting past the spec used for that number.

---

## 4. What the profiler says the two kernels are

Nsight Compute 2026.1.1, one launch each, B2 H8 N2048 D64.

| Metric | bwk D=64 | cuDNN D=64 | bwk D=128 (causal, N4096) | cuDNN D=128 |
|---|---|---|---|---|
| Block size (threads) | 128 (4 warps) | 288 (9 warps) | 128 | 288 |
| Registers / thread | 128 | 168 | 184 | 168 |
| Dynamic smem / block | 24.0 KB | 99.0 KB | 48.0 KB | 99.0 KB |
| CTAs per SM | 4 | 1 | 2 | 1 |
| Resident warps per SM | 16 | 9 | 8 | 9 |
| Q rows per CTA | 64 | 128 | 64 | 128 |
| Grid (this config) | 512 | 256 | 512 | 256 |
| Tensor pipe active | 84.2% | 93.0% | 80.4% | 90.0% |
| SM throughput | 64.3% | 69.2% | 61.3% | 52.2% |
| Instructions executed | 43.95 M | 28.57 M | 69.77 M | 43.72 M |
| L1 throughput | 27.9% | 18.9% | 25.8% | 13.7% |
| L2 throughput | 29.1% | 16.5% | 29.2% | 13.2% |
| DRAM throughput | 4.8% | 5.4% | 4.8% | 4.2% |
| Top stall | math pipe throttle 4.87 | math pipe throttle 6.02 | math throttle 3.76 | math throttle 8.88 |
| Second stall | wait 1.64 | wait 1.84 / long scoreboard 1.30 | wait 1.62 | wait 2.54 / long sb 2.04 |

Same config, causal: bwk 90.5 µs vs cuDNN 98.7 µs. cuDNN's tensor pipe stays at 87 percent active but its SM throughput drops to 49 percent, bwk's to 56 percent.

### 4.1 cuDNN's design, as inferred

One fat CTA per SM: 9 warps, 128 query rows, 99 KB of shared memory, 168 registers. The 9th warp and the long-scoreboard stall profile point to a producer/consumer split where one warp streams K and V through shared memory while eight compute warps run MMA. It executes 35 percent fewer instructions than bwk for identical math. The HMMA count is identical in both kernels at 4,194,304, so the entire gap is non-tensor overhead: bwk issues 23.9 M non-MMA instructions versus cuDNN's 8.9 M, a 2.7x difference. That is address arithmetic, shared-memory loads, softmax scalar work and synchronization.

### 4.2 bwk's design, and why it wins where it wins

Four small CTAs per SM, 64 query rows each, 24 KB smem, 128 registers. It has 16 resident warps to cuDNN's 9, so it hides latency through occupancy rather than through a dedicated producer warp. Two consequences:

**Causal diagonal handling.** With a 64-row Q tile and 64-column K tile, the masked-out work on the diagonal block is a quarter of what a 128-row tile wastes. cuDNN's 128-row tile does more throwaway MMA on causal inputs. This is the main reason bwk leads on causal by 13 to 20 percent at N 2048 to 4096.

**Wave quantization.** cuDNN launches 256 CTAs for B2 H8 N2048 on 170 SMs at one CTA per SM: 1.51 waves, so the second wave runs at half occupancy. bwk launches 512 CTAs into 680 slots: 0.75 waves, one pass, every CTA resident at once. Where cuDNN's wave count is fractional and small, bwk's finer granularity wins. Where the grid is 12 to 24 waves (B8 H16 N4096), the tail is amortized, per-tile efficiency dominates, and cuDNN's lower instruction count carries it to a 9 to 17 percent lead.

**Where bwk loses outright.** Non-causal at moderate size, consistently 83 to 85 percent. Here there is no diagonal to exploit and the 2.7x non-MMA instruction overhead is the whole story. Also B1 H1 N16384: 256 CTAs can't fill 680 slots, and neither bwk nor cuDNN splits KV. FA2's split-KV kernel runs that case in half the time.

### 4.3 D=40

bwk pads D=40 to 64 and runs the D=64 MMA path. cuDNN also picks its 64x64x64 kernel for D=40. At N=4096 bwk leads by 11 to 16 percent; at N=1024 it trails by up to 9 percent. Padding is the same strategy on both sides, so this is the wave and tile story again.

---

## 5. Numerical accuracy

Max absolute error versus an FP32 reference, worst case over all 34 configs:

| Implementation | Max error | Typical non-causal | Typical causal |
|---|---|---|---|
| bwk | 0.0135 | 0.002 to 0.005 | 0.008 to 0.013 |
| cuDNN | 0.0099 | 0.0005 to 0.002 | 0.007 to 0.010 |
| FA2 | 0.0099 | 0.0005 to 0.002 | 0.007 to 0.010 |

cuDNN and FA2 produce bit-identical error profiles, which suggests they share the same accumulation and P-conversion scheme. bwk is 2 to 4x less precise on non-causal inputs. The likely cause is converting P to BF16 for the P·V MMA with a rounding mode or a rescale ordering that differs from theirs. Still inside the test's atol 0.02 / rtol 0.05, but worth a look if the kernel is going to be used for training.

---

## 6. Recommendations, in priority order

1. **Fix the benchmark reference.** Force `SDPBackend.CUDNN_ATTENTION` and add an FA2 column. Re-baseline job-65 in the factory DB so the autokernel loop stops optimizing against the wrong target. The DB currently records 1.17x at D=40 and 1.05x at D=128 that are really ~1.0x against real cuDNN.
2. **Attack the non-MMA instruction count.** 23.9 M versus 8.9 M for identical tensor work is the single largest gap and it costs 15 percent across every non-causal shape. Candidates: fewer shared-memory round trips for K (the kernel still uses manual scalar K loads per the Phase 2 notes), fewer address recomputations in the inner loop, and a leaner softmax rescale. ncu's per-opcode tables in `ncu_inst_bwk.txt` have the breakdown.
3. **Add a split-KV path for low-parallelism shapes.** Any config with B·H·ceil(N/64) below about 680 CTAs leaves SMs idle. FA2's split-KV kernel beats bwk 2x at B1 H1 N16384 causal and 1.6x at B1 H4 N2048. This is a dispatch rule plus a reduce kernel, not a rewrite.
4. **Consider a 128-row non-causal variant with a producer warp.** The existing `flash_attn_mma_d64_br128` kernel at 253 registers is the start of this, but it is register-bound to one CTA per SM. cuDNN gets there with 168 registers by giving the loads to a separate warp instead of inlining them. Keep the 64-row kernel for causal, where it already wins.
5. **Look at P conversion precision.** Match cuDNN's error profile before using this kernel in a training loop.

---

## 7. Method notes and caveats

- GPU 1 was otherwise idle. GPU 0 runs ComfyUI for another user and was not used.
- The NVIDIA kernel module is 595.91 and the userspace libraries are 595.99. NVML is broken by this, so nvidia-smi fails, but CUDA, PyTorch and Nsight Compute all work. A reboot would clear it.
- Clocks were not locked during the timing runs. Nsight Compute locks them during profiling, so profile durations are not directly comparable to the benchmark timings and are not used that way here.
- All three implementations were called through PyTorch with the same tensors, same seed, same warmup, in the same process. Each timing is 100 back-to-back launches between CUDA events.
- The cuDNN kernel inventory came from `cuobjdump --list-elf`, `-xelf`, `-symbols` and `-res-usage` on the 9.15.1.9 libraries under `~/.local/lib/python3.12/site-packages/nvidia/cudnn/lib`. 11,946 sm_120 and sm_121 kernel symbols in total across the precompiled, runtime-compiled and adv libraries.
- Ghidra was not needed for this comparison because the kernel of interest is generated at runtime and its host-side selection logic is not where the performance difference lies. The one Ghidra follow-up worth doing is extracting the sm_120 flash_fprop template source from the runtime-compiled library.
