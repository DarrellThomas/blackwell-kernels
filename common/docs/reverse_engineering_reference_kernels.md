# Reading the Reference Kernels: Ghidra, cuobjdump, Nsight

**Added 2026-10-14 (ops).** Use this before an optimization campaign against any
closed NVIDIA reference (cuDNN, cuBLAS, cuSPARSE, cuSOLVER, OptiX). We beat or
tie cuDNN's attention kernel without ever looking at it. Looking at it is cheaper
than another 12 experiments.

## Tools on this machine

| Tool | Where | Use it for |
|---|---|---|
| Ghidra 12.1.4 (source-built, Zen 4 tuned) | `/opt/ghidra`, `ghidra`, `analyzeHeadless` on PATH | Host-side C++: engine selection heuristics, knob tables, kernel-template text inside the runtime-compiled libraries |
| Ghidra MCP for Claude Code | servers `ghidra` (headless, pyghidra-mcp) and `ghidra-gui` (LaurieWired, needs CodeBrowser open) | Let the worker decompile and search a library from inside the loop |
| `cuobjdump` / `nvdisasm` | `/usr/local/cuda-13/bin` | Kernel inventory per arch, SASS, registers and smem per kernel for anything shipped as a cubin |
| Nsight Compute 2026.1 | `ncu` | The only way to see a kernel that is JIT-generated at runtime; also gives per-opcode instruction mix |

Ghidra has **no SASS processor module**. Ghidra reads the host side; `cuobjdump`
and `ncu` read the GPU side. Use both.

## Recipe

1. **Find the library PyTorch actually loads.** Several cuDNN copies live in
   venvs. The one that matters for sm_120 work is under
   `~/.local/lib/python3.12/site-packages/nvidia/cudnn/lib` (9.15.1, cu13).
   Confirm with `torch.backends.cudnn.version()`.

2. **Force the backend you think you are measuring.** PyTorch's default SDPA on
   sm_120 dispatches to its built-in FlashAttention-2, not cuDNN. Wrap the
   reference in `sdpa_kernel(SDPBackend.CUDNN_ATTENTION)`. Job-65's entire
   history before 2026-10-14 was measured against the wrong kernel because of
   this.

3. **Get the kernel name.** `torch.profiler` with `ProfilerActivity.CUDA`, take
   the top kernel. cuDNN names encode the design:
   `cudnn_generated_fort_native_sdpa_sm120_flash_fprop_f16_knob_3_64x64x64_4x1x1_cga1x1x1_kernel0_0`
   is runtime-generated (`fort_native`), sm_120, forward, fp16/bf16, knob set 3,
   64x64x64 tiles, 4x1x1 warp layout, no cluster.

4. **Inventory what ships as cubins.**
   ```
   cuobjdump --list-elf libcudnn_engines_precompiled.so.9 | grep -oE 'sm_[0-9]+a?' | sort | uniq -c
   cuobjdump -xelf all libcudnn_engines_precompiled.so.9     # extract, keep sm_120*
   cuobjdump -symbols <cubin> | grep STT_FUNC                 # kernel names
   cuobjdump -res-usage <cubin>                               # REG / SHARED per kernel
   ```
   cuDNN 9.15 ships 680 sm_120 cubins, but its sm_120 SDPA forward is **not**
   among them. If the name you got in step 3 is missing from the precompiled
   symbols, it is NVRTC-generated from `libcudnn_engines_runtime_compiled.so`.

5. **For a JIT-generated kernel, profile it instead of disassembling it.**
   ```
   ncu --kernel-name regex:'sdpa|flash' --launch-count 1 --metrics \
     launch__registers_per_thread,launch__shared_mem_per_block_dynamic,launch__block_size,\
     launch__grid_size,sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active,\
     smsp__inst_executed.sum,<stall metrics> python3 prof_target.py cudnn ...
   ncu --section InstructionStats --print-details all ...   # per-opcode mix
   ```
   Compare side by side with our kernel. The 2026-10-13 comparison found
   identical HMMA counts and a 2.7x gap in everything else. That is the kind of
   number that tells you where to look.

6. **For the host side, use Ghidra.** `libcudnn_heuristic.so` (55 MB) holds the
   engine-selection logic. `libcudnn_engines_runtime_compiled.so` (27 MB) holds
   the kernel templates and knob tables as data; strings and a headless import
   will find them. Headless import of the whole library takes a while; import
   once into `~/ghidra_projects/mcp` and the MCP server keeps it analyzed.

7. **Write down what you learned as a finding in `research.db`**, not just in
   the experiment description, so `msearch` can surface it for the next kernel.

## Worked example

`comfy_render/reports/2026-10-13-bwk-vs-cudnn-attention.md` with raw data in
`reports/data/2026-10-13/`. Summary of what the reference turned out to be:

| | ours (D=64) | cuDNN sm_120 |
|---|---|---|
| Warps per CTA | 4 | 9 (8 compute + 1 producer, inferred) |
| CTAs per SM | 4 | 1 |
| Q rows per CTA | 64 | 128 |
| Registers | 128 | 168 |
| Dynamic smem | 24 KB | 99 KB |
| Tensor pipe active | 84% | 93% |
| HMMA executed | 4.19 M | 4.19 M |
| Non-MMA instructions | 23.9 M | 8.9 M |

We win causal (finer tiles waste less of the diagonal; single-wave grids) and
lose non-causal (instruction overhead). Neither side splits KV, so FA2 beats
both 2x on single-head long sequences.

## Legal note

Reading a closed binary to learn how it performs, then writing your own kernel,
is ordinary interoperability work. Do not copy SASS or template text into our
source. Record what the kernel does, not how its code is written.
