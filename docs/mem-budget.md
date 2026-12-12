# Memory budget (experimental): run models that do not fit in RAM

`--mem-budget-mb N` lets llama.cpp run a model whose weights are larger than the memory you want to give it.
The weights that fit stay in RAM. The remaining layers are read from the model file on every pass, with
direct (uncached) I/O, while the previous layer is being computed.

## Status

Experimental, CPU only.

| Platform | State |
|---|---|
| Windows 11, x86-64 (MinGW GCC 16.2) | Built and tested with a 3B model under a 950 MB memory cap |
| Linux, x86-64 (Ubuntu 24.04, GCC 13.3) | Built without changes; 3B tests pass; a 70B model ran in 20,000 and 10,000 MiB |
| macOS | Code path written, not compiled or run yet |

## Usage

    llama-cli -m model.gguf --mem-budget-mb 20000 -c 4096 -ub 16

| Control | Meaning |
|---|---|
| `--mem-budget-mb N` | Total memory budget in MiB for weights, context and runtime (0 = off). Also `LLAMA_ARG_MEM_BUDGET_MB`. |
| `llama_model_params::mem_budget_mb` | The same, for programs that use the library. |
| `LLAMA_MEM_BUDGET_MB` | The same budget from the environment, used when the parameter is 0. This is how `llama-bench` gets it. |
| `LLAMA_MEM_RESERVE_MB` | Part of the budget kept for the runtime outside weights and context (default 96). |
| `LLAMA_MEM_STATS_FILE` | File that receives the plan and the statistics. |

A budget implies `--load-mode dio`, no mmap and no weight repacking.
A smaller context (`-c`) and micro-batch (`-ub`) leave more of the budget for resident layers.
On a machine with few cores, leave a core for the reader: on a 2-core VM, 2 compute threads were faster than 4.
If the budget cannot hold the minimum (tensors outside the layers, two layer slots, the context and the
reserve), loading stops with a message that states the minimum.

## How it works

1. Model load: tensors outside the transformer layers (embeddings, norms, output) are loaded. The layer
   tensors are only placed in two slots of one layer each; nothing is read for them yet.
2. Context creation: the KV cache and compute buffer sizes are known, so the streamer loads as many of the
   first layers as fit in the rest of the budget.
3. Every pass: the graph is computed layer by layer. While a layer runs from one slot, a reader thread fills
   the other slot with the next layer.

Source: `src/llama-direct-reader.*` (uncached, sector-aligned, zero-copy reads) and `src/llama-weight-streamer.*`.
## Measured

Generation speed is the read speed of the drive divided by the bytes streamed per token. The streamed runs
below match that figure closely, so the drive decides the speed.

### Llama-3.2-3B Q4_K_M (1.9 GB) on a Windows laptop, working set capped at 950 MB

Ryzen 5 7520U, 4 threads, NVMe drive at about 1,650 MiB/s, `llama-bench` tg128, q4_0 KV cache.

| Setup | Generation speed | Peak working set |
|---|---|---|
| mmap (default), thrashing | 0.30 tok/s | 950 MB |
| budget 950 MiB | 1.26 tok/s | 807 MB |
| budget 950 MiB, `-ub 16` | 1.33 tok/s | 916 MB |

The mmap run read 262,023 MiB through page faults to generate 128 tokens. Without a cap the same model
generates about 10 tok/s. Prompt processing is not slowed down (43 tok/s for a 512-token prompt).

### Llama-3.3-70B Q4_K_M (42.5 GB) on a free Kaggle CPU notebook (Linux)

2 cores / 4 threads, 30 GiB RAM, drive at about 242 MiB/s sustained, `llama-completion -c 512 -ub 16`.

| Setup | Time per token | Peak RSS | Read per token |
|---|---|---|---|
| mmap, `--no-repack`, 4 threads, no budget | 127.9 s | 26.4 GiB | roughly 24 GiB |
| budget 20000 MiB, 2 threads | 91.0 s | 19.4 GiB | 21,997 MiB |
| budget 10000 MiB, 2 threads | 132.5 s | 9.5 GiB | 32,070 MiB |

- All three runs produced the same text for every token they generated (9 to 13 tokens; each run was
  stopped at a 25 to 30 minute limit).
- This shows that a 42.5 GB model runs correctly inside the budget. It is not a usable speed: the drive is slow.
- The mmap run had the whole 30 GiB of the machine, so this is not an equal-memory comparison.
- Estimate, not measured: on a 3 GiB/s drive the 20000 MiB run would need about 7 s per token.

The 3B tests also pass on Linux: identical text at budgets of 950 and 3000 MiB (peak RSS 872 MiB at 950),
and a refusal at 300 MiB.

Comparing text: weight repacking changes floating-point rounding, so compare a budget run against a normal
run started with `--no-repack`.

## Limits

- One context per model. A second, larger context only produces a warning.
- An application eval callback (`cb_eval`) cannot be combined with a budget.
- `llama-bench` has no flag; set `LLAMA_MEM_BUDGET_MB`.
- The default runtime reserve was measured with `llama-bench` and `llama-completion` on one model.