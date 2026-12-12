# Memory budget (experimental): run models that do not fit in RAM

`--mem-budget-mb N` lets llama.cpp run a model whose weights are larger than the memory you want to give it.
The weights that fit stay in RAM. The remaining layers are read from the model file on every pass, with
direct (uncached) I/O, while the previous layer is being computed.

Status: experimental.

- Tested on Windows 11 (x86-64, CPU only) with Llama-3.2-3B Q4_K_M under an artificial 950 MB memory cap.
- The Linux and macOS code paths are written but have not been compiled or run yet.
- Not yet run on a 70B model. The 70B figures below are estimates.

## Usage

    llama-cli -m model.gguf --mem-budget-mb 20000 -c 4096 -ub 64

| Control | Meaning |
|---|---|
| `--mem-budget-mb N` | Total memory budget in MiB for weights, context and runtime (0 = off). Also `LLAMA_ARG_MEM_BUDGET_MB`. |
| `llama_model_params::mem_budget_mb` | The same, for programs that use the library. |
| `LLAMA_MEM_BUDGET_MB` | The same budget from the environment, used when the parameter is 0. This is how `llama-bench` gets it. |
| `LLAMA_MEM_RESERVE_MB` | Part of the budget kept for the runtime outside weights and context (default 96). |
| `LLAMA_MEM_STATS_FILE` | File that receives the plan and the statistics. |

A budget implies `--load-mode dio`, no mmap and no weight repacking. It is CPU only.
A smaller context (`-c`) and micro-batch (`-ub`) leave more of the budget for resident layers.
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

Llama-3.2-3B Q4_K_M, Ryzen 5 7520U, 4 threads, NVMe drive at about 1,650 MiB/s, working set capped at 950 MB,
`llama-bench` tg128 with a q4_0 KV cache.

| Setup | Generation speed | Peak working set |
|---|---|---|
| mmap (default), thrashing | 0.30 tok/s | 950 MB |
| budget 950 MiB | 1.26 tok/s | 807 MB |
| budget 950 MiB, `-ub 16` | 1.33 tok/s | 916 MB |

- The generated text is identical to a normal run.
- The mmap run read 262,023 MiB through page faults to generate 128 tokens.
- Prompt processing is not slowed down (43 tok/s for a 512-token prompt), because a whole batch shares one
  pass over the layers.
- Generation speed is the read speed of the drive divided by the bytes streamed per token.
- Without a cap the same model generates about 10 tok/s. Streaming is a way to run a model that does not
  fit, not a way to make it fast.

Estimate, not measured: a 70B Q4_K_M model (about 40 GB) with a 20 GB budget streams roughly 25 GB per token.
That is about 15 s per token on a 1.6 GB/s drive and 4-5 s per token on a 5-7 GB/s drive.

## Limits

- One context per model. A second, larger context only produces a warning.
- An application eval callback (`cb_eval`) cannot be combined with a budget.
- `llama-bench` has no flag; set `LLAMA_MEM_BUDGET_MB`.
- The default runtime reserve was measured with `llama-bench` and `llama-completion` on one model.