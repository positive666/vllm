# Qwen4 QSA prefill on four H20 GPUs

This fork branch tests a TP4 extension to [vLLM #73675](https://github.com/vllm-project/vllm/pull/73675). The experiment is already applied. No patch, archived logs, credentials, or model files are needed from the original machine.

| Arm | Pinned Python source | Prefill behavior |
| --- | --- | --- |
| main | `6f7845a96382` | Upstream at the PR base |
| pr | `b298184d533e` | Shard indexer rows, gather indices, exchange Q and gate within each KV group |
| joint | `ea452a9a3f7b` | Send Top-K only to consumers, keep gates on their owners, use the communication layout directly |

The three new changes target TP4. On TP8 the existing grouped path still applies. This experiment covers Qwen4-35B-A3B-FP8, two KV heads, BF16 KV and indexer, single-node multiprocessing, and full/piecewise graphs. It does not enable speculative decoding.

## Run

Use a dedicated Linux checkout with at least five commits of branch history and four reserved, idle H20 GPUs. The benchmark runs on localhost port 18061. Use a trusted local checkpoint in an isolated environment because the launch enables remote model code. The scripts never download weights or rebuild vLLM.

```bash
git clone --single-branch --branch codex/qsa-h20-full --depth 5 \
  https://github.com/positive666/vllm.git qsa-h20
cd qsa-h20
```

Use a matching built CUDA environment with uv, NCCL, Git, Bash, GNU coreutils, setsid, curl and nvidia-smi. The launcher defaults to `.venv/bin/python` and the compiled extensions in `vllm/`. Use Python 3.13.13+ in the 3.13 series or 3.14.4+ for performance measurements. To reuse an existing compatible build, set these two absolute paths before starting.

```bash
export QSA_PYTHON=/path/to/build/.venv/bin/python
export QSA_NATIVE_DIR=/path/to/build/vllm
```

The native directory must contain the matching `_C*.so` files, compiled attention modules and generated Python dependencies. The three arms share that build and record extension hashes. If needed, follow the [GPU source setup](../../../docs/getting_started/installation/gpu.md) for the pinned checkout.

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3
export MODEL=/path/to/Qwen4-35B-A3B-FP8
bash benchmarks/kernels/qsa_h20/run.sh all
```

The first line prints a unique results directory. Set `QSA_OUTPUT_ROOT` to a writable directory outside Git before launch to keep results and compilation caches on a persistent volume. Without it the launcher uses the system temporary directory. Use an environment without an inherited `VLLM_API_KEY`.

| Mode | Work |
| --- | --- |
| `check` | Offline snapshot and hash checks, no GPU or model |
| `probe` | TP4 fixed-index equality and scored selection with CUDA graphs, no model |
| `route` | One instrumented server, real prompts, four-rank path checks |
| `ab` | Four clean starts in pr, joint, joint, pr order |
| `matrix` | Six clean starts in main, pr, joint, joint, pr, main order |
| `all` | Run probe, route and matrix in order |

## Interpret results

Read `changes.csv` first. Compare **joint vs pr** for the incremental gain and **joint vs main** for the whole stack. The last two columns report throughput changes separately for each paired start. Positive throughput and negative latency changes are favorable. Keep both runs and inspect thermal slowdown flags in the GPU logs. Use `comparison.csv` for absolute output tokens/s, TTFT p50/p95 and TPOT p95 in milliseconds. `comparison.json` records retrieval, full-text matches, temperature samples and all per-start statistics.

Each timed start warms up and measures 72 requests. The workload covers 1K, uncached 64K and 128K prompts, and 8K or 16K extensions of a cached 115,200-token prefix. Concurrency is one or four. Throughput divides total output tokens by wall time per workload. TTFT ends at the first streamed choices event. TPOT uses the elapsed interval from first to last choices event divided by the remaining output count.

Each start also checks 12 letter answers and 12 five-digit natural-stop replies. Repeated starts reuse the prompts. Compare fixed-length continuations against repeat runs of the same arm. Score ties can change the selected positions or their order. These synthetic retrieval checks cannot establish general model quality.

The diagnostic copy records directed index exchange and direct-layout local gating on all four ranks after server readiness. It has its own cache and is excluded from timing. Inspect the server logs if a path is missing or graph capture cannot be confirmed. Look for at least 4,096 prefill rows and a maximum sequence length of at least 65,536 in a step. The standalone probes use synthetic tensors. The return-only and ideal controls omit work for diagnosis and cannot be used as service timings.

AI assistance was used to prepare the experiment and validation scripts.
