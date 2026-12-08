# Single GPU setup and traces

This uses the OpenAI-compatible evolution loop directly: one vLLM server generates edits on one NVIDIA GPU, and the existing Python evaluator scores them on the CPU. It does not launch the original SLIME/SGLang/Ray training stack.

The starter model is `Qwen/Qwen2.5-Coder-1.5B-Instruct`. It is a small coding model for checking the setup, not a claim that it can reach the team's target F1. Use the same `--model` in both launchers if the team selects another model.

## Tests locally

From the repository root, install the Python dependencies in a CPU environment and run the anomaly-detection tests:

```bash
python3 -m venv .venv-hpml-cpu
source .venv-hpml-cpu/bin/activate
python -m pip install -e ./openevolve_adapted "openai==2.6.1" "wandb==0.31.3" "wandb-workspaces==0.4.14"
cd openevolve_adapted
python -m unittest discover -s examples/anomaly_detection/tests -v
```

The tests use temporary KPI fixtures, saved-format trace fixtures and a local mock HTTP server. They cover evaluator staging, deadlines, concurrent trace spans, the W&B report layout, and matching client and server batching settings. They require no CUDA, KPI downloads, W&B account or LLM API access.

## GPU VM and environment

Before installing Python packages, `nvidia-smi` must work. The driver must support the CUDA build used by the pinned vLLM wheel; vLLM's installation guide lists its requirements. The scripts and tests can be prepared before provisioning any paid VM.

On that VM, from the repository root, in a fresh environment:

```bash
nvidia-smi
sudo apt-get update
sudo apt-get install -y python3-venv python3-pip git
python3 -m venv .venv-vllm
source .venv-vllm/bin/activate
python -m pip install --upgrade pip
python -m pip install -r openevolve_adapted/examples/anomaly_detection/single_gpu/requirements-vllm.txt
python -m pip install -e ./openevolve_adapted
python -m pip check
```

vLLM, Transformers and the OpenAI SDK are pinned to make the version-specific flags explicit. This is a reproducible starting version, not a request to use the latest release. Let vLLM install its matching PyTorch/CUDA dependencies. Do not install the root repository's training requirements for this path.

Put the real `kpi_search.npz` and `kpi_search_labels.npz` in `openevolve_adapted/examples/anomaly_detection/data/`. Keep the held-out archive for the separate final scoring command. Data and outputs are already ignored.

## Diagnostic profile: two terminals on the same VM

The following commands are the later GPU check. The first launch downloads and loads the model; it may take several minutes. Both terminals start from `openevolve_adapted/` with `.venv-vllm` activated.

Terminal 1:

```bash
python examples/anomaly_detection/single_gpu/serve.py \
  --gpu 0 --profile-dir outputs/gpu_trace_smoke
```

Once the server says it is ready, terminal 2:

```bash
python examples/anomaly_detection/single_gpu/run.py \
  --mode profile --iterations 2 --budget-seconds 600 \
  --seed 42 --output outputs/trace_smoke
```

The client checks the served model and warms it up outside the evolution timer. It then evaluates the initial program, asks for up to two edits, and records:

| File | What it contains |
| --- | --- |
| `outputs/trace_smoke/loop_trace.json` | CPU spans from the controller and worker processes |
| `outputs/gpu_trace_smoke/*.pt.trace.json.gz` | vLLM's CPU/CUDA trace of the first generation call |
| `outputs/gpu_trace_smoke/server_launch.json` | Server command, profiler settings, software version and GPU information |
| `outputs/trace_smoke/resolved_config.yaml` | Exact evolution settings used in this run |
| `outputs/trace_smoke/run_metadata.json` | Seed, data hashes, termination state and profile completion state |

Open `loop_trace.json` and the vLLM GPU trace separately in [Perfetto](https://ui.perfetto.dev/). The client trace shows parent selection, database snapshots, prompt building, LLM waiting time, diff application, candidate evaluation, database updates and checkpoints. CUDA kernels appear in the vLLM trace. Do not add nested span durations together or interpret all client waiting time as GPU computation. No prompt text or API keys are added to trace events.

The profiler is enabled only for the first generation call across workers, and is stopped `--profile-seconds` (default 5) into that call or in a `finally` block, whichever comes first. The kernel trace therefore covers prefill and the first decode steps; the whole step is covered by the loop spans and the sampled GPU counters in `loop_trace.json`. The launcher attempts to stop it after a hard client timeout too. If the initial program already reaches the target, no LLM request runs and the launcher reports that a GPU profile was not produced. Use an empty output directory for each run.

Profiling changes latency. **Exclude diagnostic runs from speed comparisons.** If the model returns an invalid diff, the trace can still be valid; verify that the logs also show a successfully scored child before declaring evolution ready.

## Timing runs after the profile works

Stop the profiling server with Ctrl+C and restart it without `--profile-dir`:

```bash
python examples/anomaly_detection/single_gpu/serve.py --gpu 0
```

Then run one seeded trial (target and budget below are examples):

```bash
python examples/anomaly_detection/single_gpu/run.py \
  --mode benchmark --target-f1 0.85 --budget-seconds 3600 \
  --seed 42 --output outputs/reference_seed42
```

`benchmark` never uses the server-side CUDA kernel profiler. It does record the cheap loop spans and sampled GPU/vLLM counters (`loop_trace.json`, `trace_summary.json`, `traces/gpu_samples.csv`, `traces/vllm_metrics.csv`) unless `--no-trace` is passed; keep that choice the same across compared runs. The launcher records `time_to_target_seconds` when the controller confirms the target, using the same host's monotonic clock. The clock starts just before the evolution process launches, including client startup and the initial evaluation; model download, server startup, the fixed warmup, cleanup and held-out scoring are excluded. A target observed after the budget is a miss and has a null time to target. `wall_seconds_including_cleanup` is a separate diagnostic value.

A deadline gets the same 20-second cleanup allowance as Sonya's launcher, followed by process-group termination if needed. Timeout exit status is 124 even if cleanup exits normally. An iteration ceiling is only a safety limit. The team should keep the model/revision, prompts, data, target, budget, sampling settings and hardware fixed across comparisons, and use the same 2-3 seeds for each setup. Seeds reduce variation; they do not guarantee identical generated code. Use `--revision <model-commit>` in the server launcher to fix the model revision.

`run_baseline.sh` and `run_baseline_suite.sh` score each seed's best detector on the held-out set automatically, once, after that seed's run has ended and outside its budget. The archive is read from `HPML_HELDOUT_DATA` (default `<repository>/../time_series_data/kpi_heldout.npz`). Both scripts refuse to start if it is missing, unless `HPML_SKIP_HELDOUT=1`. The result is written to `seed_<N>/heldout.json` and appears as `heldout_f1` in `baseline_summary.json`; `heldout_evaluated` is true only when every seed was scored. The search never sees the archive or its score.

To score a detector by hand, or a suite that finished without held-out scores, from `openevolve_adapted/`:

```bash
python examples/anomaly_detection/score_heldout.py \
  --program outputs/reference_seed42/best/best_program.py \
  --data /absolute/path/to/kpi_heldout.npz \
  --output outputs/reference_seed42/heldout.json
# Then rebuild the suite's cross-seed table:
HPML_TARGET_F1=0.5 python examples/anomaly_detection/single_gpu/suite_summary.py outputs/<suite> 900 42 43 44
```

## What is on or off

These are explicit **starter settings**, not an assertion that every vLLM optimization is disabled. BF16 weights/KV and FlashAttention are already active. Before reporting a strict full-precision baseline, the team must choose a supported FP32 attention/model configuration and validate it separately, or define these features as fixed infrastructure in the baseline. This launcher does not provide or validate an FP32/ordinary-attention comparison.

| Feature | Starter setting | Control for later experiments |
| --- | --- | --- |
| Concurrent request batching | One sequence at a time | `--max-num-seqs 1`; increase alongside client workers to expose batching |
| Parallel evolution/evaluation | One worker | `evaluator.parallel_evaluations: 1`; in this repo a worker performs generation plus evaluation, so changing it changes both |
| Islands | One | `database.num_islands`; multiple islands do not imply multiple GPUs |
| Within-request KV cache | On | Fundamental to the selected vLLM generation path; there is no supported ordinary off switch here |
| Cross-request prefix cache | Off | `--no-enable-prefix-caching`; replace with `--enable-prefix-caching` |
| CUDA graphs | Off | `--enforce-eager`; enabling requires revisiting compilation/graph settings together |
| `torch.compile` | Off | `--compilation-config '{"level": 0}'`; V1 otherwise normally uses optimized compilation |
| Attention backend | FlashAttention | `VLLM_ATTENTION_BACKEND=FLASH_ATTN`; alternative backends require model/dtype/GPU compatibility checks |
| Chunked prefill | Off | `--no-enable-chunked-prefill`; replace with `--enable-chunked-prefill` |
| Weight precision | BF16, unquantized | Explicit `--dtype bfloat16`; an FP32 or quantized experiment needs a separately validated server setup |
| KV precision | BF16 | `--kv-cache-dtype auto` follows this model dtype; FP8 is a separate optimization |
| KV sizing | 90% GPU-memory allowance; 8192 total tokens | `--gpu-memory-utilization 0.90`, `--max-model-len 8192`; allowance includes model/runtime and is not all KV memory |
| Speculative decoding | Off | No `--speculative-config` is passed |
| Output/sampling | 4096 tokens, temperature 0.7, top-p 0.95 | Resolved YAML; these are fixed across comparisons |
| Evolution | Diff edits, population 1000 | Inherited from Sonya's configuration |
| LLM retries | No outer loop retries | Launcher sets `llm.retries: 0`; the OpenAI SDK still has its own default transport retries |

The 8192-token context includes prompt **and** output. Leave room for the 4096 output-token cap; if evolved code/prompts grow too large, choose a larger context and matching batched-token limit before fixing the experiment configuration.

Other possible experiments after identifying the bottleneck are CPU verifier data reuse, reducing repeated database snapshots, and avoiding excessive checkpoint/plotting work. Measure these first. Changing the model, token cap, population, prompts or acceptance logic also changes the search problem and should not be presented as a pure runtime optimization.

## Request batching experiment

`HPML_CONCURRENCY` sets both vLLM's `--max-num-seqs` and OpenEvolve's worker count. Its default of one reproduces the baseline setting. The suite defaults to the same seeds, 900 seconds per seed and a reporting target of search F1 0.50. Early stopping still requires F1 1.0.

```bash
# From the repository root, in the CPU environment above, print the actual server and client configuration.
HPML_CONCURRENCY=4 bash openevolve_adapted/examples/anomaly_detection/single_gpu/run_baseline_suite.sh --print-plan

# On the GPU VM, finish one configuration at a time on the same L4.
for concurrency in 1 2 4; do
  HPML_CONCURRENCY="$concurrency" bash openevolve_adapted/examples/anomaly_detection/single_gpu/run_baseline_suite.sh \
    "$PWD/openevolve_adapted/outputs/batching_${concurrency}"
done
```

Check sampled running requests to see whether the client actually fills the batch. Compare the same seed across settings using output tokens/s of loop wall time, valid candidates/hour, time to target and held-out F1. Report target hits out of three alongside the suite's median time to target with misses counted at the budget. Report the mean and sample standard deviation over seeds for throughput and both F1 scores when available. Use the same held-out archive for all settings. The next ablation is a separate FP8 weight run at concurrency one, followed by FP8 at the best BF16 concurrency, after a compatibility smoke test on the pinned vLLM version.

## Dashboard (Weights & Biases)

`upload_wandb.py` reads a finished suite and writes one W&B run per seed. Use a configuration label such as `baseline` or `bf16-batch-4`. An accompanying kernel profile becomes a separate W&B run. The uploader also works on an extracted archived suite. All processing takes place after the timed runs.

```bash
# From openevolve_adapted/, in the CPU environment above.
scripts=examples/anomaly_detection/single_gpu
suite="$PWD/outputs/baseline_suite_20261122_v2"  # or use the absolute path to the extracted suite
python "$scripts/upload_wandb.py" "$suite" --configuration baseline --dry-run
python "$scripts/upload_wandb.py" "$suite" --configuration baseline --offline --dir "$PWD/outputs/wandb-baseline"
python "$scripts/wandb_report.py" --entity local-preview --spec "$PWD/outputs/wandb-baseline/report.json"
```

The uploader recomputes metrics from archived traces where the run clock can be recovered. The headline output tokens/s divides completed tokens by traced loop wall time through the deadline. The per-request rate uses the sum of completed request seconds. The wall shares partition that window into LLM only, evaluation only, overlap and other time. Queue, prefill and decode come from vLLM's per-request histograms. The report presents both sets as grouped bars.

The report includes the target status for each seed. Crossing time appears only when observed. Held-out F1 appears only when the suite contains a score for its selected detector. The November 22 archive predates held-out scoring. You can use the CPU scoring command above to backfill it when the team's held-out archive is available, then export the runs.

To publish, use the W&B team and project selected by the group. Sync the offline runs or upload the original suite directly. Run the report command after the runs appear in the project.

```bash
entity=YOUR_WANDB_TEAM
project=thetaevolve-single-gpu
wandb login

wandb sync --entity "$entity" --project "$project" "$PWD"/outputs/wandb-baseline/wandb/offline-run-*
# Direct upload from the original suite is also supported.
# python "$scripts/upload_wandb.py" "$suite" --configuration baseline --entity "$entity" --project "$project"

python "$scripts/wandb_report.py" --entity "$entity" --project "$project" --publish
```

Open the printed report URL and use the report's Share menu. For a private project, grant the course staff the visibility required to read the underlying runs and verify access from a viewer account. Publishing the report creates a report in the named project and leaves project permissions unchanged.

W&B collects selected settings, metrics and per-run history. The uploader skips raw logs, launch commands, prompts and datasets. Upload the detector itself only when the group requests it, using `--include-best-program`. Direct uploads reject an existing run ID to protect its history. For a partially completed upload, use `--dry-run` to list IDs and repeat `--run-id` for the missing runs.

## References

- [vLLM 0.11.0 GPU installation](https://docs.vllm.ai/en/v0.11.0/getting_started/installation/gpu.html)
- [vLLM 0.11.0 profiling](https://docs.vllm.ai/en/v0.11.0/contributing/profiling.html)
- [vLLM 0.11.0 server arguments](https://docs.vllm.ai/en/v0.11.0/cli/serve.html)
- [Qwen model card and serving example](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct)
- [GCP GPU driver installation](https://cloud.google.com/compute/docs/gpus/install-drivers-gpu)
