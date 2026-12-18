# HPML Final Project: Profiling and Optimizing LLM-Driven Evolutionary Search for Time-Series Anomaly Detection

> **Course:** COMS 6998 High Performance Machine Learning, Columbia University
> **Semester:** Fall 2026
> **Instructor:** Dr. Kaoutar El Maghraoui

This repository is a fork of [ThetaEvolve](README_thetaevolve.md). The original project README is kept in [`README_thetaevolve.md`](README_thetaevolve.md). Our work is under [`openevolve_adapted/examples/anomaly_detection/`](openevolve_adapted/examples/anomaly_detection/).

---

## Team Information

- **Team ID:** 40
- **Members:**
  - Sonya Deng (sd4015, GitHub: @sonya0706): Candidate evaluator and F1 validation, GPU profiling interpretation, end-to-end results analysis, and final presentation
  - Haven Qin (hq2230, GitHub: @qinhaven): GPU infrastructure, baseline experiments, quantization analysis, performance validation and final report
  - Alessandro Sayad (as8116, GitHub: @sandro7202004): Single-GPU vLLM infrastructure, quantization experiments, GPU profiling, and Weights & Biases experiment tracking.
  - Patrick Shea (pbs2119, GitHub: @p-shea14): experiment design, forecast data, baseline runs, batch-size sweep and profiling

### Contribution Statements

- **Sonya Deng:** I worked on the candidate evaluation and F1 validation pipeline (`evaluator_modular.py`, `verify.py`) and developed analysis scripts to process experimental results and compare inference performance with end-to-end search quality. I interpreted GPU profiling results and contributed to the Baseline Profiling and Bottleneck Analysis, Optimization I: Request Batching, and Discussion sections of the final report. I worked on the final presentation.
- **Haven Qin:** I supported the GPU infrastructure setup on GCP and the baseline experiments. I analyzed the quantization results using `per_seed.csv` and `aggregate.csv`, comparing inference throughput, latency, GPU memory usage, and detector quality across BF16, FP8, and integer-quantized configurations. I contributed to the validation and interpretation of experimental results, examining how improvements in inference performance translated into end-to-end search quality. I also contributed to the quantization analysis, discussion, and conclusion of the final report.
- **Alessandro Sayad:** I developed the single-GPU vLLM setup and contributed to the CPU and GPU tracing infrastructure. I implemented and ran quantization experiments using FP8, GPTQ INT4, GPTQ INT8, and AWQ INT4 to investigate inference throughput, GPU memory usage, and search quality. I also set up and completed the public Weights & Biases dashboard, consolidating the team's experimental results and verifying all 35 experiment records.
- **Patrick Shea:** I helped design the experiment, including the choice of anomaly detection with F1 as the primary metric. I sourced, cleaned and cached the AIOps 2018 time-series forecasts from Granite TTM and added them to the repository. I configured and launched the baseline runs (`single_gpu/run_baseline.sh`, `run_baseline_suite.sh`, `BASELINE_PROTOCOL.md`), wrote the batch-size sweep (`batch_sweep.py`), and added the profiling and held-out scoring scripts (`trace_summary.py`, `analyze_kernel_trace.py`, `score_heldout.py`). I also contributed to the final report.

## Submission Links

| Item | Link |
| --- | --- |
| GitHub repository | https://github.com/hpml-group-40/ThetaEvolve-hpml |
| Experiment-tracking dashboard (public) | [W&B report: ThetaEvolve HPML Group 40](https://forge.coreweave.com/wandb/sandro-sayad2004-columbia-university/thetaevolve-single-gpu/reports/ThetaEvolve-HPML-Group-40--VmlldzoxODQyMTMwMQ==) |
| Final report | [`deliverables/Team40_HPML_Final_Report.pdf`](deliverables/Team40_HPML_Final_Report.pdf) |
| Final presentation | [`deliverables/Team40_HPML_Final_Presentation.pptx`](deliverables/Team40_HPML_Final_Presentation.pptx) |

The report and presentation in `deliverables/` are the same files uploaded to CourseWorks.

---

## 1. Problem Statement

Evolutionary code search uses an LLM to write and improve programs: the LLM is shown a program and its score, writes a new version, and the best programs seed later rounds. We use it to evolve a Python rule that flags anomalies in time-series data, and under a fixed 15-minute budget the time spent generating code limits how many candidates the search can test. We targeted **inference**: a frozen Qwen2.5-Coder-7B-Instruct served by vLLM on one NVIDIA L4. The bottleneck we set out to address is **memory bandwidth** during autoregressive decoding.

---

## 2. Model and Setup

- **Model:** Qwen2.5-Coder-7B-Instruct (7.6B parameters, BF16), revision `c03e6d358207e414f1eca0bb1891e29f1db0e242`, frozen (inference only). Quantized variants: FP8, GPTQ INT4, GPTQ INT8 and AWQ INT4 checkpoints pinned in [`quantization/models.json`](openevolve_adapted/examples/anomaly_detection/single_gpu/quantization/models.json).
- **Framework:** vLLM 0.11.0, PyTorch 2.8.0, Transformers 4.57.1, with the OpenEvolve search loop from ThetaEvolve.
- **Dataset:** three univariate monitoring series from the [AIOps 2018 KPI Anomaly Detection dataset](https://github.com/NetManAIOps/KPI-Anomaly-Detection) (see that repository for terms of use). The earlier part of each series is the search split and the later part is the held-out split. Forecasts from [IBM Granite TinyTimeMixer](https://github.com/ibm-granite/granite-tsfm) are precomputed and cached for both splits (`kpi_search.npz`, `kpi_search_labels.npz`, `kpi_heldout.npz`, about 9.4 MB in total, included in this repository).
- **Changes from the upstream implementation:** added the anomaly detection task (evaluator, initial detector, prompt, held-out scoring); a single-GPU vLLM path that does not use the original SLIME/SGLang/Ray training stack; per-request sampling seeds; dropping of unchanged replies before grading; loop, GPU and vLLM tracing; a batch-size sweep; and a quantization runner. See [`BASELINE_PROTOCOL.md`](openevolve_adapted/examples/anomaly_detection/single_gpu/BASELINE_PROTOCOL.md).
- **Hardware:** 1x NVIDIA L4 (24 GB, 23,034 MiB usable), NVIDIA driver 580, 8 vCPUs, 32 GB RAM, Python 3.10.12.

---

## 3. Baseline, Bottleneck and Optimizations

- **Baseline:** one worker (one request at a time, `--max-num-seqs 1`), BF16 weights and KV cache, FlashAttention, eager execution, prefix caching off. Three 15-minute runs (seeds 42, 43, 44): mean best search-set F1 **0.546**, **14.7** output tokens/s, **2.8** valid candidates/min.
- **Bottleneck:** memory bandwidth during decoding. In one profiled run, LLM generation was 89.6% of combined generation and evaluation time. In a 4.8-second CUDA trace, matrix-vector multiplication (GEMV) was 89.9% of GPU kernel time. At batch size 1 the weight-only arithmetic intensity is about 1 FLOP/byte, against an L4 roofline ridge point of about 403 FLOPs/byte. Evidence: [`baseline_bf16_w1/kernel_summary.json`](Results/anomaly_detection/baseline_bf16_w1/kernel_summary.json), [`analysis/gpu_diagnostics.csv`](Results/anomaly_detection/baseline_bf16_w1/analysis/gpu_diagnostics.csv).

| Hypothesis | Optimization | Predicted effect | Measured effect |
| --- | --- | --- | --- |
| Decoding re-reads all weights for every token. Sharing each weight read across B requests does more work per byte read. | Request batching: 34 concurrent workers (`--max-num-seqs 64`), chosen by a batch-size sweep | Weight-only arithmetic intensity rises from 1 to 34 FLOPs/byte, so aggregate tokens/s should rise until KV-cache capacity, compute or CPU overhead limits it. No numeric target was set in advance. | 12.1x output tokens/s (14.7 to 177.8), 14.5x valid candidates/min, search F1 0.546 to 0.640. GEMV disappeared from the trace and GEMM was 78.4% of GPU kernel time. |
| Halving the weight bytes reduces memory traffic per decoding step and frees GPU memory for the KV cache. | FP8 weight quantization, on top of batching | Higher throughput. Counted as a success only if the search finds detectors at least as good as batched BF16. | +14.9% output tokens/s over batched BF16 (204.3 vs 177.8). Search F1 0.605 vs 0.640 and held-out F1 0.259 vs 0.330, so no quality gain. |
| Smaller integer weights reduce memory traffic further. | GPTQ INT4, GPTQ INT8, AWQ INT4, on top of batching | Higher throughput than BF16 | Output tokens/s 185.6, 138.0 and 156.9 vs 177.8 for BF16. No F1 gain. |

---

## 4. Results Summary

"Optimized" is batched BF16 with 34 workers. All values are means over seeds 42, 43 and 44, each with a 900-second search budget.

| Metric | Baseline | Optimized | Change | Source (run or file) |
| --- | --- | --- | --- | --- |
| Best search-set F1 | 0.546 | 0.640 | +0.094 | [`aggregate.csv`](Results/anomaly_detection/quantization/data/aggregate.csv) (`search_f1`), [`per_seed.csv`](Results/anomaly_detection/quantization/data/per_seed.csv) |
| Held-out F1 | 0.255 | 0.330 | +0.075 | [`aggregate.csv`](Results/anomaly_detection/quantization/data/aggregate.csv) (`heldout_f1`) |
| Request latency (p50) | 11.1 s | 30.2 s | 2.7x slower | [`aggregate.csv`](Results/anomaly_detection/quantization/data/aggregate.csv) (`client_request_p50_s`) |
| Mean inter-token latency | 59.7 ms | 161.6 ms | 2.7x slower | [`baseline_bf16_w1/baseline_summary.json`](Results/anomaly_detection/baseline_bf16_w1/baseline_summary.json), [`batched_bf16_w34/baseline_summary.json`](Results/anomaly_detection/batched_bf16_w34/baseline_summary.json) |
| Throughput (output tokens/s) | 14.7 | 177.8 | 12.1x | [`aggregate.csv`](Results/anomaly_detection/quantization/data/aggregate.csv) (`output_tps_with_cleanup`) |
| Throughput (valid candidates/min) | 2.8 | 40.8 | 14.5x | [`aggregate.csv`](Results/anomaly_detection/quantization/data/aggregate.csv) (`valid_per_min`) |
| Time to search F1 of 0.50 | 176.5 s | 46.9 s | 3.8x faster | [`aggregate.csv`](Results/anomaly_detection/quantization/data/aggregate.csv) (`target_seconds`) |
| Peak GPU memory | 20,778 MiB | 21,082 MiB | +304 MiB | [`aggregate.csv`](Results/anomaly_detection/quantization/data/aggregate.csv) (`peak_gpu_mib`) |
| Model weights in GPU memory | 14.25 GiB | 14.25 GiB | none (same checkpoint) | [`aggregate.csv`](Results/anomaly_detection/quantization/data/aggregate.csv) (`weight_gib`) |

Quantized checkpoints, all at 34 workers on the same L4:

| Configuration | Output tokens/s | Valid candidates/min | Search F1 | Held-out F1 | Weights (GiB) |
| --- | --- | --- | --- | --- | --- |
| BF16 (optimized, reference) | 177.8 | 40.8 | 0.640 | 0.330 | 14.25 |
| FP8 | 204.3 | 46.3 | 0.605 | 0.259 | 8.14 |
| GPTQ INT4 | 185.6 | 34.2 | 0.596 | 0.256 | 5.18 |
| GPTQ INT8 | 138.0 | 30.6 | 0.609 | 0.282 | 8.24 |
| AWQ INT4 | 156.9 | 46.7 | 0.558 | 0.216 | 5.20 |

Source: [`aggregate.csv`](Results/anomaly_detection/quantization/data/aggregate.csv), with per-seed differences in [`paired_comparisons.csv`](Results/anomaly_detection/quantization/data/paired_comparisons.csv) and a plain-language summary in [`ThetaEvolve-Quantization-Results.md`](Results/anomaly_detection/quantization/ThetaEvolve-Quantization-Results.md).

**Measurement method:** three independent runs per configuration (seeds 42, 43, 44), each with a 900-second search budget on the same GPU, model revision, data, prompt and sampling settings. Model startup and a fixed warm-up are outside the timer. Times use the host's monotonic clock. Output tokens/s is calculated using elapsed time including shutdown cleanup, while the valid candidates/min values in the tables above are calculated over the 900-second search budget. Both versions of these metrics are available in the experiment records. vLLM `/metrics` is sampled at 1 Hz and `nvidia-smi` at 5 Hz. The CUDA kernel profiler runs only in a separate 5-second diagnostic run that is excluded from timing.

**Headline result:** Batching 34 concurrent requests raised output throughput 12.1x on one NVIDIA L4 and raised the mean best search-set F1 after 15 minutes from 0.546 to 0.640; adding FP8 quantization raised throughput to 13.9x the baseline but did not find better detectors.

---

## 5. Repository Structure

```
.
├── README.md                       # this file
├── README_thetaevolve.md           # original ThetaEvolve README
├── LICENSE
├── Results/anomaly_detection/      # our result summaries and figures
│   ├── baseline_bf16_w1/           # 1-worker baseline: summaries, protocol, analysis figures
│   ├── batched_bf16_w34/           # 34-worker batched runs: summaries, protocol, analysis figures
│   └── quantization/               # data/ (CSV tables), figures/, evidence/, results write-up
├── deliverables/                   # final report PDF and presentation
└── openevolve_adapted/
    ├── openevolve/                 # search loop (controller, LLM client, tracing)
    └── examples/anomaly_detection/
        ├── configs/                # evolution configs (vLLM and OpenRouter profiles)
        ├── evaluators/             # CPU evaluator and verifier (pooled pointwise F1)
        ├── initial_programs/       # starting detector
        ├── prompts/                # task prompt
        ├── score_heldout.py        # held-out scoring
        ├── data/                   # the three KPI data files
        ├── tests/                  # unit tests (no GPU or dataset needed)
        └── single_gpu/
            ├── README.md           # detailed setup, tracing and settings
            ├── BASELINE_PROTOCOL.md
            ├── requirements-vllm.txt   # pinned versions used for the reported results
            ├── serve.py, run.py        # vLLM server and search launchers
            ├── run_baseline.sh, run_baseline_suite.sh
            ├── batch_sweep.py          # batch-size sweep
            ├── trace_summary.py, analyze_kernel_trace.py, gpu_monitor.py
            ├── analyze_hpml.py        # BF16 suite tables and figures
            ├── upload_wandb.py, wandb_report.py
            └── quantization/           # experiment runner, archive analysis, figure generation
```

The remaining top-level folders (`slime/`, `examples/`, `docs/`, `scripts/`, ...) come from upstream ThetaEvolve and are not used by our experiments.

---

## 6. How to Reproduce

### 6.1 Environment

On a machine with one NVIDIA L4 and a working `nvidia-smi`:

```bash
git clone https://github.com/hpml-group-40/ThetaEvolve-hpml.git
cd ThetaEvolve-hpml
python3 -m venv .venv-vllm && source .venv-vllm/bin/activate
python -m pip install --upgrade pip
python -m pip install -r openevolve_adapted/examples/anomaly_detection/single_gpu/requirements-vllm.txt
python -m pip install -e ./openevolve_adapted
```

**Requirements:** Python 3.10+, an NVIDIA driver that supports the CUDA build of the pinned vLLM 0.11.0 wheel, GPU with at least 24 GB memory. Do not install the root `requirements.txt`; it is for the upstream training stack.

### 6.2 Data

The three data files are committed, so there is nothing to download:

```
openevolve_adapted/examples/anomaly_detection/data/
├── kpi_search.npz          # search split: cached forecasts and observations
├── kpi_search_labels.npz   # search split labels (read by the evaluator only)
└── kpi_heldout.npz         # held-out split, scored once per seed after its run
```

Point the scripts at the held-out file once per shell:

```bash
export HPML_HELDOUT_DATA="$PWD/openevolve_adapted/examples/anomaly_detection/data/kpi_heldout.npz"
```

The series come from the AIOps 2018 KPI dataset and the forecasts from IBM Granite TinyTimeMixer (Section 2). Expected SHA-256 hashes are in [`quantization/experiment.json`](openevolve_adapted/examples/anomaly_detection/single_gpu/quantization/experiment.json).

### 6.3 Baseline and Optimized Runs

Each command starts the pinned vLLM server, runs seeds 42, 43 and 44 for 900 seconds each, scores each seed's best detector on the held-out set, and then records one short kernel-profile run.

```bash
# Baseline: BF16, 1 worker
HPML_TARGET_F1=0.50 bash openevolve_adapted/examples/anomaly_detection/single_gpu/run_baseline_suite.sh

# Optimized: BF16, 34 workers
HPML_TARGET_F1=0.50 HPML_WORKERS=34 HPML_MAX_NUM_SEQS=64 \
  bash openevolve_adapted/examples/anomaly_detection/single_gpu/run_baseline_suite.sh
```

Quantized checkpoints (FP8, GPTQ, AWQ) at 34 workers:

```bash
python3 openevolve_adapted/examples/anomaly_detection/single_gpu/quantization/runner.py minimum --dry-run   # CPU-only preview
python3 openevolve_adapted/examples/anomaly_detection/single_gpu/quantization/runner.py minimum --execute
```

The batch-size sweep that selected 34 workers is described in [`single_gpu/README.md`](openevolve_adapted/examples/anomaly_detection/single_gpu/README.md#batch-sweep-choosing-the-batch-size).

### 6.4 Evaluation

The suite scripts score the held-out set automatically. To score one detector by hand, from `openevolve_adapted/`:

```bash
python examples/anomaly_detection/score_heldout.py \
  --program outputs/<suite>/seed_42/evolution/best/best_program.py \
  --data "$HPML_HELDOUT_DATA"
```

Unit tests (no GPU or LLM needed), from `openevolve_adapted/`:

```bash
python -m unittest discover -s examples/anomaly_detection/tests -v
```

### 6.5 Profiling

Every suite writes `diagnostic_profile/kernel_summary.json` (GPU busy fraction and kernel mix) and `diagnostic_profile/gpu_kernel_trace/*.pt.trace.json.gz`. To add a kernel trace to a finished suite without re-running its seeds:

```bash
HPML_PROFILE_ONLY=1 HPML_WORKERS=34 HPML_MAX_NUM_SEQS=64 \
  bash openevolve_adapted/examples/anomaly_detection/single_gpu/run_baseline_suite.sh /absolute/path/to/suite
# open the trace in https://ui.perfetto.dev
```

Each timed run also writes `evolution/loop_trace.json` (loop spans, viewable in Perfetto), `trace_summary.json`, `traces/gpu_samples.csv` and `traces/vllm_metrics.csv`.

To turn saved suite outputs into tables and figures on a CPU, see the [BF16 analysis commands](openevolve_adapted/examples/anomaly_detection/single_gpu/README.md#analyze-saved-bf16-suites) and the [quantization archive and plotting commands](openevolve_adapted/examples/anomaly_detection/single_gpu/quantization/README.md#rebuild-the-reported-tables-and-figures).

### 6.6 Quickstart: Headline Result

These commands reproduce the headline result in Section 4 (about 1 hour per suite on one NVIDIA L4, plus the model download):

```bash
export HPML_HELDOUT_DATA="$PWD/openevolve_adapted/examples/anomaly_detection/data/kpi_heldout.npz"
HPML_TARGET_F1=0.50 bash openevolve_adapted/examples/anomaly_detection/single_gpu/run_baseline_suite.sh
HPML_TARGET_F1=0.50 HPML_WORKERS=34 HPML_MAX_NUM_SEQS=64 bash openevolve_adapted/examples/anomaly_detection/single_gpu/run_baseline_suite.sh
cat openevolve_adapted/outputs/baseline_suite_*/baseline_summary.csv
```

**Checkpoints:** not needed. Model weights are downloaded from the Hugging Face Hub at pinned revisions; no model is trained.

---

## 7. Experiment Tracking

- **Dashboard:** [W&B report: ThetaEvolve HPML Group 40](https://forge.coreweave.com/wandb/sandro-sayad2004-columbia-university/thetaevolve-single-gpu/reports/ThetaEvolve-HPML-Group-40--VmlldzoxODQyMTMwMQ==)
- **Platform:** Weights & Biases
- **Project:** `thetaevolve-single-gpu`
- **Total records:** 35
  - 24 timed experiments across 8 configurations and 3 seeds.
  - 8 GPU kernel profiling experiments.
  - 3 concurrency replay sweeps.

The dashboard includes search and held-out F1 scores, inference throughput, GPU metrics, memory allocation, search progress and separate profiling results.

The results were uploaded from completed experiments, so W&B logging did not affect the measured experiment performance. The dashboard is publicly accessible without authentication.

---

## 8. Correctness, Trade-offs and Observations

**Correctness or quality check:** batching changes how requests are scheduled and leaves the model unchanged; quantization rounds the weights and can change what the model writes. For every configuration we compared the best detector's pooled pointwise F1 on the search split and, once per seed after the run, on a held-out split the search never sees, using the same three seeds. We set the bar in advance that quantization counts as a success only if its search finds detectors at least as good as batched BF16 in the same 15 minutes. No quantized configuration met it. With three seeds, the F1 differences are smaller than the spread between seeds.

**Observations:**

- **Request batching:** 12.1x output tokens/s and 14.5x valid candidates/min, because 34 requests share each read of the weights. In the CUDA traces, GEMV fell from 89.9% of GPU kernel time to none and GEMM rose to 78.4%, with the GPU busy 95.1% of the time.
- **FP8 quantization:** +14.9% output tokens/s over batched BF16 and weights reduced from 14.25 to 8.14 GiB, which raised KV-cache capacity from 83,376 to 193,168 tokens. Mean best search F1 was 0.605 vs 0.640, so the extra speed did not produce better detectors.
- **Trade-offs:** batching raised request latency (p50 11.1 s to 30.2 s) and pushed peak KV-cache use to about 92%, which is what limited the batch size: a KV-cache eviction stopped the sweep at 42 workers. FP8 is lossy, and more of its replies were discarded for leaving the program unchanged (29.6% vs 14.1%).
- **What did not work:** GPTQ INT8 was slower than BF16 (138.0 vs 177.8 tokens/s) and GPTQ INT4 produced fewer valid candidates per minute (34.2 vs 40.8), with 28.7% of its graded programs invalid against 18.9% for BF16. Memory footprint alone was an incomplete guide to performance.
- **Remaining bottleneck:** at 34 workers the weight-only arithmetic intensity (34 FLOPs/byte, 68 with FP8) is still well below the L4 ridge point of about 403, and FlashAttention grew from about 1.5% to 14.5% of GPU kernel time.

![Fixed-concurrency comparison at 34 workers](Results/anomaly_detection/quantization/figures/quantization_fixed.png)

![Baseline: best search F1 over time](Results/anomaly_detection/baseline_bf16_w1/analysis/best_f1_vs_elapsed.png)

[Batched BF16 search progress](Results/anomaly_detection/batched_bf16_w34/analysis/best_f1_vs_elapsed.png)

---

## 9. AI Use Disclosure

**Did your team use any AI tool in this project?**

- [ ] No, we did not use any AI tool.
- [x] Yes, as described below.

| Tool | What we used it for | Files or sections affected | How we checked the result |
| --- | --- | --- | --- |
| Claude Code | Setting up the GPU virtual machine and environment | `single_gpu/requirements-vllm.txt`, `single_gpu/README.md` | Ran the full baseline suite end to end on the VM |
| Claude Code | Writing the code for our evolutionary search setup | `openevolve_adapted/examples/anomaly_detection/`, changes under `openevolve_adapted/openevolve/` | Unit tests in `tests/`, code review, and repeated seeded runs |
| Claude Code | Building the Weights & Biases dashboard | `single_gpu/upload_wandb.py`, `single_gpu/wandb_report.py` | Compared dashboard values with the run summary files |
| Claude Code | Drafting this README | `README.md` | Checked every number against the report and the files in `Results/` |
| ChatGPT | Assistance with code implementation, debugging, automated metric extraction, visualization, experiment tracking and technical documentation | `single_gpu/quantization/` (`runner.py`, `model.py`, `analyze.py`, `plots.py`, `models.json`, `experiment.json`, `README.md`), `single_gpu/` (`run.py`, `serve.py`, `run_baseline.sh`, `batch_sweep.py`, `gpu_monitor.py`, `analyze_kernel_trace.py`, `suite_summary.py`, `upload_wandb.py`, `wandb_report.py`, `README.md`), `tests/test_quantization.py`, `tests/test_profiling.py`, `HPML-WandB-Complete.py`, `README.md` | Code review, unit tests, execution on the GPU and verification against original experiment records |

We did not use AI tools to design the experiments, interpret the results or write the report. By submitting, the team confirms that the analysis, interpretations, and conclusions are our own and that all AI assistance is disclosed above.

---

## 10. License and Citation

Released under the Apache License 2.0. See [`LICENSE`](LICENSE). This repository builds on [ThetaEvolve](README_thetaevolve.md) and [OpenEvolve](https://github.com/algorithmicsuperintelligence/openevolve).

```bibtex
@misc{team40_2026hpml,
  title  = {Profiling and Optimizing LLM-Driven Evolutionary Search for Time-Series Anomaly Detection},
  author = {Deng, Sonya and Qin, Haven and Sayad, Alessandro and Shea, Patrick},
  year   = {2026},
  note   = {HPML Fall 2026 Final Project, Columbia University},
  url    = {https://github.com/hpml-group-40/ThetaEvolve-hpml}
}
```

**Contact:** open a GitHub Issue.
