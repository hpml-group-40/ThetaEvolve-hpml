# ThetaEvolve quantization results

**Group 40 · December 15, 2026**

## The one-minute version

We tested lower-precision versions of the same coding model to see whether ThetaEvolve could try detector edits faster and still find good detectors. **FP8 led on output throughput at 34 workers.** It gave 17.2% more output tokens/s and 13.5% more valid candidates/min than BF16 and reached the search target in 25.5 s versus 46.9 s. **BF16 scored better on held-out data on average**, 0.330 versus 0.259. Most of that difference came from one seed, so these three runs show a speed–quality tradeoff with substantial quality variability.

**All planned runs finished.** The team package has 18 new timed runs, six CUDA profiles, and two concurrency sweeps. Six archived BF16 runs bring the comparison to 24 timed runs in total. The measured tables are in `data/`, and the source archives are in the team package’s `raw/` directory.

## The main results at 34 workers

The rows compare three 15-minute searches per format at the same worker count. Values are mean ± sample standard deviation. Rates count finished work within the 900-second budget. Time to target measures the first crossing of search F1 of 0.50. Held-out F1 scores the selected detector on separate data after search.

| Format | Output tokens/s | Valid candidates/min | Best search F1 | Held-out F1 | Seconds to search F1 of 0.50 |
| --- | ---: | ---: | ---: | ---: | ---: |
| BF16 | 181.8 ± 2.4 | 40.8 ± 3.9 | 0.640 ± 0.090 | 0.330 ± 0.117 | 46.9 ± 14.0 |
| FP8 | 213.2 ± 20.0 | 46.3 ± 3.1 | 0.605 ± 0.063 | 0.259 ± 0.013 | 25.5 ± 0.7 |
| GPTQ INT4 | 189.7 ± 19.0 | 34.2 ± 3.1 | 0.596 ± 0.046 | 0.256 ± 0.003 | 46.8 ± 13.1 |
| GPTQ INT8 | 141.1 ± 12.2 | 30.6 ± 4.0 | 0.609 ± 0.038 | 0.282 ± 0.028 | 60.9 ± 19.3 |
| AWQ INT4 | 160.4 ± 7.2 | 46.7 ± 6.4 | 0.558 ± 0.001 | 0.216 ± 0.019 | 60.1 ± 27.9 |

- **FP8** beat BF16 in output throughput and time to target in each matched seed. The paired held-out F1 differences for seeds 42, 43 and 44 were −0.023, +0.022 and −0.213. The first two nearly canceled, and BF16 seed 44 contributed most of the average difference.
- **GPTQ INT8** had the highest mean held-out F1 among the quantized settings at 34 workers, 0.282. Its output throughput was below the BF16 baseline.
- **GPTQ INT4** had the smallest model load allocation, 5.18 GiB. It produced 34.5% more output tokens/s than GPTQ INT8 at 34 workers, with mean held-out F1 lower by 0.026.
- **AWQ INT4** had the highest observed mean valid candidate rate, 46.7/min, close to FP8 at 46.3/min. It returned shorter replies and had the lowest mean held-out F1 of the 34-worker settings.

The mean and sample standard deviation describe the three observed seeds. See `data/per_seed.csv` for the individual quality, latency, and throughput numbers and `data/heldout_per_kpi.csv` for the KPI breakdown.

## Concurrency tuning

Both replays used the same 1,531 prompt pairs derived from the FP8 searches. We tested six worker counts (24, 34, 42, 50, 58 and 64) and selected the smallest setting with at least 90% of the highest clean reply rate. The replay measured how fast the models responded to a common workload. We used the full searches to measure valid edits and detector quality.

| Format | Selected workers | Selected replies/s | Fastest tested workers | Fastest tested replies/s | Selected fraction |
| --- | ---: | ---: | ---: | ---: | ---: |
| FP8 | 34 | 1.477 | 64 | 1.633 | 90.4% |
| GPTQ INT4 | 24 | 1.089 | 42 | 1.183 | 92.0% |

FP8 selected 34 and reused those runs. GPTQ INT4 selected 24 and completed three new searches.

| GPTQ INT4 | Output tokens/s | Valid candidates/min | Held-out F1 | TTFT (s) | Inter-token latency (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 34 workers | 189.7 ± 19.0 | 34.2 ± 3.1 | 0.256 ± 0.003 | 2.47 ± 0.32 | 140.9 ± 7.3 |
| 24 workers | 198.2 ± 11.3 | 30.9 ± 1.2 | 0.221 ± 0.034 | 1.89 ± 0.08 | 98.9 ± 3.1 |

For GPTQ INT4, 24 workers lowered time to first token by 23.6% and inter-token latency by 29.8% compared with 34. It delivered 4.5% more tokens/s and 9.4% fewer valid candidates/min. Its mean held-out F1 fell by 0.035. A setting that works well in prompt replay can affect the full search differently.

## Latency, memory, and CUDA profiles

TTFT is time to first token. Inter-token latency is the mean gap between successive tokens. Model load allocation and KV capacity come from vLLM. Peak GPU allocation includes the serving runtime and cache.

| Format | TTFT (s) | Inter-token latency (ms) | Model load (GiB) | GPU KV tokens | Peak KV occupancy | Peak GPU allocation (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BF16 | 1.59 ± 0.10 | 161.6 ± 0.7 | 14.25 | 83,376 | 90.4% | 21,082 |
| FP8 | 1.13 ± 0.19 | 129.3 ± 2.4 | 8.14 | 193,168 | 37.2% | 21,414 |
| GPTQ INT4 | 2.47 ± 0.32 | 140.9 ± 7.3 | 5.18 | 253,264 | 29.7% | 21,388 |
| GPTQ INT8 | 3.84 ± 0.44 | 195.0 ± 13.5 | 8.24 | 195,968 | 38.8% | 20,956 |
| AWQ INT4 | 3.09 ± 0.46 | 164.0 ± 5.9 | 5.20 | 252,816 | 23.9% | 21,024 |

FP8 reduced model load allocation by 42.9% and increased KV capacity from 83,376 to 193,168 tokens. The smaller weights left room for more automatic KV cache under the same 90% device memory budget. Peak total GPU allocation stayed near 21,000 MiB across the formats.

The CUDA diagnostics ran separately from the timed searches. They checked full decode occupancy in the multi-worker profiles. At 34 workers the FP8 matrix kernels accounted for 56.0% of summed GPU event time and attention for 23.4%. The BF16 diagnostic had 78.2% standard GEMM and 14.4% attention. The short INT4 and INT8 captures included named Marlin kernels. `data/kernel_profiles.csv` contains the observed durations, occupancy, and classified event-time shares. The kernel plot includes the trace lengths because the BF16/FP8 captures used about five seconds and the packed-weight captures used about two.

At one worker, FP8 achieved 23.04 versus 14.97 output tokens/s and 4.69 versus 2.80 valid candidates/min for the historical BF16 run. Mean held-out F1 was 0.267 versus 0.255. The BF16 baseline here used an older driver and its saved detectors were scored afterward.

## What was held constant

The 34-worker comparison used the same Qwen2.5-Coder-7B-Instruct family, NVIDIA L4, vLLM 0.11.0, driver 580.196.07, 64-sequence server cap, 8,192-token context, three seeds (42, 43 and 44), evaluator, starting detector, and verified KPI splits. The settings compare deployed checkpoints and their serving paths. FP8 and BF16 use BF16 KV, while the GPTQ and AWQ formats use FP16 compute and KV. GPTQ INT4 and INT8 both used GPTQ-Marlin. The goal of the main table is to compare serving configurations under matched search conditions.

Use the same denominator throughout a comparison. The 213.2 vs 181.8 output tokens/s figures use the fixed search budget. Including search shutdown cleanup gives 204.3 vs 177.8. The older BF16 replay used a different prompt workload, so the same-prompt sweep compares FP8 with GPTQ INT4.

## Evidence and references

The team package contains the campaign and historical archives and the Overleaf source. The repository includes the measured tables, plots, and checksum evidence. [Rebuild commands](../../../openevolve_adapted/examples/anomaly_detection/single_gpu/quantization/README.md#rebuild-the-reported-tables-and-figures)

- Serving software and launch options are documented in the version used for the runs. [vLLM 0.11.0](https://docs.vllm.ai/en/v0.11.0/cli/serve.html)
- GPTQ and AWQ method references. [GPTQ](https://arxiv.org/abs/2210.17323) · [AWQ](https://arxiv.org/abs/2306.00978)
- Model IDs, full revisions, and resolved serving dtypes are listed in `evidence/Run-Configurations.csv`. Source dataset checksums and archive hashes are in `evidence/evidence.json` and `evidence/source-archives.json`.
