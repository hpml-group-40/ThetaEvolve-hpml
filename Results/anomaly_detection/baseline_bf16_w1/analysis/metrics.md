# HPML offline report

Run with Python 3.10+ and Matplotlib in the HPML environment. The script reads saved results locally and writes only to the specified report directory.

```sh
python analyze_hpml.py . --output analysis
python analyze_hpml.py /path/to/batching_suite --output batching_analysis
python analyze_hpml.py /path/to/fp8/seed_42 /path/to/fp8/seed_43 --output fp8_analysis
```

Use a separate report for each experimental configuration. A suite directory discovers its immediate `seed_*` directories. A run may also be passed directly, with or without its `evolution/` wrapper. Duplicate seeds are rejected. The baseline report uses revision 2 in `baseline_suite_20261122_v2`, which supersedes the earlier suite and fixes the search target at F1 0.50.

## Per-run metrics

| CSV field | Units, source and denominator | Measurement |
| --- | --- | --- |
| `budget_s`, `wall_s` | Seconds from `run_metadata.json` or the run wrapper. The budget caps search. Wall time is the launcher’s `wall_seconds_including_cleanup`, which includes shutdown and monitor teardown and excludes model startup and fixed warmup. | Recorded configuration and measured elapsed time, respectively |
| `best_search_f1` | Highest accepted search-set F1 on the recorded curve through the budget or earlier finish. The curve comes from `best_f1_curve.csv`, the embedded trace summary, or timed `iteration_result` events. If no curve is available, use the saved best program’s F1 or the trace summary’s final score. | Measured on the search set |
| `time_to_f1_0_50_s` | Seconds elapsed at the first recorded F1 ≥ 0.50 through the budget or earlier finish. Matching run metadata can supply the crossing when the curve cannot. A confirmed miss has an empty time and `target_status=not_reached`. A crossing whose time cannot be verified has `target_status=unknown`. | Measured event time |
| `valid_candidates`, `valid_candidates_per_min` | Count of valid graded candidates, including repeated programs. Source is `trace_summary.json` → `programs.valid`, or graded iteration results in the raw trace. Rate is count × 60 ÷ total launcher wall seconds including cleanup. | Measured count, derived rate |
| `output_tokens`, `output_tokens_per_s` | Completion tokens in traced replies, including discarded replies and any replies traced during cleanup. Source is `trace_summary.json` → `llm.completion_tokens`, or all per-request completion counts when available. Rate is count ÷ total launcher wall seconds including cleanup. | Measured count, derived rate |
| `llm_generation_share_of_loop_pct` | Percent of traced loop wall time covered by at least one complete `llm_generate` span in `loop_trace.json` (uses `llm_request` spans if generation spans are absent). The denominator is `traced_wall_seconds` or the elapsed time from the first complete span’s start to the last complete span’s end. Overlapping generation spans count once, including when evaluation runs alongside generation. | Derived from measured spans |
| `mean_prefill_s`, `mean_decode_s` | Seconds per request. Take the server histogram sum delta divided by its observation count delta for each phase. Use `serving_latency` in the trace summary or the vLLM start/end snapshots. | Measured phase elapsed time, derived mean |
| `mean_itl_ms` | Milliseconds per recorded inter-token gap. Use the vLLM inter-token latency histogram sum delta divided by its count delta, converted from seconds. Source is the trace summary or the vLLM start/end snapshots. | Measured gaps, derived mean |
| `peak_vram_mib` | MiB of whole-device VRAM. Largest recorded GPU memory sample from the trace summary, `gpu_samples.csv`, or merged trace. Brief peaks between samples can be missed. | Sampled peak |
| `mean_running_requests`, `peak_running_requests` | Mean and maximum vLLM running requests across valid samples in `vllm_metrics.csv` or merged trace counters. The mean weights samples equally, including idle zeros. Running excludes queued requests. Short bursts between samples can be missed. | Sampled concurrency |
| `peak_kv_cache_usage_pct` | Largest sampled KV-cache usage as a percent of vLLM's allocated KV cache. Reads `kv_cache_usage` in `vllm_metrics.csv` or the matching merged trace counter. | Sampled peak |

`summary.csv` lists metrics by seed with the unweighted mean and sample standard deviation over available values. A single value has no sample standard deviation. Empty cells are unavailable values. Confirmed target misses are listed separately from missing observations and excluded from the time-to-target statistics. Compare the hit counts alongside those statistics.

## GPU diagnostics

`gpu_diagnostics.csv` reports the following percentages with their sources. Profile rows are present when the suite has a saved `diagnostic_profile/kernel_summary.json`. For the baseline, its 4.79-second GPU event window covers prefill and early decode of one generation call.

| Metric | Denominator and source |
| --- | --- |
| GEMV share | Time of events classified as GEMV by kernel name divided by summed GPU event duration, which also includes memory copies and sets. The classification is based on kernel names. |
| GPU busy time | Fraction of the profile window covered by one or more GPU events. Overlapping events count once. |
| Inter-kernel idle time | Fraction of the same window with no GPU events. |
| Peak observed KV-cache usage | Maximum sampled `peak_kv_cache_usage_pct` across the measured seeds with samples. This is a sampled peak and can miss spikes between samples. |

## Figures and debugging

- **Search progress and client wall time (`f1_and_wall_time.png`).** Panel (a) starts at the first observed F1 and carries the last measured best score forward to the budget or earlier recorded finish when available. Panel (b) uses the union of complete generation and evaluation spans so each moment counts once. Evaluation includes initial and candidate evaluations. Overlap is time with both stages active. Other/untraced includes work outside these spans, idle time and cleanup. Both panels report time in minutes.
- **Server phase latency (`server_phase_latency.png`).** Prefill and decode are per-request means. Requests can overlap, so these durations cannot be added to the client wall-time stack.
- **Preserved inputs.** Each row’s `result_dir` points to the source relative to the report directory. Follow it to `loop_trace.json` for per-request prompt/completion counts, `trace_summary.json` for TTFT and serving latency, and `traces/` for vLLM histograms, KV-cache usage, sampled concurrency and GPU memory. The suite’s `diagnostic_profile/`, when present, retains the GPU kernel profile, kernel summary, and diagnostic logs. These diagnostics are excluded from the measured seed results.
