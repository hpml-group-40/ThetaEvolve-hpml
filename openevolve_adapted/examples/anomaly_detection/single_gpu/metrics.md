# HPML metrics

- `best_search_f1`: Maximum F1 score observed in the search curve.
- `time_to_f1_0_50_s`: First elapsed time at which search F1 reaches 0.50.
- `valid_candidates_per_min`: Valid candidates divided by wall time, expressed per minute.
- `output_tokens_per_s`: Completion tokens divided by wall time.
- `llm_generation_share_of_loop_pct`: Percentage of evolution-loop wall time covered by LLM generation spans, including overlap with evaluation spans.
- `mean_prefill_s`: Mean request prefill time in seconds.
- `mean_decode_s`: Mean request decode time in seconds.
- `mean_itl_ms`: Mean inter-token latency in milliseconds.
- `peak_vram_mib`: Peak observed GPU memory use in MiB.
- `mean_running_requests`: Mean vLLM running-request count across server samples.
- `peak_running_requests`: Maximum vLLM running-request count.
- `peak_kv_cache_usage_pct`: Maximum observed KV-cache usage, expressed as a percentage.
- `gemv_share_of_gpu_kernel_time_pct`: Percentage of summed CUDA kernel duration spent in GEMV.
- `gemm_share_of_gpu_kernel_time_pct`: Percentage of summed CUDA kernel duration spent in GEMM.
- `gpu_busy_time_pct`: Percentage of the diagnostic window covered by at least one kernel, memory copy, or memory set.
- `inter_kernel_idle_time_pct`: Percentage of the interval from the first kernel start to the last kernel end with zero kernels running.
