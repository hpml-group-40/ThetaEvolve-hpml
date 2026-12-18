# ThetaEvolve quantization on a single L4

From the repository root, use this CPU-only preview:

~~~bash
python3 openevolve_adapted/examples/anomaly_detection/single_gpu/quantization/runner.py minimum --dry-run
~~~

On the L4 with vLLM 0.11.0, use the installed GPU Python for **check**,
then **minimum --execute**. The minimum workflow checks the model on the
timed server, runs three seeds at 34 workers, and starts a separate CUDA
diagnostic. The first FP8 setting uses BF16 compute and KV dtype. The
effective V1 config in both published BF16 archives enables chunked
prefill despite the CLI flag, so the controlled comparison verifies the
same effective behavior.

The **recommended --execute** workflow also needs a replay JSON with
the 126 original system/user prompts and 231 request-length pairs.
Generate it on the machine that has the original checkpoints and raw
client trace fragments:

~~~bash
python3 openevolve_adapted/examples/anomaly_detection/single_gpu/batch_sweep.py \
  openevolve_adapted/outputs/baseline_suite_20261122_v2 \
  --export-replay "$HOME/thetaevolve-replay.json"
~~~

Add **--help** for stage and configuration flags. The CPU analysis can
read extracted suites and ZIPs, with Matplotlib for plots:

~~~bash
python3 openevolve_adapted/examples/anomaly_detection/single_gpu/quantization/analyze.py \
  path/to/existing-bf16.zip path/to/new-fp8.zip --out comparison
~~~

Dedicated model download, smoke, fixed, profile, sweep, optimized,
profile-opt, pack and W&B stages can run independently. Presets and
dataset hashes are in **models.json** and **experiment.json**.

## Rebuild the reported tables and figures

Run these commands from the repository root in a Python environment with Matplotlib. The two input ZIPs come from `ThetaEvolve-Group40-Team-Package/raw/`.

~~~bash
quantization=openevolve_adapted/examples/anomaly_detection/single_gpu/quantization
raw=../ThetaEvolve-Group40-Team-Package/raw
python3 "$quantization/rebuild_analysis.py" \
  "$raw/bf16-reference.zip" "$raw/thetaevolve-20261215T070500.892368Z.zip" \
  --out /tmp/hpml-quantization-tables
python3 "$quantization/generate_figures.py" \
  --data-dir /tmp/hpml-quantization-tables --out /tmp/hpml-quantization-figures
python3 "$quantization/plot_optimization_progression.py" --out /tmp/hpml-quantization-figures
~~~

`generate_figures.py` defaults to the published quantization CSVs. Both plot scripts default to the published figures directory. [Quantization results and figures](../../../../../Results/anomaly_detection/quantization)

## Run the full campaign on one L4

After completing the [single-GPU environment setup](../README.md#gpu-vm-and-environment), launch the campaign from the repository root. It uses `.venv-vllm/bin/python` by default. Set `HPML_EXISTING_GPU_PYTHON` to use a different vLLM environment.

~~~bash
bash openevolve_adapted/examples/anomaly_detection/single_gpu/quantization/run-all-quantization.sh start
~~~

The launcher runs the fixed suites, profiles the GPU, replays the shared FP8 prompts to choose concurrency, and packages the results. Status and logs are in `openevolve_adapted/outputs/quantization-campaign/`.
