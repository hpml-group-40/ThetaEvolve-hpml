import argparse
from bisect import bisect_right
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

results = Path(__file__).resolve().parents[5] / "Results/anomaly_detection/quantization"
parser = argparse.ArgumentParser(description="Regenerate the ThetaEvolve figures from measured CSVs.")
parser.add_argument("--data-dir", type=Path, default=results / "data")
parser.add_argument("--out", type=Path, default=results / "figures")
args = parser.parse_args()
analysis = args.data_dir
out = args.out
out.mkdir(parents=True, exist_ok=True)

def read_csv(name):
    with (analysis / name).open(newline="") as stream:
        return list(csv.DictReader(stream))

def save(fig, stem):
    for suffix in ("pdf", "png"):
        fig.savefig(out / f"{stem}.{suffix}", dpi=300, bbox_inches="tight")
    plt.close(fig)

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "figure.dpi": 160, "pdf.fonttype": 42,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#768393",
    "axes.labelcolor": "#15283b", "text.color": "#15283b", "xtick.color": "#15283b", "ytick.color": "#15283b",
})

configs = ["bf16-w34", "fp8-w34-cap64", "gptq-int4-w34-cap64", "gptq-int8-w34-cap64", "awq-w34-cap64"]
labels = ["BF16", "FP8", "GPTQ INT4", "GPTQ INT8", "AWQ INT4"]
colors = ["#718094", "#147d72", "#3b69a9", "#7453a3", "#b66e22"]
by_config = defaultdict(list)
for row in read_csv("per_seed.csv"):
    by_config[row["configuration"]].append(row)

fig, axes = plt.subplots(2, 2, figsize=(8.0, 5.15), layout="constrained")
specs = [
    ("output_tps", "Output tokens/s"),
    ("valid_per_min", "Valid candidates/min"),
    ("heldout_f1", "Held-out detector F1"),
    ("target_seconds", "Seconds to search F1 of 0.50"),
]
for ax, (metric, title) in zip(axes.flat, specs):
    samples = [[float(x[metric]) for x in by_config[key]] for key in configs]
    means = [mean(row) for row in samples]
    errors = [stdev(row) for row in samples]
    locations = range(len(configs))
    ax.bar(locations, means, color=colors, width=0.62, alpha=0.85)
    ax.errorbar(locations, means, yerr=errors, fmt="none", color="#263a50", capsize=3, lw=1, zorder=3)
    for index, points in enumerate(samples):
        ax.scatter([index - 0.12, index, index + 0.12], points, s=16, c="#172c44",
                   edgecolors="white", linewidth=0.45, zorder=4)
    ceiling = max(max(points) for points in samples)
    ax.set_ylim(0, ceiling * 1.12)
    ax.set_xticks(list(locations), labels, fontsize=8)
    ax.set_title(title, loc="left", weight="semibold", pad=9)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#dbe2ea", linewidth=0.65)
    ax.yaxis.set_major_locator(MaxNLocator(5))
fig.suptitle("Fixed-concurrency comparison on one NVIDIA L4", x=0.01, ha="left", fontsize=12, weight="semibold")
save(fig, "quantization_fixed")

fig, ax = plt.subplots(figsize=(7.6, 3.4), layout="constrained")
profiles = {row["configuration"]: row for row in read_csv("kernel_profiles.csv")}
centers = list(range(len(configs)))
parts = [
    ("matrix_times_matrix_gemm", "GEMM", "#3d5f92"),
    ("fp8_matrix_multiply", "FP8 matmul", colors[1]),
    ("quantized_matrix_multiply", "Marlin", colors[3]),
    ("attention", "Attention", "#c66c2a"),
    ("remaining", "Remaining GPU work", "#bec8d4"),
]
lefts = [0.0] * len(configs)
keys = [key for key, _, _ in parts[:-1]]
for key, label, color in parts:
    vals = [100 * (1 - sum(float(profiles[config][k]) for k in keys)) if key == "remaining"
            else 100 * float(profiles[config][key]) for config in configs]
    ax.barh(centers, vals, left=lefts, height=0.59, label=label, color=color)
    lefts = [old + length for old, length in zip(lefts, vals)]
ax.set(xlim=(0, 100), xlabel="Share of summed GPU event time (%)", yticks=centers,
       yticklabels=[f"{label}  ({float(profiles[config]['window_s']):.2f} s)" for label,config in zip(labels,configs)])
ax.invert_yaxis()
ax.spines["left"].set_visible(False)
ax.tick_params(axis="y", length=0, pad=7)
ax.set_title("CUDA diagnostic at 34 active decoding requests", loc="left", weight="semibold", pad=9)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.19), ncol=5, frameon=False, fontsize=8, columnspacing=1.15)
save(fig, "quantization_kernels")

fig, axes = plt.subplots(2, 2, figsize=(8.0, 5.15), layout="constrained")
systems = [
    ("ttft_s", "Time to first token (s)", 1),
    ("itl_ms", "Inter-token latency (ms)", 1),
    ("weight_gib", "Model load allocation (GiB)", 1),
    ("kv_tokens", "GPU KV capacity (thousand tokens)", 1000),
]
for ax, (metric, title, scale) in zip(axes.flat, systems):
    points = [[float(row[metric]) / scale for row in by_config[key]] for key in configs]
    centers = list(range(len(configs)))
    ax.bar(centers, [mean(y) for y in points], color=colors, width=0.62, alpha=0.85)
    if metric in ("ttft_s", "itl_ms"):
        ax.errorbar(centers, [mean(y) for y in points], yerr=[stdev(y) for y in points],
                    fmt="none", color="#263a50", capsize=3, linewidth=1)
        for center, values in zip(centers, points):
            ax.scatter([center - 0.12, center, center + 0.12], values, s=16, c="#172c44",
                       edgecolors="white", linewidth=0.45, zorder=4)
    ax.set_ylim(0, 1.15 * max(max(y) for y in points))
    ax.set_xticks(centers, labels, fontsize=8)
    ax.set_title(title, loc="left", weight="semibold", pad=9)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#dbe2ea", linewidth=0.65)
    ax.yaxis.set_major_locator(MaxNLocator(5))
fig.suptitle("Serving latency and memory at 34 workers", x=0.01, ha="left", fontsize=12, weight="semibold")
save(fig, "quantization_latency_memory")

observations = defaultdict(list)
for row in read_csv("convergence.csv"):
    t = float(row["elapsed_s"])
    if 0 <= t <= 900:
        observations[row["configuration"], int(row["seed"])].append((t, float(row["best_f1"])))
fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.55), sharey=True, layout="constrained")
for config, label, color in zip(configs, labels, colors):
    curves = [tuple(zip(*sorted(observations[config, seed]))) for seed in (42, 43, 44)]
    # Give each seed equal weight once all three have a recorded best score.
    seconds = [t for t in range(901) if all(times[0] <= t for times, _ in curves)]
    averages = [mean(scores[bisect_right(times, second) - 1] for times, scores in curves) for second in seconds]
    for ax in axes:
        ax.step(seconds, averages, where="post", label=label, color=color, linewidth=1.65)
for ax, end, title in zip(axes, (120, 900), ("First two minutes", "Full search budget")):
    ax.axhline(0.50, color="#738397", linestyle=":", linewidth=1.15, label="Search target")
    ax.set(xlim=(0, end), ylim=(0, None), xlabel="Elapsed search time (s)")
    ax.set_title(title, loc="left", weight="semibold", pad=7)
    ax.grid(axis="y", color="#dbe2ea", linewidth=0.65)
axes[0].set_ylabel("Mean best search F1")
handles, legend_labels = axes[0].get_legend_handles_labels()
fig.legend(handles, legend_labels, loc="outside lower center", ncol=6, frameon=False, fontsize=8)
fig.suptitle("Search progress across matched seeds", x=0.01, ha="left", fontsize=12, weight="semibold")
save(fig, "quantization_convergence")

# Coarse batch-size sweep for the two quantized serving configurations.
replay = defaultdict(list)
for row in read_csv("sweep.csv"):
    replay[row["configuration"]].append(row)

fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.35), layout="constrained")
series = {
    "fresh-replay-fp8-sweep-cap64": ("FP8", "#007A5E", 34),
    "fresh-replay-gptq-int4-sweep-cap64": ("GPTQ INT4", "#D55E00", 24),
}
for config, (label, color, selected) in series.items():
    rows = sorted(replay[config], key=lambda row: int(row["size"]))
    x = [int(row["size"]) for row in rows]
    clean_replies = [float(row["requests_per_s"]) for row in rows]
    mean_latency = [float(row["mean_request_seconds"]) for row in rows]
    kv_usage = [100.0 * float(row["peak_kv_cache_usage"]) for row in rows]

    axes[0].plot(x, clean_replies, marker="o", markersize=4, label=label,
                 color=color, linewidth=1.8)
    axes[1].plot(x, mean_latency, marker="o", markersize=4,
                 label=f"{label} mean", color=color, linewidth=1.8)
    axes[2].plot(x, kv_usage, marker="o", markersize=4, label=label,
                 color=color, linewidth=1.8)

    selected_index = x.index(selected)
    for axis in axes:
        axis.axvline(selected, color=color, linestyle="-.", linewidth=1.2, zorder=1)
    axes[0].scatter([selected], [clean_replies[selected_index]], s=70, marker="*",
                    color=color, edgecolor="white", linewidth=0.7, zorder=5)
    axes[1].scatter([selected], [mean_latency[selected_index]], s=70, marker="*",
                    color=color, edgecolor="white", linewidth=0.7, zorder=5)
    axes[2].scatter([selected], [kv_usage[selected_index]], s=70, marker="*",
                    color=color, edgecolor="white", linewidth=0.7, zorder=5)

for axis in axes:
    axis.set(xlabel="Batch size")

axes[0].set(title="(a) Clean replies", ylabel="Completed replies / s")
axes[0].title.set_fontweight("bold")
axes[1].set(title="(b) Request latency", ylabel="Seconds")
axes[1].title.set_fontweight("bold")
axes[2].set(title="(c) Memory pressure", ylabel="Peak KV-cache usage (%)", ylim=(0, 105))
axes[2].title.set_fontweight("bold")

for axis in axes:
    axis.grid(axis="y", color="#dbe2ea", linewidth=0.65)
    axis.yaxis.set_major_locator(MaxNLocator(5))
    axis.set_xticks([24, 34, 42, 50, 58, 64])

fig.suptitle("Batch-size sweep for quantized models", x=0.5, y=1.12,
             fontsize=12, fontweight="bold")
save(fig, "quantization_batch_sweep")
