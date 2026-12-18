#!/usr/bin/env python3
"""Plot cumulative throughput and time-to-target improvements."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


RESULTS = Path(__file__).resolve().parents[5] / "Results/anomaly_detection/quantization"
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--out", type=Path, default=RESULTS / "figures")
OUT = parser.parse_args().out
OUT.mkdir(parents=True, exist_ok=True)

# Values taken directly from the current report section/table.
labels = ["Baseline BF16", "Batched BF16", "Batched FP8"]
colors = ["#718094", "#3B69A9", "#147D72"]

a_throughput = [14.70, 177.84, 204.26]
a_throughput_sd = [0.29, 2.33, 18.35]

# Mean report value is 176.5 s.  The three exact saved crossing times are:
# 107.831614669 s, 28.406451794 s, and 393.280271352 s.
b_times = [176.5, 46.9, 25.5]
b_times_sd = [191.88633627692786, 14.0, 0.7]

throughput_speedups = [1.0, 177.84 / 14.70, 204.26 / 14.70]
time_speedups = [1.0, 176.5 / 46.9, 176.5 / 25.5]

matplotlib.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "figure.dpi": 160,
    "pdf.fonttype": 42,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#768393",
    "axes.labelcolor": "#15283B",
    "text.color": "#15283B",
    "xtick.color": "#15283B",
    "ytick.color": "#15283B",
})

fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.75), layout="constrained")
y = range(len(labels))

# Panel (a): aggregate output throughput.
axes[0].barh(list(y), a_throughput, height=0.58, color=colors, alpha=0.92)
axes[0].set(xlim=(0, 230), ylim=(-0.65, 2.65), xlabel="Output throughput (tokens/s)",
            yticks=list(y), yticklabels=labels)
axes[0].set_title("(a) Aggregate throughput", loc="left",
                  fontsize=10, fontweight="bold", pad=8)

# Panel (b): mean time to reach search-set F1 >= 0.50.
axes[1].barh(list(y), b_times, height=0.58, color=colors, alpha=0.92)
axes[1].set(xlim=(0, 410), ylim=(-0.65, 2.65), xlabel="Time to search F1 ≥ 0.50 (s)",
            yticks=list(y), yticklabels=labels)
axes[1].set_title("(b) Time to target", loc="left",
                  fontsize=10, fontweight="bold", pad=8)

for ax in axes:
    ax.invert_yaxis()
    ax.grid(axis="x", color="#DBE2EA", linewidth=0.65)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0, pad=7)

# Compact cumulative speedup annotations.
for index, (value, speedup) in enumerate(zip(a_throughput, throughput_speedups)):
    label = f"{speedup:.1f}×"
    axes[0].text(value + 5.0, index, label, va="center", ha="left",
                 fontsize=8, fontweight="bold")

for index, (value, speedup) in enumerate(zip(b_times, time_speedups)):
    label = f"{speedup:.1f}×"
    axes[1].text(value + 5.0, index, label, va="center", ha="left",
                 fontsize=8, fontweight="bold")

fig.savefig(OUT / "optimization_progression.pdf", bbox_inches="tight")
fig.savefig(OUT / "optimization_progression.png", dpi=300, bbox_inches="tight")
plt.close(fig)

print("Wrote:")
print(OUT / "optimization_progression.pdf")
print(OUT / "optimization_progression.png")
print("Baseline time-to-target sample SD: 191.88633627692786 s")
print("Throughput ratios (denominator 14.70): 1.0x, 12.1x, 13.9x")
print("Time ratios (denominator 176.5): 1.0x, 3.8x, 6.9x")
