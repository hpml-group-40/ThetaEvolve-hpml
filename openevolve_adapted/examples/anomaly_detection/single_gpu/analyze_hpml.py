#!/usr/bin/env python3
"""Summarize saved HPML experiments without contacting the model server."""

import argparse
import csv
import gzip
import json
import math
import os
import re
import statistics
from decimal import Decimal
from pathlib import Path


PHASES = {
    "prefill_time": "request_prefill_time_seconds",
    "decode_time": "request_decode_time_seconds",
    "inter_token_latency": "inter_token_latency_seconds",
}
METRICS = (
    "best_search_f1", "time_to_f1_0_50_s", "valid_candidates_per_min",
    "output_tokens_per_s", "llm_generation_share_of_loop_pct",
    "mean_prefill_s", "mean_decode_s", "mean_itl_ms",
    "peak_vram_mib", "mean_running_requests", "peak_running_requests", "peak_kv_cache_usage_pct",
)
PROFILE_METRICS = (
    "gemv_share_of_gpu_kernel_time_pct", "gemm_share_of_gpu_kernel_time_pct",
    "gpu_busy_time_pct", "inter_kernel_idle_time_pct",
)
GPU_ACTIVITY = {"kernel", "gpu_memcpy", "gpu_memset"}
TARGET = 0.50
RUN_FILES = ("run_metadata.json", "trace_summary.json", "loop_trace.json",
             "best_f1_curve.csv", "best/best_program_info.json")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def read_csv(path):
    if path.is_file():
        with path.open(encoding="utf-8", newline="") as stream:
            yield from csv.DictReader(stream)


def number(value):
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def numbers(values):
    return [parsed for value in values if (parsed := number(value)) is not None]


def first_number(*values):
    return next(iter(numbers(values)), None)


def run_paths(path):
    if any((path / name).is_file() for name in RUN_FILES):
        return [path]
    if (path / "evolution").is_dir():
        return [path / "evolution"]
    return sorted(child / "evolution" if (child / "evolution").is_dir() else child
                  for child in path.glob("seed_*") if child.is_dir())


def phase_means(latency, trace_dir):
    means = {phase: number((latency.get(phase) or {}).get("mean_seconds")) for phase in PHASES}
    missing = {phase: metric for phase, metric in PHASES.items() if means[phase] is None}
    start_path = trace_dir / "vllm_metrics_start.txt"
    end_path = trace_dir / "vllm_metrics_end.txt"
    if not missing or not start_path.is_file() or not end_path.is_file():
        return means

    def totals(path):
        values = {}
        for line in path.read_text(encoding="utf-8").splitlines():
            match = re.match(r"^vllm:(\w+)(?:\{.*\})?\s+(\S+)$", line)
            if match and (value := number(match[2])) is not None:
                values[match[1]] = values.get(match[1], 0.0) + value
        return values

    start, end = totals(start_path), totals(end_path)
    for phase, metric in missing.items():
        count_key, sum_key = f"{metric}_count", f"{metric}_sum"
        if count_key in end and sum_key in end:
            count = end[count_key] - start.get(count_key, 0.0)
            elapsed = end[sum_key] - start.get(sum_key, 0.0)
            if count > 0 and elapsed >= 0:
                means[phase] = elapsed / count
    return means


def score_curve(base, trace, results):
    for rows in (read_csv(base / "best_f1_curve.csv"), trace.get("best_f1_curve") or (),
                 ({"elapsed_seconds": row.get("elapsed_seconds"), "best_f1": row.get("best_score")}
                  for row in results)):
        points = []
        for row in rows:
            elapsed, score = number(row.get("elapsed_seconds")), number(row.get("best_f1"))
            if elapsed is not None and elapsed >= 0 and score is not None:
                points.append((elapsed, score))
        if points:
            return sorted(points)
    return []


def wall_breakdown(spans, wall):
    boundaries = []
    generation = "llm_generate" if any(span.get("name") == "llm_generate" for span in spans) else "llm_request"
    for span in spans:
        name = span.get("name")
        if name not in (generation, "candidate_evaluation", "initial_evaluation"):
            continue
        start, duration = number(span.get("ts")), number(span.get("dur"))
        if start is not None and duration is not None and duration > 0:
            category = int(name != generation)
            boundaries.extend(((start, category, 1), (start + duration, category, -1)))
    if not boundaries or wall is None or wall <= 0:
        return None
    active = [0, 0]
    durations = [0.0] * 4
    previous = min(boundaries)[0]
    for timestamp, category, change in sorted(boundaries):
        state = int(active[0] > 0) + 2 * int(active[1] > 0)
        durations[state] += (timestamp - previous) / 1_000_000
        active[category] += change
        previous = timestamp
    covered = sum(durations[1:])
    if covered > wall + 1e-6:
        return None
    return *durations[1:], max(0.0, wall - covered)


def generation_share(spans, trace, wall=None):
    loop_wall = number(wall)
    if loop_wall is None:
        loop_wall = number(trace.get("traced_wall_seconds"))
    if loop_wall is None:
        bounds = [(start, start + duration) for span in spans
                  if (start := number(span.get("ts"))) is not None
                  and (duration := number(span.get("dur"))) is not None and duration >= 0]
        if bounds:
            loop_wall = (max(end for _, end in bounds) - min(start for start, _ in bounds)) / 1_000_000
    breakdown = wall_breakdown(spans, loop_wall)
    if breakdown is None:
        return None
    generation_only, _, overlap, _ = breakdown
    return 100 * (generation_only + overlap) / loop_wall


def load_run(base, output):
    parent = base.parent if base.name == "evolution" else base
    wrapper = read_json(parent / "summary.json")
    metadata = read_json(base / "run_metadata.json") or wrapper.get("run") or {}
    trace = read_json(base / "trace_summary.json") or wrapper.get("trace_summary") or {}
    best = read_json(base / "best/best_program_info.json") or wrapper.get("best") or {}
    seed = metadata.get("seed")
    if seed is None:
        match = re.fullmatch(r"seed_(\d+)", parent.name)
        if not match:
            raise ValueError(f"Cannot identify seed for {base}")
        seed = match[1]

    events = read_json(base / "loop_trace.json").get("traceEvents") or []
    spans = [event for event in events if event.get("ph") == "X"]
    results = [span.get("args") or {} for span in spans if span.get("name") == "iteration_result"]
    requests = [span.get("args") or {} for span in spans if span.get("name") == "llm_request"]
    wall = number(metadata.get("wall_seconds_including_cleanup"))
    budget = number(metadata.get("budget_seconds"))
    limit = min(numbers((wall, budget)), default=None)
    points = score_curve(base, trace, results)
    curve = [(elapsed, score) for elapsed, score in points if limit is None or elapsed <= limit]
    best_f1 = max((score for _, score in curve), default=None)
    if not points:
        best_f1 = first_number((best.get("metrics") or {}).get("f1"), trace.get("final_best_f1"))
    if curve and limit is not None and curve[-1][0] < limit:
        curve.append((limit, best_f1))
    crossing = next((elapsed for elapsed, score in curve if score >= TARGET), None)
    if crossing is None and number(metadata.get("target_dev_f1")) == TARGET:
        recorded = number(metadata.get("time_to_target_seconds"))
        if recorded is not None and 0 <= recorded and (limit is None or recorded <= limit):
            crossing = recorded
    target_status = "reached" if crossing is not None else "unknown"
    if crossing is None and best_f1 is not None and best_f1 < TARGET:
        target_status = "not_reached"

    valid = number((trace.get("programs") or {}).get("valid"))
    graded = [row for row in results if row.get("outcome") == "graded"]
    if valid is None and results and all(isinstance(row.get("valid"), (bool, int)) for row in graded):
        valid = sum(bool(row["valid"]) for row in graded)
    tokens = number((trace.get("llm") or {}).get("completion_tokens"))
    if tokens is None:
        counted = numbers(row.get("completion_tokens") for row in requests)
        if counted and len(counted) == len(requests):
            tokens = sum(counted)

    trace_dir = base / "traces"
    latency = phase_means(trace.get("serving_latency") or {}, trace_dir)
    server_samples = list(read_csv(trace_dir / "vllm_metrics.csv"))
    running = numbers(row.get("requests_running") for row in server_samples)
    if not running:
        running = numbers((event.get("args") or {}).get("value") for event in events
                          if event.get("name") == "vLLM requests_running")
    kv_usage = numbers(row.get("kv_cache_usage") for row in server_samples)
    if not kv_usage:
        kv_usage = numbers((event.get("args") or {}).get("value") for event in events
                           if event.get("name") == "vLLM kv_cache_usage")
    peak_vram = number((trace.get("gpu") or {}).get("peak_memory_used_mib"))
    if peak_vram is None:
        memory = numbers(row.get("gpu_mem_used_mib") for row in read_csv(trace_dir / "gpu_samples.csv"))
        if not memory:
            memory = numbers((event.get("args") or {}).get("used") for event in events
                             if event.get("name") == "GPU memory used MiB")
        peak_vram = max(memory, default=None)

    itl = latency["inter_token_latency"]
    row = {
        "seed": int(seed),
        "result_dir": os.path.relpath(base, output),
        "budget_s": budget,
        "wall_s": wall,
        "target_status": target_status,
        "valid_candidates": valid,
        "output_tokens": tokens,
        "best_search_f1": best_f1,
        "time_to_f1_0_50_s": crossing,
        "valid_candidates_per_min": valid * 60 / wall if valid is not None and wall and wall > 0 else None,
        "output_tokens_per_s": tokens / wall if tokens is not None and wall and wall > 0 else None,
        "llm_generation_share_of_loop_pct": generation_share(spans, trace, wall),
        "mean_prefill_s": latency["prefill_time"],
        "mean_decode_s": latency["decode_time"],
        "mean_itl_ms": itl * 1000 if itl is not None else None,
        "peak_vram_mib": peak_vram,
        "mean_running_requests": statistics.mean(running) if running else None,
        "peak_running_requests": max(running, default=None),
        "peak_kv_cache_usage_pct": 100 * max(kv_usage) if kv_usage else None,
    }
    return row, curve, wall_breakdown(spans, wall)


def summary_row(metric, per_seed, values, missing=(), misses=()):
    return {
        "metric": metric, **per_seed,
        "mean": statistics.mean(values) if values else None,
        "sample_stddev": statistics.stdev(values) if len(values) > 1 else None,
        "n": len(values),
        "missing_seeds": " ".join(map(str, missing)),
        "not_reached_seeds": " ".join(map(str, misses)),
    }


def aggregate(rows, profiles=()):
    for metric in METRICS:
        per_seed = {f"seed_{row['seed']}": row[metric] for row in rows}
        values = numbers(per_seed.values())
        misses = [row["seed"] for row in rows if metric == "time_to_f1_0_50_s"
                  and row["target_status"] == "not_reached"]
        missing = [row["seed"] for row in rows if row[metric] is None and row["seed"] not in misses]
        yield summary_row(metric, per_seed, values, missing, misses)
    for metric in PROFILE_METRICS:
        values = numbers(profile.get(metric) for profile in profiles)
        yield summary_row(metric, {}, values)


def diagnostic_dirs(paths):
    suites = {base.parent.parent if base.name == "evolution" else base.parent for base in paths}
    return [suite / "diagnostic_profile" for suite in sorted(suites)]


def interval_coverage_pct(intervals):
    ordered = sorted(intervals)
    first, end = ordered[0]
    covered = end - first
    for start, stop in ordered[1:]:
        covered += max(0, stop - max(start, end))
        end = max(end, stop)
    return 100 * covered / (end - first)


def trace_profile(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        # Preserve sub-microsecond precision when adding durations to large timestamps.
        events = json.load(stream, parse_float=Decimal).get("traceEvents") or []
    activity = []
    kernels = []
    for event in events:
        category = event.get("cat")
        if event.get("ph") != "X" or category not in GPU_ACTIVITY:
            continue
        start, duration = event.get("ts"), event.get("dur")
        if (not isinstance(start, (int, Decimal)) or not isinstance(duration, (int, Decimal))
                or duration <= 0):
            continue
        interval = (start, start + duration)
        activity.append(interval)
        if category == "kernel":
            kernels.append((interval, duration, event.get("name", "").lower()))
    if not kernels:
        return {}
    total = sum(duration for _, duration, _ in kernels)
    gemv = sum(duration for _, duration, name in kernels if "gemv" in name)
    gemm = sum(duration for _, duration, name in kernels if "gemm" in name and "gemv" not in name)
    return {
        "gemv_share_of_gpu_kernel_time_pct": 100 * gemv / total,
        "gemm_share_of_gpu_kernel_time_pct": 100 * gemm / total,
        "gpu_busy_time_pct": interval_coverage_pct(activity),
        "inter_kernel_idle_time_pct": 100 - interval_coverage_pct(interval for interval, _, _ in kernels),
    }


def load_profile(directory):
    profile = read_json(directory / "kernel_summary.json")
    saved_trace = Path(profile.get("file") or "").name
    trace_dir = directory / "gpu_kernel_trace"
    traces = [*trace_dir.glob("*.pt.trace.json"), *trace_dir.glob("*.pt.trace.json.gz")]
    for path in sorted(traces, key=lambda path: (path.name == saved_trace, path.stat().st_size), reverse=True):
        if metrics := trace_profile(path):
            return metrics

    # Older summaries include transfers in the kernel mix and GPU idle calculation.
    busy = number(profile.get("gpu_busy_fraction"))
    return {"gpu_busy_time_pct": 100 * busy} if busy is not None else {}


def gpu_diagnostics(paths, rows, output):
    for directory in diagnostic_dirs(paths):
        path = directory / "kernel_summary.json"
        if not path.is_file():
            for metric in (
                "gemv_share_of_gpu_event_time",
                "gpu_busy_time",
                "inter_kernel_idle_time",
            ):
                yield {
                    "metric": metric,
                    "value_pct": None,
                    "scope": "not reported - diagnostic profile unavailable",
                    "profile_window_s": None,
                    "source": os.path.relpath(path, output),
                }
            continue
        profile = read_json(path)
        kernel_mix = profile.get("kernel_time_share_by_family") or {}
        for metric, fraction in (
            ("gemv_share_of_gpu_event_time", kernel_mix.get("matrix_times_vector_gemv")),
            ("gpu_busy_time", profile.get("gpu_busy_fraction")),
            ("inter_kernel_idle_time", profile.get("gpu_idle_between_kernels_fraction")),
        ):
            value = number(fraction)
            yield {
                "metric": metric, "value_pct": 100 * value if value is not None else None,
                "scope": "diagnostic profile", "profile_window_s": number(profile.get("window_seconds")),
                "source": os.path.relpath(path, output),
            }
    observed = [row for row in rows if row["peak_kv_cache_usage_pct"] is not None]
    yield {
        "metric": "peak_observed_kv_cache_usage",
        "value_pct": max((row["peak_kv_cache_usage_pct"] for row in observed), default=None),
        "scope": "seeds with samples: " + ", ".join(str(row["seed"]) for row in observed),
        "profile_window_s": None,
        "source": "runs.csv",
    }


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def plot_search_progress(axis, runs):
    colors = ("#0072B2", "#D55E00", "#007A5E")
    missing = []
    for index, (row, curve, _) in enumerate(runs):
        if not curve:
            missing.append(str(row["seed"]))
            continue
        elapsed, scores = zip(*curve)
        minutes = [seconds / 60 for seconds in elapsed]
        changes = [0] + [point for point in range(1, len(scores)) if scores[point] > scores[point - 1]]
        axis.step(minutes, scores, where="post", label=f"Seed {row['seed']}",
                  color=colors[index % len(colors)], linestyle="-", marker="o",
                  markersize=3, markevery=changes, linewidth=1.35)
    if missing:
        axis.text(0.98, 0.03, "Curve unavailable for " + ", ".join(missing),
                  ha="right", transform=axis.transAxes, fontsize="small")
    axis.axhline(TARGET, ls=":", color="#555555", linewidth=1, label=f"Target {TARGET:.2f}", zorder=1)
    axis.set(xlabel="Elapsed time (min)", ylabel="Best search F1", xlim=(0, None), ylim=(0, None))
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncols=2, frameon=False)


def plot_wall_time(axis, runs, labels):
    parts = ("LLM only", "Evaluation only", "Overlap", "Other / untraced")
    colors = ("#356F9D", "#E69F00", "#8F6DA9", "#ADB5BD")
    for index, (_, _, breakdown) in enumerate(runs):
        if breakdown is None:
            axis.text(index, 0.02, "n/a", ha="center", transform=axis.get_xaxis_transform())
            continue
        bottom = 0.0
        for part, seconds, color in zip(parts, breakdown, colors):
            if seconds > 0:
                minutes = seconds / 60
                axis.bar(index, minutes, bottom=bottom, label=part, color=color, width=0.57)
                bottom += minutes
        axis.annotate(f"{bottom:.2f}", (index, bottom), xytext=(0, 3), textcoords="offset points",
                      ha="center", va="bottom", fontsize="small")
    handles, names = axis.get_legend_handles_labels()
    if handles:
        unique = dict(zip(names, handles))
        shown = [part for part in parts if part in unique]
        axis.legend([unique[part] for part in shown], shown, loc="upper center",
                    bbox_to_anchor=(0.5, -0.24), ncols=len(shown), frameon=False,
                    handlelength=1.1, handletextpad=0.45, columnspacing=0.9)
    axis.set_xticks(range(len(labels)), labels)
    axis.set(xlabel="Seed", ylabel="Wall time (min)", xlim=(-0.6, len(labels) - 0.4), ylim=(0, None))
    axis.margins(y=0.14)


def plot_server_latency(axis, runs, labels):
    for metric, label, offset, color in (("mean_prefill_s", "Prefill", -0.18, "#356F9D"),
                                         ("mean_decode_s", "Decode", 0.18, "#E69F00")):
        values = [row[metric] for row, _, _ in runs]
        for index, value in enumerate(values):
            if value is None:
                axis.text(index + offset, 0.02, "n/a", ha="center", fontsize="small",
                          transform=axis.get_xaxis_transform())
        axis.bar([index + offset for index, value in enumerate(values) if value is not None],
                 [value for value in values if value is not None], width=0.34, color=color, label=label)
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.21), ncols=2, frameon=False)
    axis.set_xticks(range(len(labels)), labels)
    axis.set(title="Server phase latency", xlabel="Seed", ylabel="Mean seconds per request",
             xlim=(-0.6, len(labels) - 0.4), ylim=(0, None))


def plot(output, runs, pyplot):
    labels = [str(row["seed"]) for row, _, _ in runs]
    style = {
        "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10,
        "axes.titleweight": "bold", "axes.labelsize": 9, "legend.fontsize": 8,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.7,
        "axes.grid": True, "axes.grid.axis": "y", "axes.axisbelow": True,
        "grid.color": "#DDE2E6", "grid.linewidth": 0.55, "figure.facecolor": "white",
        "savefig.facecolor": "white",
    }
    with pyplot.rc_context(style):
        figure, (progress_axis, wall_axis) = pyplot.subplots(
            1, 2, figsize=(7.2, 3.35), width_ratios=(1.3, 1), layout="constrained",
        )
        plot_search_progress(progress_axis, runs)
        plot_wall_time(wall_axis, runs, labels)
        progress_axis.set_title("(a) Search Progress", loc="left", pad=8)
        wall_axis.set_title("(b) Evolution Loop Breakdown", loc="left", pad=8)
        figure.savefig(output / "f1_and_wall_time.png", dpi=300)
        pyplot.close(figure)

        figure, progress_axis = pyplot.subplots(figsize=(5.2, 3.35), layout="constrained")
        plot_search_progress(progress_axis, runs)
        progress_axis.set_title("Best search F1 over time", loc="left", pad=8)
        figure.savefig(output / "best_f1_vs_elapsed.png", dpi=300)
        pyplot.close(figure)

        figure, phase_axis = pyplot.subplots(figsize=(4.2, 3.15), layout="constrained")
        plot_server_latency(phase_axis, runs, labels)
        figure.savefig(output / "server_phase_latency.png", dpi=300)
        pyplot.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, nargs="+", help="Suite directory or individual run directories")
    parser.add_argument("-o", "--output", type=Path, required=True, help="Report directory")
    args = parser.parse_args()
    output = args.output.resolve()
    paths = set()
    for result in args.results:
        found = run_paths(result.resolve())
        if not found:
            parser.error(f"No HPML runs found in {result}")
        paths.update(found)
    try:
        runs = sorted((load_run(path, output) for path in sorted(paths)), key=lambda run: run[0]["seed"])
        rows = [row for row, _, _ in runs]
        diagnostics = list(gpu_diagnostics(paths, rows, output))
        profiles = [load_profile(directory) for directory in diagnostic_dirs(paths)]
    except (OSError, ValueError, EOFError) as error:
        parser.error(str(error))
    if len({row["seed"] for row in rows}) != len(rows):
        parser.error("Duplicate seeds. Analyze each experimental configuration in a separate report.")
    try:
        import matplotlib
    except ImportError:
        parser.error("Matplotlib is needed for the figures. Use the HPML Python environment or install matplotlib.")
    matplotlib.use("Agg")
    from matplotlib import pyplot

    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "runs.csv", rows)
    write_csv(output / "summary.csv", list(aggregate(rows, profiles)))
    write_csv(output / "gpu_diagnostics.csv", diagnostics)
    definitions = Path(__file__).with_name("metrics.md").resolve()
    if definitions != output / "metrics.md":
        (output / "metrics.md").write_bytes(definitions.read_bytes())
    plot(output, runs, pyplot)
    print(f"Wrote report for {len(rows)} run(s) to {output}")


if __name__ == "__main__":
    main()
