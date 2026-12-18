import argparse
import csv
import math
import statistics
import sys
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[1] / "Results" / "anomaly_detection" / "quantization" / "data"
BASELINE = "bf16-w1"
BATCHED = "bf16-w34"
FP8 = "fp8-w34-cap64"
SEEDS = (42, 43, 44)
COUNTS = ("output_tokens", "generated_replies", "valid_candidates", "distinct_valid", "graded", "invalid")
RATES = ("output_tps", "valid_per_min", "output_tps_with_cleanup", "valid_per_min_with_cleanup")
SCORES = ("search_f1", "heldout_f1")
CHECKED_METRICS = COUNTS + RATES + SCORES


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        yield from csv.DictReader(source)


def check(label, calculated, recorded):
    if not math.isclose(calculated, float(recorded), rel_tol=1e-9, abs_tol=1e-10):
        raise ValueError(f"{label}: calculated {calculated:.10g}, recorded {recorded}")


def f1(precision, recall):
    if not (0 <= precision <= 1 and 0 <= recall <= 1):
        raise ValueError("precision and recall must be between 0 and 1")
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def calculate(row):
    metrics = {key: int(row[key]) for key in COUNTS}
    valid = metrics["valid_candidates"]
    distinct = metrics["distinct_valid"]
    if min(metrics.values()) < 0 or distinct > valid or valid + metrics["invalid"] != metrics["graded"]:
        raise ValueError("inconsistent program or token counts")

    budget = float(row["budget_s"])
    elapsed = float(row["wall_s_including_cleanup"])
    if not (0 < budget <= elapsed < math.inf):
        raise ValueError("expected a positive budget and elapsed time including cleanup")

    metrics["search_f1"] = f1(float(row["search_precision_saved"]), float(row["search_recall_saved"]))
    metrics["heldout_f1"] = f1(float(row["heldout_precision"]), float(row["heldout_recall"]))
    for suffix, seconds in (("", budget), ("_with_cleanup", elapsed)):
        metrics["output_tps" + suffix] = metrics["output_tokens"] / seconds
        metrics["valid_per_min" + suffix] = 60 * valid / seconds
        metrics["distinct_per_min" + suffix] = 60 * distinct / seconds
    for key in RATES + SCORES:
        check(key, metrics[key], row[key])
    return metrics


def load_runs(path):
    groups = {}
    for row in read_csv(path):
        name, seed = row["configuration"], int(row["seed"])
        runs = groups.setdefault(name, {})
        if seed in runs:
            raise ValueError(f"{name}: duplicate seed {seed}")
        try:
            runs[seed] = calculate(row)
        except (ValueError, KeyError, TypeError) as error:
            raise ValueError(f"{name} seed {seed}: {error}") from error

    for name in (BASELINE, BATCHED, FP8):
        if name not in groups:
            raise ValueError(f"missing configuration {name}")
    for name, runs in groups.items():
        if set(runs) != set(SEEDS):
            raise ValueError(f"{name}: expected seeds {SEEDS}, found {sorted(runs)}")
    order = [BASELINE, BATCHED, FP8]
    order.extend(sorted(set(groups) - set(order)))
    return {name: groups[name] for name in order}


def summarize(runs):
    stats = {}
    for key in runs[SEEDS[0]]:
        values = [run[key] for run in runs.values()]
        stats[key] = (statistics.mean(values), statistics.stdev(values))
    return stats


def validate_aggregate(path, summaries):
    expected = {(name, key) for name in summaries for key in CHECKED_METRICS}
    seen = set()
    for row in read_csv(path):
        name, key = row["configuration"], row["metric"]
        if key not in CHECKED_METRICS:
            continue
        if name not in summaries:
            raise ValueError(f"{name}: missing from per_seed.csv")
        if (name, key) in seen:
            raise ValueError(f"{name}: duplicate aggregate for {key}")
        seen.add((name, key))
        mean, sd = summaries[name][key]
        for field, value in (("n", len(SEEDS)), ("seeds_total", len(SEEDS)), ("mean", mean), ("sample_sd", sd)):
            check(f"{name} {key} {field}", value, row[field])
    if expected - seen:
        raise ValueError(f"missing aggregates: {sorted(expected - seen)}")
    return len(seen)


def show_quality(groups, summaries):
    print("\nF1 is mean +/- sample SD. Repeats are counted within each run and pooled across seeds.")
    print(f"{'Configuration':<34} {'Search F1':>15} {'Held-out F1':>15} {'Repeats / valid':>17} {'Repeat %':>9}")
    for name, runs in groups.items():
        valid = sum(r["valid_candidates"] for r in runs.values())
        repeats = valid - sum(r["distinct_valid"] for r in runs.values())
        share = f"{repeats / valid:.1%}" if valid else "n/a"
        scores = ["{:.3f} +/- {:.3f}".format(*summaries[name][key]) for key in SCORES]
        print(f"{name:<34} {scores[0]:>15} {scores[1]:>15} {repeats:>9} / {valid:>5} {share:>9}")
    replies = summaries[FP8]["generated_replies"][0]
    reference = summaries[BATCHED]["generated_replies"][0]
    if reference:
        gain = replies / reference - 1
        print(f"Mean replies per run at 34 workers: BF16 {reference:.1f}, FP8 {replies:.1f} ({gain:+.1%})")


def show_rates(summaries, suffix, title):
    token_key = "output_tps" + suffix
    baseline = summaries[BASELINE][token_key][0]
    batched = summaries[BATCHED][token_key][0]
    if not baseline or not batched:
        raise ValueError("zero reference token throughput")
    print(f"\n{title}. Token rate compared with 1-worker and 34-worker BF16.")
    print(f"{'Configuration':<34} {'Tokens/s':>9} {'vs 1':>9} {'vs 34':>9} {'Valid/min':>11} {'Distinct/min':>13}")
    for name, stats in summaries.items():
        tokens = stats[token_key][0]
        valid = stats["valid_per_min" + suffix][0]
        distinct = stats["distinct_per_min" + suffix][0]
        print(
            f"{name:<34} {tokens:9.2f} {tokens / baseline:8.2f}x {tokens / batched - 1:+9.1%}"
            f" {valid:11.2f} {distinct:13.2f}"
        )
    for label, metric in (("valid/min", "valid_per_min" + suffix), ("distinct/min", "distinct_per_min" + suffix)):
        reference = summaries[BATCHED][metric][0]
        if reference:
            gain = summaries[FP8][metric][0] / reference - 1
            print(f"FP8 vs BF16 at 34 workers, {label}: {gain:+.1%}")


def show_pairs(groups):
    print("\n34 workers, FP8 minus BF16 by seed (rates include cleanup)")
    print(f"{'Seed':>4} {'Tokens/s':>11} {'Valid/min':>11} {'Distinct/min':>14} {'Search F1':>12} {'Held-out F1':>13}")
    keys = ("output_tps_with_cleanup", "valid_per_min_with_cleanup", "distinct_per_min_with_cleanup", *SCORES)
    for seed in SEEDS:
        a, b = groups[BATCHED][seed], groups[FP8][seed]
        tokens, valid, distinct, search, heldout = (b[k] - a[k] for k in keys)
        print(f"{seed:4} {tokens:+11.2f} {valid:+11.2f} {distinct:+14.2f} {search:+12.4f} {heldout:+13.4f}")


def main():
    parser = argparse.ArgumentParser(description="Recompute and validate the ThetaEvolve quantization results.")
    parser.add_argument(
        "--data-dir", type=Path, default=DATA_DIR, help="Directory containing per_seed.csv and aggregate.csv"
    )
    args = parser.parse_args()
    try:
        groups = load_runs(args.data_dir / "per_seed.csv")
        summaries = {name: summarize(runs) for name, runs in groups.items()}
        checked = validate_aggregate(args.data_dir / "aggregate.csv", summaries)
        show_quality(groups, summaries)
        show_rates(summaries, "_with_cleanup", "Elapsed time including cleanup")
        show_rates(summaries, "", "Recorded counts divided by search budget")
        show_pairs(groups)
        print(f"\nPASS: {len(groups)} configurations, {len(SEEDS)} seeds each, {checked} aggregate rows verified.")
    except (OSError, csv.Error, KeyError, TypeError, ValueError) as error:
        print(f"FAIL: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
