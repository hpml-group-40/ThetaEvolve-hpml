"""Recompute the handoff's analysis from its archived inputs."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import fmean, stdev
from zipfile import ZipFile

from analyze import main as analyze

QUANTIZED = ["fp8-w34-cap64", "gptq-int4-w34-cap64", "gptq-int8-w34-cap64", "awq-w34-cap64"]
TUNED = "fresh-replay-gptq-int4-w24-cap64"
ORDER = ["bf16-w34", *QUANTIZED, "bf16-w1", "fp8-w1-cap1", TUNED]
METRICS = (
    "output_tps", "output_tps_with_cleanup", "valid_per_min", "valid_per_min_with_cleanup",
    "search_f1", "heldout_f1", "heldout_precision", "heldout_recall", "target_seconds",
    "ttft_s", "itl_ms", "weight_gib", "kv_tokens", "peak_kv_pct", "peak_gpu_mib",
    "prefill_s", "decode_s", "gpu_energy_wh", "preemptions",
)
FAMILIES = (
    "matrix_times_vector_gemv", "matrix_times_matrix_gemm", "fp8_matrix_multiply",
    "quantized_matrix_multiply", "quantization", "dequantization", "attention",
    "kv_cache", "activation_and_norm", "memory_copy", "other",
)

def read_csv(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))

def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def summarize_profiles(out, groups, reference_archive, campaign_archive):
    rows = {row["configuration"]: row for row in read_csv(out/"kernel_profiles.csv")}
    corrected = []
    with ZipFile(reference_archive) as reference, ZipFile(campaign_archive) as campaign:
        for config in ORDER:
            row = rows[config]
            if config in ("bf16-w1", "bf16-w34"):
                folder = {"bf16-w1": "baseline_suite_20261122_v2", "bf16-w34": "batch34_suite_20261210"}[config]
                archive = reference
            else:
                folder = f"quantization/{config}"
                archive = campaign
            profile = json.loads(archive.read(f"{folder}/diagnostic_profile/kernel_summary.json"))
            shares = dict(profile["kernel_time_share_by_family"])
            original_other = shares.get("other", 0)
            # The archived per-symbol durations retain the original Marlin kernel names.
            marlin_seconds = sum(seconds for name, seconds in profile.get("unknown_kernel_seconds", {}).items()
                                  if "marlin::Marlin<" in name) if archive is campaign else 0.0
            marlin_share = marlin_seconds / profile["summed_gpu_event_seconds"]
            if marlin_share:
                shares["quantized_matrix_multiply"] = shares.get("quantized_matrix_multiply", 0) + marlin_share
                shares["other"] -= marlin_share
            assert abs(sum(shares.values()) - 1) < 1e-6
            workers = int(groups[config][42]["workers"])
            corrected.append({
                "configuration": config,
                "workers": workers,
                "completed": row["status"] == "complete",
                "profile_kind": "full-decode" if workers > 1 else "single-worker diagnostic",
                "verified_full_decode": workers > 1 and row["valid_window"] == "True",
                "active_start": row["active_start"],
                "active_stop": row["active_stop"],
                "min_active": row["min_active"],
                "gpu_events": profile["gpu_events"],
                "window_s": float(row["window_s"]),
                "busy_fraction": float(row["busy_fraction"]),
                "packaged_other_fraction": original_other,
                "named_marlin_reclassified_fraction": marlin_share,
                **{name: shares.get(name, 0) for name in FAMILIES},
            })
    write_csv(out/"kernel_profiles.csv", corrected)

def summarize_pairs(out, groups):
    comparisons = [("bf16-w34", config) for config in QUANTIZED] + [
        ("gptq-int4-w34-cap64", TUNED),
        ("gptq-int8-w34-cap64", "gptq-int4-w34-cap64"),
        ("bf16-w1", "fp8-w1-cap1"),
    ]
    rows = []
    for reference, candidate in comparisons:
        for metric in METRICS:
            a = [float(groups[reference][seed][metric]) for seed in (42, 43, 44)]
            b = [float(groups[candidate][seed][metric]) for seed in (42, 43, 44)]
            differences = [right - left for left, right in zip(a, b)]
            rows.append({
                "reference": reference, "candidate": candidate, "metric": metric, "n": len(a),
                "reference_mean": fmean(a), "candidate_mean": fmean(b),
                "difference_of_means": fmean(differences),
                "sample_sd_of_paired_differences": stdev(differences),
                "candidate_minus_reference_seed_42": differences[0],
                "candidate_minus_reference_seed_43": differences[1],
                "candidate_minus_reference_seed_44": differences[2],
                "percent_change_of_means": (fmean(b) / fmean(a) - 1) * 100 if fmean(a) else "",
            })
    write_csv(out/"paired_comparisons.csv", rows)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path, help="Curated bf16-reference.zip from the team package")
    parser.add_argument("campaign", type=Path, help="Final quantization campaign ZIP from the team package")
    parser.add_argument("--out", required=True, type=Path, help="Directory for rebuilt tables")
    args = parser.parse_args()
    for archive in (args.reference, args.campaign):
        if not archive.is_file():
            parser.error(f"Archive does not exist: {archive}")
    analyze([str(args.reference), str(args.campaign), "--out", str(args.out),
             "--selected-config", "fp8-w34-cap64", "--no-plots"])
    groups = defaultdict(dict)
    for row in read_csv(args.out / "per_seed.csv"):
        groups[row["configuration"]][int(row["seed"])] = row
    assert set(groups) == set(ORDER) and all(set(group) == {42, 43, 44} for group in groups.values())
    summarize_profiles(args.out, groups, args.reference, args.campaign)
    summarize_pairs(args.out, groups)

if __name__ == "__main__":
    main()
