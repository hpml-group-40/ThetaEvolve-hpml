#!/usr/bin/env python3
"""Import archived Group 40 experiments into the EXISTING W&B project.

Dry-run is local only; no SDK, GPU, model or repository is required.
Upload uses the signed-in W&B account. No secrets, logs or source code are uploaded.
"""
import argparse
import collections
import csv
import io
import json
import math
import os
import statistics
import sys
import zipfile
from pathlib import Path

ENTITY = "sandro-sayad2004-columbia-university"
PROJECT = "thetaevolve-single-gpu"
PROJECT_PATH = f"{ENTITY}/{PROJECT}"
OLD_REPORT = "https://wandb.ai/" + PROJECT_PATH + "/reports/ThetaEvolve-HPML-Group-40--VmlldzoxODQyMTMwMQ=="
RUNS_URL = "https://forge.coreweave.com/wandb/" + PROJECT_PATH + "/table"
CONFIGS = {
    "bf16-w1": ("baseline_suite_20261122_v2", "baseline", "BF16, 1 worker"),
    "bf16-w34": ("batch34_suite_20261210", "batched-bf16", "BF16, 34 workers"),
    "fp8-w34-cap64": ("fp8-w34-cap64", "fp8-34", "FP8, 34 workers"),
    "gptq-int4-w34-cap64": ("gptq-int4-w34-cap64", "gptq-int4-34", "GPTQ INT4, 34 workers"),
    "gptq-int8-w34-cap64": ("gptq-int8-w34-cap64", "gptq-int8-34", "GPTQ INT8, 34 workers"),
    "awq-w34-cap64": ("awq-w34-cap64", "awq-int4-34", "AWQ INT4, 34 workers"),
    "fp8-w1-cap1": ("fp8-w1-cap1", "fp8-1", "FP8, 1 worker"),
    "fresh-replay-gptq-int4-w24-cap64": ("fresh-replay-gptq-int4-w24-cap64", "gptq-int4-24", "GPTQ INT4, 24 workers"),
}
BASE_IDS = {"baseline_suite_20261122_v2-seed42", "baseline_suite_20261122_v2-seed43",
            "baseline_suite_20261122_v2-seed44", "baseline_suite_20261122_v2-kernel-profile"}
PROFILE_FAMILIES = ("matrix_times_vector_gemv", "matrix_times_matrix_gemm", "attention",
                    "fp8_matrix_multiply", "quantized_matrix_multiply", "quantization",
                    "dequantization", "kv_cache", "activation_and_norm", "memory_copy", "other")
REQUIRED_METRICS = ("output_tps_with_cleanup", "output_tps", "valid_per_min_with_cleanup",
                    "valid_per_min", "search_f1", "heldout_f1", "target_seconds",
                    "peak_gpu_mib", "gpu_mean_pct", "weight_gib", "kv_tokens")


def scalar(value):
    if value is None or value == "":
        return None
    if value in ("True", "False"):
        return value == "True"
    try:
        v = float(value)
        if not math.isfinite(v):
            return None
        return int(v) if v.is_integer() else v
    except (ValueError, TypeError):
        return value


def numbers(row):
    return {k: x for k, v in row.items() if isinstance((x := scalar(v)), (int, float)) and not isinstance(x, bool)}


def present(row):
    return {k: x for k, v in row.items() if (x := scalar(v)) is not None}


def csv_data(z, name):
    return list(csv.DictReader(io.StringIO(z.read(name).decode("utf-8-sig"))))


def unique_suffix(z, suffix):
    matches = [n for n in z.namelist() if n.endswith(suffix) and "__MACOSX" not in n]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one {suffix}; found {matches}")
    return matches[0]


def table(z, filename):
    return csv_data(z, unique_suffix(z, "/data/" + filename))


def inner(z, suffix):
    return zipfile.ZipFile(io.BytesIO(z.read(unique_suffix(z, suffix))))


def telemetry(z, path, wall):
    trace = json.loads(z.read(path + "/evolution/loop_trace.json"))
    point = next(e for e in trace["traceEvents"] if e.get("name") == "iteration_result"
                 and "elapsed_seconds" in e.get("args", {}))
    origin = point["ts"] / 1e6 - float(point["args"]["elapsed_seconds"])
    history = []
    # First recorded sample in each five-second bucket. No interpolated values.
    sources = [
        ("gpu_samples.csv", {"gpu_util_percent": "gpu/utilization_percent",
           "gpu_mem_used_mib": "gpu/memory_used_mib", "gpu_power_watts": "gpu/power_watts",
           "gpu_mem_util_percent": "gpu/memory_controller_utilization_percent"}),
        ("vllm_metrics.csv", {"generation_tokens_per_second": "server/generation_tokens_per_second",
           "kv_cache_usage": "server/kv_cache_usage", "requests_running": "server/requests_running",
           "requests_waiting": "server/requests_waiting", "preemptions_total": "server/preemptions_total",
           "generation_tokens_total": "server/generation_tokens_total"}),
    ]
    for filename, mapping in sources:
        rows = csv_data(z, path + "/evolution/traces/" + filename)
        seen = set()
        for row in rows:
            elapsed = float(row["epoch_seconds"]) - origin
            if not 0 <= elapsed <= wall:
                continue
            bucket = int(elapsed / 5)
            if bucket in seen:
                continue
            seen.add(bucket)
            vals = {dest: val for src, dest in mapping.items()
                    if isinstance((val := scalar(row.get(src))), (int, float))}
            if "gpu/memory_used_mib" in vals:
                vals["gpu/memory_used_gib"] = vals["gpu/memory_used_mib"] / 1024
            history.append({"elapsed_seconds": elapsed, **vals})
        if not seen:
            raise ValueError(f"No in-window telemetry for {path}/{filename}")
    return history


def load_archive(archive):
    payloads = []
    with zipfile.ZipFile(archive) as z, inner(z, "/raw/bf16-reference.zip") as ref, inner(z, "/raw/thetaevolve-20261215T070500.892368Z.zip") as quant:
        seeds = table(z, "per_seed.csv")
        profiles = table(z, "kernel_profiles.csv")
        sweeps = table(z, "sweep.csv")
        curves = collections.defaultdict(list)
        for r in table(z, "convergence.csv"):
            curves[(r["configuration"], int(r["seed"]))].append(r)
        if len(seeds) != 24 or len(profiles) != 8 or len(sweeps) != 21:
            raise ValueError(f"Unexpected archive counts: {len(seeds)}, {len(profiles)}, {len(sweeps)}")
        observed = {(r["configuration"], int(r["seed"])) for r in seeds}
        expected = {(c, s) for c in CONFIGS for s in (42, 43, 44)}
        if observed != expected:
            raise ValueError("Seed coverage is not the expected 8 configurations x 3 seeds.")
        for r in sorted(seeds, key=lambda r: (list(CONFIGS).index(r["configuration"]), int(r["seed"]))):
            c, s = r["configuration"], int(r["seed"])
            suite, group, label = CONFIGS[c]
            m = numbers(r)
            missing = [k for k in REQUIRED_METRICS if k not in m]
            if missing:
                raise ValueError(f"{c}/{s}: missing {missing}")
            if int(m["budget_s"]) != 900:
                raise ValueError(f"Unexpected budget for {c}/{s}")
            config = {k: scalar(r.get(k)) for k in ("configuration","seed","model","revision",
                "quantization","dtype","kv_dtype","workers","scheduler_cap","context","gpu_name",
                "driver","vllm","torch","transformers","commit","budget_s","source","data_hashes",
                "heldout_sha256","heldout_provenance","prefix_cache_disabled","attention","chunked_prefill")}
            config.update({"run_type": "timed_run", "format": label, "loop_workers": int(m["workers"]),
                           "model_revision": r["revision"], "target_search_f1": 0.50,
                           "budget_seconds": 900, "import_source": "Group40 archived measurements",
                           "telemetry_sampling": "first actual sample per 5 s bucket"})
            config = {k: v for k, v in config.items() if v is not None}
            summary = {k: v for k, v in m.items() if k not in ("seed","workers")}
            summary.update({
                "summary/best_search_f1": m["search_f1"],
                "summary/heldout_f1": m["heldout_f1"],
                "summary/heldout_precision": m["heldout_precision"],
                "summary/heldout_recall": m["heldout_recall"],
                "summary/seconds_to_target_f1": m["target_seconds"],
                "summary/target_status": "hit" if scalar(r["target_observed"]) else "miss",
                "summary/output_tokens_per_second_of_run": m["output_tps_with_cleanup"],
                "summary/output_tokens_per_second_of_budget": m["output_tps"],
                "summary/valid_programs_per_hour": m["valid_per_min_with_cleanup"] * 60,
                "summary/valid_candidates_per_minute_of_budget": m["valid_per_min"],
                "summary/model_weight_gib": m["weight_gib"],
                "summary/kv_cache_tokens": m["kv_tokens"],
                "summary/peak_gpu_memory_gib": m["peak_gpu_mib"] / 1024,
                "diagnostic/gpu_utilization_percent": m["gpu_mean_pct"],
                "diagnostic/request_prefill_seconds": m["prefill_s"],
                "diagnostic/request_decode_seconds": m["decode_s"],
                "diagnostic/stage_seconds/llm_generate": m["generation_worker_s"],
                "diagnostic/stage_seconds/candidate_evaluation": m["evaluation_worker_s"],
                "archive_import_complete": True,
            })
            f1points = curves[(c, s)]
            if not f1points:
                raise ValueError(f"Missing convergence for {c}/{s}")
            if abs(max(float(x["best_f1"]) for x in f1points) - m["search_f1"]) > 1e-6:
                raise ValueError(f"Curve and summary disagree for {c}/{s}")
            history = [{"elapsed_seconds": float(x["elapsed_s"]),
                        "progress/best_search_f1": float(x["best_f1"]),
                        "progress/target_search_f1": 0.50,
                        "progress/evaluated_candidates": int(x["evaluated_candidates"])}
                       for x in f1points]
            raw = ref if c.startswith("bf16") else quant
            prefix = "" if c.startswith("bf16") else "quantization/"
            path = prefix + suite + "/seed_" + str(s)
            history += telemetry(raw, path, float(m["wall_s_including_cleanup"]))
            history.sort(key=lambda x: x["elapsed_seconds"])
            payloads.append(dict(id=f"{suite}-seed{s}", name=f"{group}-seed{s}", group=group,
                                 kind="timed_run", config=config, summary=summary, history=history))
        for r in profiles:
            c = r["configuration"]
            if scalar(r["completed"]) is not True:
                raise ValueError("Incomplete diagnostic in accepted-profile table")
            suite, group, label = CONFIGS[c]
            m = numbers(r)
            summary = dict(m)
            summary.update({f"diagnostic/kernel_share/{k}": m[k] for k in PROFILE_FAMILIES if k in m})
            summary["diagnostic/gpu_busy_fraction"] = m["busy_fraction"]
            summary["diagnostic/kernel_window_seconds"] = m["window_s"]
            summary["archive_import_complete"] = True
            payloads.append(dict(id=f"{suite}-kernel-profile", name=f"{group}-kernel-profile",
                                 group=group, kind="kernel_profile", history=[],
                                 config={"configuration": c, "format": label, "run_type": "kernel_profile",
                                         "profile_kind": r["profile_kind"], "workers": m["workers"],
                                         "verified_full_decode": scalar(r["verified_full_decode"]),
                                         "import_source": "accepted kernel_profiles.csv"}, summary=summary))
        trials = collections.defaultdict(list)
        for r in sweeps:
            trials[r["configuration"]].append(r)
        if len(trials) != 3:
            raise ValueError("Unexpected sweep groups")
        for c, rs in sorted(trials.items()):
            history = []
            for r in sorted(rs, key=lambda x: int(x["size"])):
                point = numbers(r)
                point["sweep_workers"] = int(r["size"])
                point["stopped_early"] = r.get("stopped_early") or "no"
                if r.get("error"):
                    point["error"] = r["error"]
                history.append(point)
            payloads.append(dict(id=f"hpml-replay-{c}", name=c, group=c, kind="replay_sweep",
                                 config={"configuration": c, "run_type": "replay_sweep",
                                         "import_source": "archived sweep.csv"}, history=history,
                                 summary={"trial_count": len(rs), "archive_import_complete": True}))
        if len({x["id"] for x in payloads}) != 35:
            raise ValueError("Unexpected duplicate run IDs")
    return payloads


def display_plan(payloads):
    print("LOCAL archive validation passed")
    print(f"Planned records: {dict(collections.Counter(r['kind'] for r in payloads))}")
    for c, (_, group, label) in CONFIGS.items():
        rs = [r for r in payloads if r["kind"] == "timed_run" and r["group"] == group]
        print(f"  {label:<24} seeds {[r['config']['seed'] for r in rs]}  "
              f"F1={statistics.mean(r['summary']['search_f1'] for r in rs):.3f}  "
              f"tokens/s incl cleanup={statistics.mean(r['summary']['output_tps_with_cleanup'] for r in rs):.2f}")
    print("All 24 timed runs have an in-budget F1 curve and actual GPU/vLLM samples.")
    print("The existing baseline IDs will be reused, not duplicated.")
    print("No model training, inference, new GPU work or W&B updates were performed in dry-run mode.")


def get_existing(wandb):
    api = wandb.Api()
    runs = {run.id: run for run in api.runs(PROJECT_PATH)}
    if not BASE_IDS.issubset(runs):
        raise RuntimeError("The four known baseline IDs are not present. Refusing to upload to a possibly wrong account/project.")
    return runs


def upload(payloads):
    import wandb
    existing = get_existing(wandb)
    for p in payloads:
        old = existing.get(p["id"])
        if old is not None:
            if old.state != "finished" and p["id"] not in BASE_IDS:
                raise RuntimeError(f"Existing run {p['id']} is {old.state}; inspect it before continuing. No duplicate will be created.")
            print(f"UPDATE {p['id']} (keeps its existing history)", flush=True)
            old.config.update(p["config"])
            old.update()
            old.summary.update(p["summary"])
            continue
        settings = wandb.Settings(disable_git=True, save_code=False, disable_code=True,
                                  x_disable_meta=True, x_disable_stats=True, console="off")
        tags = ["imported-existing-measurements",
                "baseline" if p["group"] == "baseline" else "optimized", p["kind"]]
        print(f"UPLOAD {p['id']} ({len(p['history'])} history rows)", flush=True)
        run = wandb.init(entity=ENTITY, project=PROJECT, name=p["name"], id=p["id"],
                         group=p["group"], job_type=p["kind"], config=p["config"],
                         tags=tags, settings=settings, resume="never", mode="online")
        try:
            if p["kind"] == "timed_run":
                run.define_metric("elapsed_seconds")
                for prefix in ("progress", "gpu", "server"):
                    run.define_metric(prefix + "/*", step_metric="elapsed_seconds")
            elif p["kind"] == "replay_sweep":
                run.define_metric("sweep_workers")
                run.define_metric("*", step_metric="sweep_workers")
            for row in p["history"]:
                run.log(row)
            run.summary.update(p["summary"])
        except BaseException:
            run.finish(exit_code=1)
            raise
        else:
            run.finish()
    print("Upload loop finished. Run --verify next.")


def verify(payloads):
    import wandb
    existing = get_existing(wandb)
    missing = []
    mismatched = []
    for p in payloads:
        r = existing.get(p["id"])
        if r is None:
            missing.append(p["id"])
            continue
        if r.state != "finished":
            mismatched.append(f"{p['id']} state={r.state}")
        if not r.summary.get("archive_import_complete"):
            mismatched.append(f"{p['id']} missing import marker")
        if p["kind"] == "timed_run":
            for k in REQUIRED_METRICS:
                v = r.summary.get(k)
                if v is None or abs(float(v) - float(p["summary"][k])) > 1e-6:
                    mismatched.append(f"{p['id']} {k}")
    if missing or mismatched:
        print("MISSING:", missing, "\nMISMATCHED:", mismatched)
        raise RuntimeError("Some archived runs are incomplete or differ; inspect before submitting.")
    print("PASS: all 35 archived records verified (24 timed, 8 diagnostics, 3 sweep groups).")
    print(RUNS_URL)


def markdown_table(payloads):
    # Pure transcription / arithmetic of the archived per-seed measurements.
    lines = ["| Configuration | Seeds | Tokens/s (incl. cleanup) | Valid/min (incl. cleanup) | Search F1 | Held-out F1 |",
             "|---|---:|---:|---:|---:|---:|"]
    for _, group, label in CONFIGS.values():
        rows = [r["summary"] for r in payloads if r["kind"] == "timed_run" and r["group"] == group]
        vals = [statistics.mean(r[k] for r in rows) for k in
                ("output_tps_with_cleanup", "valid_per_min_with_cleanup", "search_f1", "heldout_f1")]
        lines.append(f"| {label} | {len(rows)} | {vals[0]:.2f} | {vals[1]:.2f} | {vals[2]:.3f} | {vals[3]:.3f} |")
    return "\n".join(lines)


def publish_report(payloads):
    """Update existing report, never create a new report if opening it fails."""
    import wandb_workspaces.reports.v2 as wb
    verify(payloads)
    report = wb.Report.from_url(OLD_REPORT)
    if report.entity != ENTITY or report.project != PROJECT:
        raise RuntimeError("Report owner/project does not match. No change made.")
    def grid(kind, panels):
        for i, panel in enumerate(panels):
            panel.layout = wb.Layout(x=(i % 2)*12, y=(i//2)*6, w=12, h=6)
        return wb.PanelGrid(runsets=[wb.Runset(name=kind, filters=f"Config('run_type') = '{kind}' and State = 'finished'")],
                            panels=panels)
    def bar(title, key):
        return wb.BarPlot(title=title, metrics=[key], orientation="v", aggregate=False, max_runs_to_show=24)
    def line(title, key):
        return wb.LinePlot(title=title, x="elapsed_seconds", y=[key], max_runs_to_show=24, smoothing_type="none")
    report.blocks = [
        wb.H2(text="Final measured results"),
        wb.P(text="24 timed searches (8 configurations, seeds 42–44), eight separate CUDA diagnostic profiles, and three replay sweeps. Each search has the same 900-second budget. The headline throughput and valid-candidate rate include shutdown cleanup, as in the final report. Alternative budget-only rates are separately logged."),
        wb.MarkdownBlock(text=markdown_table(payloads)),
        grid("timed_run", [bar("Output tokens/s — including cleanup", "output_tps_with_cleanup"),
                           bar("Valid candidates/min — including cleanup", "valid_per_min_with_cleanup"),
                           bar("Best search-set F1", "search_f1"), bar("Held-out F1", "heldout_f1"),
                           bar("Time to F1=0.50 (s)", "target_seconds"),
                           bar("Peak GPU memory (MiB)", "peak_gpu_mib"),
                           bar("Model allocation (GiB)", "weight_gib"),
                           bar("KV token capacity", "kv_tokens")]),
        wb.H2(text="Recorded search and serving curves"),
        wb.P(text="Search curves use the archived evaluated candidates; telemetry uses actual samples. New imports retain the first sample in each five-second bucket."),
        grid("timed_run", [line("Best search F1 over time", "progress/best_search_f1"),
                           line("GPU memory used (GiB)", "gpu/memory_used_gib"),
                           line("GPU utilization (%)", "gpu/utilization_percent"),
                           line("Serving generation tokens/s", "server/generation_tokens_per_second")]),
        wb.H2(text="Separate kernel diagnostics"),
        grid("kernel_profile", [bar("GPU busy fraction", "busy_fraction"),
                                bar("Profile window (s)", "window_s")]),
        wb.H2(text="Concurrency replay trials"),
        wb.P(text="Replay measures serving responses, not evolutionary search quality; the BF16 and quantized sweeps used different prompt pools."),
        grid("replay_sweep", [wb.LinePlot(title="Reply rate by worker count", x="sweep_workers", y=["requests_per_s"]),
                              wb.LinePlot(title="Output tokens/s by worker count", x="sweep_workers", y=["output_tokens_per_s"])]),
        wb.MarkdownBlock(text="[All individual experiment runs](" + RUNS_URL + ")"),
    ]
    report.save()
    print("Updated existing report:", report.url)
    print("Open it logged out and visually verify each section. If a panel is blank, the static measured table and runs are still available.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--upload", action="store_true")
    mode.add_argument("--verify", action="store_true")
    mode.add_argument("--report", action="store_true")
    a = p.parse_args()
    payloads = load_archive(a.archive)
    if a.dry_run:
        display_plan(payloads)
    elif a.upload:
        upload(payloads)
    elif a.verify:
        verify(payloads)
    else:
        publish_report(payloads)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"ERROR: {error}", file=sys.stderr)
        sys.exit(1)
