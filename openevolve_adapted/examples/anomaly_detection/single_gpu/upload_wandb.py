"""Upload a finished suite to Weights & Biases, one W&B run per seed.

Usage:
  python upload_wandb.py <suite_dir> --configuration baseline --dry-run     # show what would be sent
  python upload_wandb.py <suite_dir> --configuration baseline --offline     # write locally, send nothing
  python upload_wandb.py <suite_dir> --configuration baseline --project <p> [--entity <team>]

Everything is read from files the run already wrote, after the run has ended, so
uploading cannot affect a timed run. Seeds of one configuration share a W&B group.

Metric names are split by what they are for:
  summary/...     did the run get faster, and did quality hold (compare across configurations)
  diagnostic/...  where the time went inside this run (find the bottleneck)
  progress/, requests/, gpu/, server/, timeline/   series over elapsed seconds

Not sent: file paths, the launch command lines, host and user names, the git remote,
and the source code. The evolved detector is sent only with --include-best-program.
"""

import argparse
import csv
import hashlib
import json
import re
from pathlib import Path

from trace_summary import run_start_us, summarize, time_to_target

GRADING = "candidate_evaluation"
WALL_PARTS = ("llm_only", "evaluation_only", "overlap", "other")
# Series read from the sampled counters in loop_trace.json, averaged per second.
COUNTERS = {
    "GPU utilization %": "gpu/utilization_percent",
    "GPU memory-controller utilization %": "gpu/memory_controller_utilization_percent",
    "GPU memory used MiB": "gpu/memory_used_mib",
    "GPU power W": "gpu/power_watts",
    "vLLM requests_running": "server/requests_running",
    "vLLM requests_waiting": "server/requests_waiting",
    "vLLM kv_cache_usage": "server/kv_cache_usage",
    "vLLM generation tokens/s": "server/generation_tokens_per_second",
    "vLLM inter-token latency ms": "server/inter_token_latency_ms",
    "vLLM time to first token ms": "server/time_to_first_token_ms",
}


def _load(path):
    path = Path(path)
    return json.loads(path.read_text()) if path.exists() else None


def _flag(command, name, default=None):
    """Value following --name in a command line, True for a bare flag, else default."""
    if name not in command:
        return default
    index = command.index(name)
    following = command[index + 1] if index + 1 < len(command) else "--"
    return True if following.startswith("--") else following


def server_config(launch):
    """The serving settings that differ between configurations, without paths or host details."""
    command = (launch or {}).get("command") or []
    compilation = _flag(command, "--compilation-config")
    try:
        compilation = json.loads(compilation) if isinstance(compilation, str) else compilation
    except ValueError:
        pass
    return {
        "model": _flag(command, "--model"),
        "model_revision": _flag(command, "--revision"),
        "dtype": _flag(command, "--dtype"),
        "quantization": _flag(command, "--quantization"),
        "max_num_seqs": int(_flag(command, "--max-num-seqs", 0)) or None,
        "max_model_len": int(_flag(command, "--max-model-len", 0)) or None,
        "prefix_caching": "--enable-prefix-caching" in command,
        # vLLM V1 may override the launcher's requested value.
        "chunked_prefill": "--enable-chunked-prefill" in command,
        "eager_execution": "--enforce-eager" in command,
        "compilation_config": compilation,
        "speculative_config": _flag(command, "--speculative-config"),
        "kv_cache_dtype": _flag(command, "--kv-cache-dtype"),
        "attention_backend": ((launch or {}).get("environment") or {}).get("VLLM_ATTENTION_BACKEND"),
        "vllm": (launch or {}).get("vllm"),
        "gpu": ((launch or {}).get("gpu") or "").split(",")[0] or None,
    }


def _series(events, origin, end):
    """History on the run clock, with only completed requests and iterations."""
    rows = []

    def elapsed(ts):
        return (ts - origin) / 1e6

    # Sampled counters, averaged into one-second rows.
    buckets = {}
    for event in events:
        metric = COUNTERS.get(event.get("name")) if event.get("ph") == "C" else None
        if metric and event.get("args"):
            sample_time = elapsed(event["ts"])
            if 0 <= sample_time <= end:
                second = int(sample_time)
                buckets.setdefault(second, {}).setdefault(metric, []).append(next(iter(event["args"].values())))
    for second, metrics in buckets.items():
        row = {"elapsed_seconds": float(second)}
        row.update({metric: sum(values) / len(values) for metric, values in metrics.items()})
        if "gpu/memory_used_mib" in row:
            row["gpu/memory_used_gib"] = row["gpu/memory_used_mib"] / 1024
        rows.append(row)

    spans = sorted((e for e in events if e.get("ph") == "X"), key=lambda e: e["ts"] + e["dur"])
    counts = {"requests": 0, "completion_tokens": 0, "graded": 0, "valid": 0, "discarded": 0}
    for event in spans:
        args = event.get("args") or {}
        finished = elapsed(event["ts"] + event["dur"])
        if event["name"] == "iteration_result" and args.get("elapsed_seconds") is not None:
            finished = args["elapsed_seconds"]
        if not 0 <= finished <= end:
            continue
        if event["name"] == "llm_request":
            seconds, tokens = event["dur"] / 1e6, args.get("completion_tokens") or 0
            counts["requests"] += 1
            counts["completion_tokens"] += tokens
            rows.append({
                "elapsed_seconds": finished, "requests/seconds": seconds,
                "requests/prompt_tokens": args.get("prompt_tokens"), "requests/completion_tokens": tokens,
                "requests/output_tokens_per_second": tokens / seconds if seconds else None,
                "progress/llm_requests": counts["requests"],
                "progress/completion_tokens": counts["completion_tokens"],
            })
        elif event["name"] == GRADING:
            rows.append({"elapsed_seconds": finished, "requests/grading_seconds": event["dur"] / 1e6})
        elif event["name"] == "iteration_result":
            outcome = args.get("outcome")
            if outcome == "graded":
                counts["graded"] += 1
                counts["valid"] += bool(args.get("valid"))
            elif outcome == "discarded":
                counts["discarded"] += 1
            rows.append({
                "elapsed_seconds": finished,
                "progress/candidate_f1": args.get("score") if outcome == "graded" and args.get("valid") else None,
                "progress/programs_graded": counts["graded"], "progress/programs_valid": counts["valid"],
                "progress/replies_discarded": counts["discarded"],
            })
    return rows


def _curve(evolution, trace):
    curve = trace.get("best_f1_curve") or []
    path = evolution / "best_f1_curve.csv"
    if not curve and path.is_file():
        with path.open(newline="") as stream:
            curve = [{"elapsed_seconds": float(row["elapsed_seconds"]), "best_f1": float(row["best_f1"])}
                     for row in csv.DictReader(stream)]
    return sorted(curve, key=lambda point: point["elapsed_seconds"])


def _run_trace(evolution, saved, budget):
    """Recompute legacy summaries from the archived trace with today's measurement rules."""
    events = (_load(evolution / "loop_trace.json") or {}).get("traceEvents") or []
    spans = [event for event in events if event.get("ph") == "X"]
    origin = run_start_us(spans)
    if origin is None:
        return saved, events, None, None, None

    first_span = min(event["ts"] for event in spans)
    last_span = max(event["ts"] + event["dur"] for event in spans)
    end = min((last_span - origin) / 1e6, budget)
    hardware = saved.get("hardware_limit") or {}
    weights_gb = hardware.get("weights_gb")
    weights_gib = weights_gb * 1e9 / 2**30 if weights_gb else None
    trace = summarize(events, evolution / "traces", weights_gib,
                      hardware.get("assumed_memory_bandwidth_gb_per_s", 300.0), budget_seconds=budget)
    return trace, events, origin, end, (first_span - origin) / 1e6


def _history(events, origin, end, trace_offset, trace, curve, target_f1):
    history = _series(events, origin, end) if origin is not None else []
    best_key = "progress/best_search_f1"
    history.extend({"elapsed_seconds": point["elapsed_seconds"], best_key: point["best_f1"]}
                   for point in curve)
    if end is not None and curve and curve[-1]["elapsed_seconds"] < end:
        history.append({"elapsed_seconds": end, best_key: curve[-1]["best_f1"]})
    if end is not None and target_f1 is not None:
        history.extend({"elapsed_seconds": seconds, "progress/target_search_f1": target_f1}
                       for seconds in (0.0, end))

    if trace_offset is not None:
        for row in trace.get("timeline") or []:
            seconds = trace_offset + row["through_second"]
            history.append({
                "elapsed_seconds": min(end, seconds),
                "timeline/output_tokens_per_second": row.get("output_tokens_per_second_while_generating"),
                "timeline/requests_finished": row.get("requests_finished"),
                "timeline/gpu_utilization_percent": row.get("mean_gpu_utilization_percent"),
                "timeline/time_to_first_token_seconds": row.get("mean_time_to_first_token_seconds"),
                "timeline/inter_token_latency_seconds": row.get("mean_inter_token_latency_seconds"),
            })
    return [{key: value for key, value in row.items() if value is not None}
            for row in sorted(history, key=lambda row: row["elapsed_seconds"])]


def build_run(seed_dir, configuration, suite_name, target_f1=None, server_startup=None):
    """Everything one seed contributes: name, config, summary numbers and series."""
    seed_dir = Path(seed_dir)
    evolution = seed_dir / "evolution"
    summary_file = _load(seed_dir / "summary.json") or {}
    meta = _load(evolution / "run_metadata.json") or summary_file.get("run") or {}
    saved_trace = _load(evolution / "trace_summary.json") or summary_file.get("trace_summary") or {}
    best = (summary_file.get("best") or _load(evolution / "best/best_program_info.json") or {}).get("metrics") or {}
    seed, budget = meta.get("seed"), meta.get("budget_seconds")
    if seed != int(seed_dir.name.removeprefix("seed_")) or not budget:
        raise ValueError(f"{seed_dir.name} needs matching seed and budget metadata")
    if meta.get("exit_code", 0) not in (0, 124):
        raise ValueError(f"{seed_dir.name} did not finish successfully")

    trace, events, origin, end, trace_offset = _run_trace(evolution, saved_trace, budget)
    curve = _curve(evolution, trace)
    curve = [point for point in curve if 0 <= point["elapsed_seconds"] <= (budget if end is None else end)]
    commit = seed_dir / "git_commit.txt"
    host = _load(seed_dir / "host.json") or {}

    config = {
        "configuration": configuration, "suite": suite_name, "seed": seed,
        "run_type": "timed_run",
        "budget_seconds": budget, "target_search_f1": target_f1,
        "loop_workers": meta.get("workers"), "max_tokens": meta.get("max_tokens"),
        "warmup_outside_budget": meta.get("warmup_outside_budget"),
        "git_commit": commit.read_text().strip() if commit.exists() else None,
        "data_sha256": meta.get("data_sha256"),
        "software": _load(seed_dir / "software_versions.json"),
        "host": {key: host[key] for key in ("cpu_count", "mem_total") if key in host},
        "server": server_config(_load(seed_dir / "server_launch.json")),
        "summary_stops_at_deadline": origin is not None or "window" in trace,
    }

    stages = trace.get("stages") or {}
    latency = trace.get("serving_latency") or {}
    mean = lambda name: (latency.get(name) or {}).get("mean_seconds")
    llm, programs, gpu = trace.get("llm") or {}, trace.get("programs") or {}, trace.get("gpu") or {}
    limit = trace.get("hardware_limit") or {}
    to_target = time_to_target(curve, target_f1) if target_f1 is not None else None
    saved_f1 = best.get("combined_score")
    best_f1 = max((point["best_f1"] for point in curve), default=None)
    if best_f1 is None and not trace.get("best_f1_curve"):
        best_f1 = trace.get("final_best_f1")
        if best_f1 is None:
            best_f1 = saved_f1
    target_status = "unknown"
    if to_target is not None:
        target_status = "reached"
    elif best_f1 is not None and target_f1 is not None and best_f1 < target_f1:
        target_status = "not_reached"
    peak = gpu.get("peak_memory_used_mib")

    program = evolution / "best/best_program.py"
    heldout_record = _load(seed_dir / "heldout.json") or summary_file.get("heldout") or {}
    program_hash = heldout_record.get("program_sha256")
    if program_hash and program.is_file() and hashlib.sha256(program.read_bytes()).hexdigest() != program_hash:
        heldout_record = {}
    # A legacy winner saved after the deadline can differ from the timed winner.
    if saved_f1 is not None and best_f1 != saved_f1:
        best, heldout_record = {}, {}
    heldout = heldout_record.get("pooled") or {}
    summary = {
        # Did it get faster, and did quality hold.
        "summary/best_search_f1": best_f1,
        "summary/precision": best.get("precision"), "summary/recall": best.get("recall"),
        "summary/heldout_f1": heldout.get("f1"), "summary/heldout_precision": heldout.get("precision"),
        "summary/heldout_recall": heldout.get("recall"),
        "summary/heldout_evaluated": heldout.get("f1") is not None,
        "summary/target_status": target_status,
        "summary/reached_target": target_status == "reached" if target_status != "unknown" else None,
        "summary/seconds_to_target_f1": to_target,
        "summary/search_budget_seconds": budget,
        "summary/traced_wall_seconds": trace.get("traced_wall_seconds"),
        "summary/output_tokens_per_second": llm.get("output_tokens_per_second_while_generating"),
        "summary/output_tokens_per_second_of_run": llm.get("output_tokens_per_second_of_wall"),
        "summary/time_to_first_token_seconds": mean("time_to_first_token"),
        "summary/inter_token_latency_seconds": mean("inter_token_latency"),
        "summary/request_seconds": mean("end_to_end_latency"),
        "summary/llm_requests": programs.get("llm_requests"),
        "summary/programs_graded": programs.get("graded"),
        "summary/programs_valid": programs.get("valid"),
        "summary/programs_distinct_valid": programs.get("distinct_valid_programs"),
        "summary/valid_programs_per_hour": programs.get("valid_programs_per_hour"),
        "summary/peak_gpu_memory_gib": peak / 1024 if peak is not None else None,
        "summary/server_startup_seconds": (server_startup or {}).get("startup_seconds"),
        # Where the time went.
        "diagnostic/request_queue_seconds": mean("queue_time"),
        "diagnostic/request_prefill_seconds": mean("prefill_time"),
        "diagnostic/request_decode_seconds": mean("decode_time"),
        "diagnostic/decode_tokens_per_second": limit.get("decode_tokens_per_s"),
        "diagnostic/tokens_per_decode_step": limit.get("tokens_per_decode_step"),
        "diagnostic/weight_gb_read_per_second": limit.get("weight_bytes_moved_gb_per_s"),
        "diagnostic/fraction_of_memory_bandwidth": limit.get("fraction_of_memory_bandwidth"),
        "diagnostic/gpu_utilization_percent": gpu.get("mean_utilization_percent"),
        "diagnostic/gpu_utilization_during_requests_percent": gpu.get("mean_utilization_during_llm_requests"),
        "diagnostic/gpu_utilization_outside_requests_percent": gpu.get("mean_utilization_outside_llm_requests"),
        "diagnostic/replies_discarded": programs.get("replies_discarded"),
        "diagnostic/programs_failed_to_run": programs.get("failed_to_run"),
        "diagnostic/replies_truncated_at_max_tokens": llm.get("truncated_at_max_tokens"),
        "diagnostic/prompt_tokens": llm.get("prompt_tokens"),
        "diagnostic/completion_tokens": llm.get("completion_tokens"),
    }
    wall = trace.get("traced_wall_seconds")
    breakdown = trace.get("wall_breakdown_seconds") or {}
    if wall and all(part in breakdown for part in WALL_PARTS):
        for part in WALL_PARTS:
            summary[f"diagnostic/wall_share/{part}"] = breakdown[part] / wall
        summary["diagnostic/share_of_run_generating"] = (breakdown["llm_only"] + breakdown["overlap"]) / wall
        summary["diagnostic/share_of_run_grading"] = (breakdown["evaluation_only"] + breakdown["overlap"]) / wall
        summary["diagnostic/share_of_run_other"] = breakdown["other"] / wall
    # Per-stage totals as plain numbers; a W&B table would record a local file path.
    for name, row in stages.items():
        summary[f"diagnostic/stage_seconds/{name}"] = row.get("total_seconds")
        summary[f"diagnostic/stage_share_of_run/{name}"] = row.get("share_of_wall")
        summary[f"diagnostic/stage_median_seconds/{name}"] = row.get("median_seconds")
    summary = {key: value for key, value in summary.items() if value is not None}

    history = _history(events, origin, end, trace_offset, trace, curve, target_f1)

    return {
        "name": f"{configuration}-seed{seed}", "id": re.sub(r"[^A-Za-z0-9_-]", "-", f"{suite_name}-seed{seed}"),
        "group": configuration, "job_type": "timed_run", "config": config, "summary": summary, "history": history,
        "best_program": program if saved_f1 is not None and best_f1 == saved_f1 else None,
    }


def build_kernel_profile(suite_dir, configuration, suite_name):
    """The separate, untimed kernel-profile run, if the suite has one."""
    kernel = _load(Path(suite_dir) / "diagnostic_profile/kernel_summary.json")
    if not kernel:
        return None
    families = kernel.get("kernel_time_share_by_family") or {}
    summary = {
        "diagnostic/kernel_window_seconds": kernel.get("window_seconds"),
        "diagnostic/gpu_busy_fraction": kernel.get("gpu_busy_fraction"),
        "diagnostic/gpu_idle_between_kernels_fraction": kernel.get("gpu_idle_between_kernels_fraction"),
        "diagnostic/kernel_launches_per_second": kernel.get("kernel_launches_per_second"),
    }
    summary.update({f"diagnostic/kernel_share/{name}": value for name, value in families.items()})
    return {
        "name": f"{configuration}-kernel-profile", "group": configuration, "job_type": "kernel_profile",
        "id": re.sub(r"[^A-Za-z0-9_-]", "-", f"{suite_name}-kernel-profile"),
        "config": {"configuration": configuration, "suite": suite_name, "run_type": "kernel_profile",
                   "note": "Profiler on; one request, not timed. Do not compare its speed with timed runs.",
                   "top_kernels": [{"kernel": k.get("name"), "share_of_kernel_time": k.get("share")}
                                   for k in kernel.get("top_kernels") or []]},
        "summary": {key: value for key, value in summary.items() if value is not None}, "history": [],
        "best_program": None,
    }


def build_suite(suite_dir, configuration):
    suite_dir = Path(suite_dir)
    status = suite_dir / "status.txt"
    if status.is_file() and status.read_text().strip() != "complete":
        raise ValueError("The suite has not finished successfully")
    cross = _load(suite_dir / "baseline_summary.json") or {}
    runs = [build_run(seed_dir, configuration, suite_dir.name, cross.get("target_search_f1"), cross.get("server_startup"))
            for seed_dir in sorted(suite_dir.glob("seed_*"))
            if seed_dir.is_dir() and re.fullmatch(r"seed_\d+", seed_dir.name)]
    if not runs:
        raise ValueError("No seed_* runs found in the suite")
    profile = build_kernel_profile(suite_dir, configuration, suite_dir.name)
    return runs + ([profile] if profile else [])


def upload(payload, project, entity=None, offline=False, directory=None, include_best_program=False):
    import wandb

    # Post-hoc upload: W&B must not record this machine, this script or the repository.
    settings = wandb.Settings(
        disable_git=True, save_code=False, disable_code=True, disable_job_creation=True,
        x_disable_meta=True, x_disable_stats=True, x_disable_machine_info=True, x_save_requirements=False,
        console="off", host="single-gpu-vm", username="uploader",
        program="upload_wandb.py", program_relpath="upload_wandb.py",
    )
    if directory:
        Path(directory).mkdir(parents=True, exist_ok=True)
    with wandb.init(
        project=project, entity=entity, id=payload["id"], name=payload["name"], group=payload["group"],
        job_type=payload["job_type"], config=payload["config"], mode="offline" if offline else "online",
        resume=None if offline else "never",
        dir=str(directory) if directory else None, settings=settings,
    ) as run:
        run.define_metric("elapsed_seconds")
        for prefix in ("progress", "requests", "gpu", "server", "timeline"):
            run.define_metric(f"{prefix}/*", step_metric="elapsed_seconds")
        for row in payload["history"]:
            run.log(row)
        run.summary.update(payload["summary"])
        program = payload.get("best_program")
        if include_best_program and program and program.is_file():
            artifact = wandb.Artifact(f"best-program-{payload['id']}", type="detector")
            artifact.add_file(str(program), name="best_program.py")
            run.log_artifact(artifact)


def describe(payload):
    """Plain-text account of one run's upload, for --dry-run."""
    keys = sorted({key for row in payload["history"] for key in row if key != "elapsed_seconds"})
    lines = [f"{payload['name']}  (group {payload['group']}, {payload['job_type']}, id {payload['id']})",
             "  config: " + json.dumps(payload["config"], sort_keys=True),
             f"  summary values: {len(payload['summary'])}"]
    lines += [f"    {key} = {value}" for key, value in sorted(payload["summary"].items())]
    lines.append(f"  series: {len(payload['history'])} rows over {len(keys)} metrics")
    lines += [f"    {key}: {sum(key in row for row in payload['history'])} points" for key in keys]
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("suite", type=Path)
    parser.add_argument("--configuration", required=True, help="Label shared by the seeds, e.g. baseline, batching")
    parser.add_argument("--project", default="thetaevolve-single-gpu")
    parser.add_argument("--entity", help="W&B user or team that owns the project")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--offline", action="store_true", help="Write the W&B files locally; send with `wandb sync`")
    mode.add_argument("--dry-run", action="store_true", help="Print what would be sent; W&B is not imported")
    parser.add_argument("--dir", type=Path, help="Where W&B keeps its local files (default: <suite>/..)")
    parser.add_argument("--run-id", action="append", help="Upload only this ID from --dry-run; repeat for multiple IDs")
    parser.add_argument("--include-best-program", action="store_true", help="Also upload each seed's best detector")
    args = parser.parse_args(argv)
    try:
        payloads = build_suite(args.suite, args.configuration)
        if args.run_id:
            missing = set(args.run_id) - {payload["id"] for payload in payloads}
            if missing:
                raise ValueError(f"Unknown run IDs: {', '.join(sorted(missing))}")
            payloads = [payload for payload in payloads if payload["id"] in args.run_id]
    except ValueError as error:
        parser.exit(2, f"upload_wandb.py: {error}\n")
    if args.dry_run:
        print("\n\n".join(describe(payload) for payload in payloads))
        return 0
    for payload in payloads:
        upload(payload, args.project, args.entity, args.offline, args.dir or args.suite.resolve().parent,
               args.include_best_program)
        print(f"{'Wrote' if args.offline else 'Uploaded'} {payload['name']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
