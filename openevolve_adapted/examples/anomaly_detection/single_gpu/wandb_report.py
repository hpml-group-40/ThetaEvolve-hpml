"""Build the Group 40 dashboard as a W&B Report from uploaded benchmark runs."""

import argparse
from pathlib import Path

from upload_wandb import WALL_PARTS

HEADLINE_METRICS = (
    "summary/output_tokens_per_second_of_run",
    "summary/valid_programs_per_hour",
    "summary/seconds_to_target_f1",
    "summary/best_search_f1",
    "summary/heldout_f1",
)
KERNEL_FAMILIES = (
    "matrix_times_vector_gemv", "matrix_times_matrix_gemm", "attention",
    "activation_and_norm", "memory_copy", "other",
)


def build_report(entity, project):
    import wandb_workspaces.reports.v2 as wb

    def bars(title, *metrics):
        return wb.BarPlot(title=title, metrics=[wb.SummaryMetric(key) for key in metrics],
                          orientation="v", aggregate=False, max_runs_to_show=24)

    def series(title, unit, *metrics):
        return wb.LinePlot(title=title, x="elapsed_seconds", y=list(metrics),
                           title_x="Elapsed seconds", title_y=unit, smoothing_type="none",
                           max_runs_to_show=24)

    def grid(run_type, *rows):
        # W&B lays panels out on a 24-column grid.
        panels = []
        for y, row in enumerate(rows):
            width = 24 // len(row)
            for x, panel in enumerate(row):
                panel.layout = wb.Layout(x=x * width, y=y * 6, w=width, h=6)
                panels.append(panel)
        columns = ["config:seed.value", "config:target_search_f1.value", "config:budget_seconds.value",
                   "config:loop_workers.value", "summary:summary/target_status",
                   *[f"summary:{key}" for key in HEADLINE_METRICS]]
        # A run set without its own project inherits the report's project.
        runset = wb.Runset(
            name="Timed seeds" if run_type == "timed_run" else "Kernel diagnostics",
            filters=f"Config('run_type') = '{run_type}' and State = 'finished'",
        )
        if run_type == "timed_run":
            runset.visible_columns = columns
            runset.column_order = columns
        return wb.PanelGrid(runsets=[runset], panels=panels)

    return wb.Report(
        entity=entity, project=project, title="ThetaEvolve HPML Group 40",
        description="Single-GPU anomaly detector search with a fixed time budget and held-out F1.",
        width="fluid",
        blocks=[
            wb.H2(text="Results"),
            wb.P(text="Each run is one seed. Missing dots are target misses or unknown crossing times. "
                      "The run table shows which. Held-out F1 appears when the winner has been scored."),
            grid("timed_run",
                 (bars("Output tokens per second of loop wall time", HEADLINE_METRICS[0]),
                  bars("Valid candidates per hour", HEADLINE_METRICS[1]),
                  wb.ScatterPlot(title="Time to target search F1 (s)", x=wb.Config("seed"),
                                 y=wb.SummaryMetric(HEADLINE_METRICS[2]))),
                 (bars("Search and held-out F1", *HEADLINE_METRICS[3:]), wb.RunComparer())),
            wb.H2(text="Search progress"),
            grid("timed_run",
                 (series("Best search F1 and target", "F1",
                         "progress/best_search_f1", "progress/target_search_f1"),
                  series("Cumulative valid candidates", "Candidates", "progress/programs_valid"))),
            wb.H2(text="Bottleneck"),
            wb.P(text="Wall shares count concurrent work once. Server phase means use seconds per request. "
                      "The kernel profile is a separate diagnostic run."),
            grid("timed_run",
                 (bars("Loop wall time by stage (fraction)", *(f"diagnostic/wall_share/{p}" for p in WALL_PARTS)),
                  bars("Queue, prefill and decode latency (s/request)", "diagnostic/request_queue_seconds",
                       "diagnostic/request_prefill_seconds", "diagnostic/request_decode_seconds")),
                 (bars("Estimated tokens per decode step", "diagnostic/tokens_per_decode_step"),
                  bars("Estimated fraction of memory bandwidth", "diagnostic/fraction_of_memory_bandwidth"))),
            grid("kernel_profile",
                 (bars("GPU kernel time by family (fraction)",
                       *(f"diagnostic/kernel_share/{family}" for family in KERNEL_FAMILIES)),)),
            wb.H2(text="Serving detail"),
            grid("timed_run",
                 (series("Time to first token and inter-token latency", "Milliseconds",
                         "server/time_to_first_token_ms", "server/inter_token_latency_ms"),
                  series("GPU memory and power", "GiB or watts",
                         "gpu/memory_used_gib", "gpu/power_watts"))),
        ],
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--entity", required=True, help="W&B user or team that owns the project")
    parser.add_argument("--project", default="thetaevolve-single-gpu")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--spec", type=Path, help="Write the report layout locally for review")
    mode.add_argument("--publish", action="store_true", help="Create the live report in the specified project")
    args = parser.parse_args(argv)

    try:
        report = build_report(args.entity, args.project)
    except ModuleNotFoundError as error:
        if error.name != "wandb_workspaces":
            raise
        parser.error("Install wandb-workspaces==0.4.14 to build the report")
    if args.spec:
        args.spec.write_text(report._to_model().model_dump_json(by_alias=True, exclude_none=True, indent=2) + "\n")
        print(f"Wrote report layout to {args.spec}")
    else:
        report.save()
        print(report.url)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
