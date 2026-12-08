import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "single_gpu"))
from upload_wandb import build_suite, describe, server_config


def span(name, start, seconds, **fields):
    return {"name": name, "ph": "X", "ts": start * 1e6, "dur": seconds * 1e6, "args": fields}


def make_suite(directory, trace=None, events=None, score=0.6, heldout=None):
    suite = Path(directory) / "suite_x"
    seed = suite / "seed_7"
    evolution = seed / "evolution"
    evolution.mkdir(parents=True)
    (suite / "baseline_summary.json").write_text(json.dumps(
        {"target_search_f1": 0.5, "server_startup": {"startup_seconds": 20.0}}))
    (seed / "summary.json").write_text(json.dumps({
        "run": {"seed": 7, "budget_seconds": 10, "workers": 2, "command": ["/home/someone/python"]},
        "best": {"metrics": {"combined_score": score, "precision": 0.7, "recall": 0.5}},
        "trace_summary": trace,
    }))
    (seed / "server_launch.json").write_text(json.dumps(
        {"command": ["/home/someone/python", "--max-num-seqs", "2"]}))
    (seed / "host.json").write_text(json.dumps({"cpu_count": 8, "hostname": "private-vm"}))
    if events is not None:
        (evolution / "loop_trace.json").write_text(json.dumps({"traceEvents": events}))
    if heldout is not None:
        (seed / "heldout.json").write_text(json.dumps(heldout))
    return suite


class UploadWandbTest(unittest.TestCase):
    def test_server_config_keeps_settings_and_drops_paths(self):
        config = server_config({
            "command": ["/home/someone/venv/bin/python", "-m", "vllm", "--model", "org/model", "--max-num-seqs", "8",
                        "--dtype", "bfloat16", "--enable-prefix-caching", "--no-enable-chunked-prefill",
                        "--compilation-config", '{"level": 3}'],
            "environment": {"VLLM_ATTENTION_BACKEND": "FLASH_ATTN"}, "gpu": "NVIDIA L4, 23034 MiB, 580",
        })
        self.assertEqual((config["model"], config["max_num_seqs"], config["dtype"]), ("org/model", 8, "bfloat16"))
        self.assertTrue(config["prefix_caching"])
        self.assertFalse(config["chunked_prefill"])
        self.assertFalse(config["eager_execution"])
        self.assertEqual(config["compilation_config"], {"level": 3})
        self.assertEqual(config["gpu"], "NVIDIA L4")
        self.assertNotIn("/home/", json.dumps(config))

    def test_suite_becomes_one_run_per_seed_ending_at_the_budget(self):
        with tempfile.TemporaryDirectory() as directory:
            # The old summary and the late result include cleanup and would make the run look faster.
            trace = {
                "best_f1_curve": [{"elapsed_seconds": 11.0, "best_f1": 0.95}],
                "llm": {"output_tokens_per_second_of_wall": 30.0},
            }
            events = [
                span("initial_evaluation", 100, 1),
                span("iteration_result", 101, 0, iteration=0, outcome="initial", best_score=0.1, elapsed_seconds=1.0),
                span("llm_generate", 101, 4),
                span("llm_request", 101, 4, completion_tokens=40, prompt_tokens=100),
                span("llm_generate", 102, 4),
                span("llm_request", 102, 4, completion_tokens=60, prompt_tokens=100),
                span("candidate_evaluation", 104, 2),
                span("iteration_result", 106, 0, iteration=1, outcome="graded", best_score=0.6, score=0.6, valid=True,
                     elapsed_seconds=6.0),
                span("llm_generate", 108, 4),
                span("llm_request", 108, 4, completion_tokens=40),  # finishes after the 10 s budget
                span("candidate_evaluation", 109, 2),
                span("iteration_result", 111, 0, iteration=2, outcome="graded", best_score=0.95, score=0.95,
                     valid=True, elapsed_seconds=11.0),
                {"name": "GPU utilization %", "ph": "C", "ts": 99.8e6, "args": {"util": 10.0}},  # before start
                {"name": "GPU utilization %", "ph": "C", "ts": 102.2e6, "args": {"util": 90.0}},
                {"name": "GPU utilization %", "ph": "C", "ts": 102.7e6, "args": {"util": 100.0}},
                {"name": "GPU utilization %", "ph": "C", "ts": 111.0e6, "args": {"util": 50.0}},  # after the budget
            ]
            runs = build_suite(make_suite(directory, trace, events, score=0.95), "baseline")
        self.assertEqual(len(runs), 1)
        run = runs[0]
        self.assertEqual((run["name"], run["group"], run["id"]), ("baseline-seed7", "baseline", "suite_x-seed7"))
        self.assertEqual(run["summary"]["summary/seconds_to_target_f1"], 6.0)
        self.assertEqual(run["summary"]["summary/best_search_f1"], 0.6)
        self.assertEqual(run["summary"]["summary/output_tokens_per_second_of_run"], 10.0)
        self.assertEqual(run["summary"]["diagnostic/wall_share/llm_only"], 0.4)
        self.assertEqual(run["summary"]["diagnostic/wall_share/evaluation_only"], 0.1)
        self.assertEqual(run["summary"]["diagnostic/wall_share/overlap"], 0.3)
        self.assertEqual(run["summary"]["diagnostic/wall_share/other"], 0.2)
        self.assertEqual(run["summary"]["diagnostic/stage_seconds/llm_generate"], 10.0)
        self.assertNotIn("summary/precision", run["summary"])
        self.assertIsNone(run["best_program"])
        history = run["history"]
        self.assertEqual(history, sorted(history, key=lambda row: row["elapsed_seconds"]))
        self.assertEqual(max(row["elapsed_seconds"] for row in history), 10.0)
        self.assertEqual(sum("requests/seconds" in row for row in history), 2)
        self.assertEqual([row["gpu/utilization_percent"] for row in history if "gpu/utilization_percent" in row], [95.0])
        self.assertEqual([row["progress/best_search_f1"] for row in history
                          if row["elapsed_seconds"] == 10.0 and "progress/best_search_f1" in row], [0.6])
        self.assertEqual([row["elapsed_seconds"] for row in history if "timeline/requests_finished" in row], [10.0])
        self.assertNotIn("/home/", json.dumps(run["config"]) + json.dumps(run["summary"]) + describe(run))
        self.assertNotIn("private-vm", describe(run))

    def test_early_finish_and_target_miss(self):
        events = [span("initial_evaluation", 100, 1),
                  span("iteration_result", 101, 0, outcome="initial", best_score=0.2, elapsed_seconds=1.0),
                  span("llm_request", 101, 3, completion_tokens=42),
                  span("iteration_result", 105, 0, outcome="graded", best_score=0.4, elapsed_seconds=5.0,
                       score=0.4, valid=True)]
        with tempfile.TemporaryDirectory() as directory:
            run, = build_suite(make_suite(directory, events=events, score=0.4), "batching")
        self.assertEqual(run["summary"]["summary/target_status"], "not_reached")
        self.assertFalse(run["summary"]["summary/reached_target"])
        self.assertNotIn("summary/seconds_to_target_f1", run["summary"])
        self.assertFalse(run["summary"]["summary/heldout_evaluated"])
        self.assertEqual(max(row["elapsed_seconds"] for row in run["history"]), 5.0)

    def test_summary_without_timed_curve_keeps_unknown_time_and_real_heldout_zero(self):
        program_text = "# best program\n"
        heldout = {"pooled": {"f1": 0.0}, "program_sha256": hashlib.sha256(program_text.encode()).hexdigest()}
        with tempfile.TemporaryDirectory() as directory:
            suite = make_suite(directory, heldout=heldout)
            winner = suite / "seed_7/evolution/best/best_program.py"
            winner.parent.mkdir()
            winner.write_text(program_text)
            run, = build_suite(suite, "baseline")
            self.assertEqual(run["summary"]["summary/target_status"], "unknown")
            self.assertNotIn("summary/reached_target", run["summary"])
            self.assertTrue(run["summary"]["summary/heldout_evaluated"])
            self.assertEqual(run["summary"]["summary/heldout_f1"], 0.0)
            winner.write_text("# a different program\n")
            changed, = build_suite(suite, "baseline")
            self.assertFalse(changed["summary"]["summary/heldout_evaluated"])
            self.assertNotIn("summary/heldout_f1", changed["summary"])

    def test_running_suite_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            suite = make_suite(directory)
            (suite / "status.txt").write_text("running\n")
            with self.assertRaisesRegex(ValueError, "has not finished"):
                build_suite(suite, "baseline")


if __name__ == "__main__":
    unittest.main()
