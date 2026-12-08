import os
import shlex
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import yaml

SUITE = Path(__file__).resolve().parents[1] / "single_gpu/run_baseline_suite.sh"


class BatchingPlanTest(unittest.TestCase):
    def print_plan(self, concurrency):
        env = dict(os.environ, HPML_BUDGET="900", HPML_SEEDS="42 43 44", HPML_TARGET_F1="",
                   HPML_CONCURRENCY=concurrency,
                   PATH=str(Path(sys.executable).parent) + os.pathsep + os.environ.get("PATH", ""))
        with tempfile.TemporaryDirectory() as directory:
            return subprocess.run(["bash", str(SUITE), "--print-plan"], cwd=directory, env=env,
                                  capture_output=True, text=True, timeout=15)

    def test_server_and_client_change_concurrency_together(self):
        baseline = self.print_plan("")
        batched = self.print_plan("4")
        self.assertEqual(baseline.returncode, 0, baseline.stderr)
        self.assertEqual(batched.returncode, 0, batched.stderr)
        protocol, server, client, config = batched.stdout.split("\n", 3)
        base_protocol, base_server, _, base_config = baseline.stdout.split("\n", 3)
        self.assertEqual(protocol, base_protocol)
        self.assertIn("Run seeds 42 43 44 for 900 seconds each. Report time to F1 0.50.", protocol)
        self.assertIn("--target-score 1.0", client)
        server_args, baseline_args = shlex.split(server), shlex.split(base_server)
        index = server_args.index("--max-num-seqs") + 1
        self.assertEqual(baseline_args[index], "1")
        self.assertEqual(server_args[index], "4")
        self.assertEqual(server_args[:index] + server_args[index + 1:],
                         baseline_args[:index] + baseline_args[index + 1:])
        batched_config, baseline_config = yaml.safe_load(config), yaml.safe_load(base_config)
        self.assertEqual(batched_config["evaluator"]["parallel_evaluations"], 4)
        self.assertEqual(baseline_config["evaluator"]["parallel_evaluations"], 1)
        batched_config["evaluator"]["parallel_evaluations"] = 1
        self.assertEqual(batched_config, baseline_config)

    def test_rejects_invalid_concurrency_without_starting_server(self):
        result = self.print_plan("0")
        self.assertEqual(result.returncode, 2)
        self.assertIn("HPML_CONCURRENCY must be a positive integer", result.stderr)
        self.assertEqual(result.stdout, "")


if __name__ == "__main__":
    unittest.main()
