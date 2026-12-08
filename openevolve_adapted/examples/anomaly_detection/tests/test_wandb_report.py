import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "single_gpu"))
from wandb_report import HEADLINE_METRICS, main


@unittest.skipUnless(importlib.util.find_spec("wandb_workspaces"), "optional W&B Reports SDK")
class WandbReportTest(unittest.TestCase):
    def test_offline_report_serializes_all_panels_without_an_api_client(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "report.json"
            with patch("wandb_workspaces.reports.v2.interface._get_api",
                       side_effect=AssertionError("Offline report requested W&B API access")):
                self.assertEqual(main(["--entity", "group-40", "--spec", str(path)]), 0)
            report = json.loads(path.read_text())
        self.assertEqual(report["project"]["entityName"], "group-40")
        grids = [block["metadata"] for block in report["spec"]["blocks"] if block["type"] == "panel-grid"]
        panels = [grid["panelBankSectionConfig"]["panels"] for grid in grids]
        self.assertEqual([len(group) for group in panels], [5, 2, 4, 1, 2])
        for idx, grid in enumerate(grids):
            runset, = grid["runSets"]
            run_type = "kernel_profile" if idx == 3 else "timed_run"
            self.assertIn(run_type, json.dumps(runset["filters"]))
            self.assertIn("finished", json.dumps(runset["filters"]))
        self.assertIn(HEADLINE_METRICS[2], json.dumps(panels[0][2]))
        self.assertIn("config:seed.value", json.dumps(panels[0][2]))
        self.assertIn("elapsed_seconds", json.dumps(panels[1][0]))
        self.assertIn("diagnostic/wall_share/overlap", json.dumps(panels[2][0]))


if __name__ == "__main__":
    unittest.main()
