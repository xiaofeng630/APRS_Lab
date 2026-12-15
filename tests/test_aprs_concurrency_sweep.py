"""CPU-only metric accounting for the sequential concurrency benchmark."""

import csv
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from tools.aprs_concurrency_sweep import metric, percentile, publish, summarize


class SweepTests(unittest.TestCase):
    def test_prometheus_prefix_and_percentile(self):
        self.assertEqual(
            metric('# help\nvllm:x{a="b"} 2\nvllm:x{a="c"} 3\nvllm:xx 99', "vllm:x"), 5
        )
        self.assertEqual(percentile([1, 2, 3, 4], 0.5), 2.5)
        self.assertAlmostEqual(percentile([1, 2, 3, 4], 0.95), 3.85)
        self.assertIsNone(percentile([], 0.95))

    def test_failed_attempt_work_is_counted_without_double_counting_committed_copy(
        self,
    ):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            good = root / "exp008/test-000000"
            bad = root / "exp008/test-000001/attempt-000001"
            good.mkdir(parents=True)
            bad.mkdir(parents=True)
            (root / "manifest.json").write_text(json.dumps({"concurrency": 4}))
            (root / "summary.json").write_text(
                json.dumps(
                    {
                        "complete": False,
                        "failed_tasks": {
                            "test-000001": {
                                "trajectory_url": "exp008/test-000001/attempt-000001/trajectory.json"
                            }
                        },
                    }
                )
            )
            step = {
                "inference_seconds": 2.0,
                "usage": {"completion_tokens": 10, "prompt_tokens": 100},
            }
            (good / "trajectory.json").write_text(
                json.dumps(
                    {
                        "task_id": "test-000000",
                        "steps": [step],
                        "metrics": {"success": True},
                    }
                )
            )
            (bad / "trajectory.json").write_text(
                json.dumps(
                    {
                        "task_id": "test-000001",
                        "steps": [step],
                        "metrics": {"success": False},
                    }
                )
            )
            telemetry = root / "gpu.csv"
            with telemetry.open("w", newline="") as stream:
                writer = csv.DictWriter(
                    stream,
                    fieldnames=[
                        "gpu_util_percent",
                        "gpu_memory_used_mib",
                        "cpu_percent",
                        "server_running",
                        "server_waiting",
                    ],
                )
                writer.writeheader()
                writer.writerow(
                    {
                        "gpu_util_percent": 90,
                        "gpu_memory_used_mib": 13000,
                        "cpu_percent": 40,
                        "server_running": 4,
                        "server_waiting": 0,
                    }
                )
            result = summarize(root, 10, 1, telemetry)
            self.assertEqual(result["completed_tasks"], 1)
            self.assertEqual(result["decisions"], 2)
            self.assertEqual(result["completion_tokens_per_second"], 2)
            self.assertEqual(result["failed_tasks"], 1)
            self.assertEqual(result["gpu_memory_peak_mib"], 13000)

    def test_recommendation_uses_lowest_near_best_complete_run(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = [
                {
                    "concurrency": c,
                    "complete": True,
                    "returncode": 0,
                    "decisions_per_second": rate,
                    "completed_tasks": 20,
                    "decisions": 200,
                    "wall_seconds": 100,
                    "completion_tokens_per_second": 20,
                    "request_p95_seconds": 2,
                    "gpu_memory_peak_mib": 13000,
                    "gpu_util_mean_percent": 80,
                    "failed_tasks": 0,
                }
                for c, rate in [(2, 1.0), (4, 1.96), (6, 2.0)]
            ]
            publish(root, rows)
            self.assertEqual(
                json.loads((root / "recommendation.json").read_text())[
                    "lowest_concurrency_within_5pct_of_best"
                ],
                4,
            )


if __name__ == "__main__":
    unittest.main()
