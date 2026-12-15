"""Estimate light Test400 output bytes from existing Test200 JSON, without inference."""

import json
from copy import deepcopy
from statistics import mean

from configs.paths import ROOT


def main():
    parents = [
        "EXP008_smallfov_test200",
        "EXP011_cloud_test200_c8",
        "EXP012_smallfov_test200",
    ]
    results = []
    for name in parents:
        root = ROOT / "outputs/evaluation/aprs-test" / name
        sizes = []
        for p in sorted(root.glob("*/*/trajectory.json")):
            doc = deepcopy(json.loads(p.read_text()))
            for obs in doc["observations"]:
                obs.update(rgb_sha256="0" * 64, egosphere_sha256="0" * 64)
            for step in doc["steps"]:
                before = doc["observations"][step["observation_index"]]
                after = doc["observations"][step["result_observation_index"]]
                step.update(
                    model_raw_response=json.dumps(
                        {
                            "choices": [{"message": {"content": step["raw_response"]}}],
                            "model": "aprs-exp012",
                            "usage": step.get("usage"),
                        }
                    ),
                    diagnostics={
                        "content": step["raw_response"],
                        "finish_reason": step.get("finish_reason"),
                        "response_received": True,
                        "response_accepted": True,
                        "model_mismatch": False,
                    },
                    parsed_action=step["action"],
                    executed_action=step["action"],
                    pose_before_deg=[before["yaw"], before["pitch"]],
                    pose_after_deg=[after["yaw"], after["pitch"]],
                )
            doc["source"] = {
                "dataset": "/home/xiaofeng/datasets/APRS/APRS_Test_SmallFOV_400",
                "official": {"extra": "x" * 1500},
            }
            size = len((json.dumps(doc, ensure_ascii=False, indent=2) + "\n").encode())
            # Both the attempt and committed task JSON are retained; plus two rounded filesystem blocks.
            sizes.append(2 * ((size + 4095) // 4096) * 4096)
        assert len(sizes) == 200
        overhead = sum(p.stat().st_size for p in root.iterdir() if p.is_file()) * 2
        results.append(
            {
                "source": str(root),
                "tasks_observed": len(sizes),
                "estimated_400_task_bytes": round(
                    mean(sizes) * 400 + overhead + 400 * 2 * 4096
                ),
                "largest_task_pair_bytes": max(sizes),
            }
        )
    total = sum(r["estimated_400_task_bytes"] for r in results)
    result = {
        "models": results,
        "estimated_1200_task_bytes": total,
        "recommended_budget_bytes": max(total * 2, 256 * 1024**2),
        "method": "Actual 600 task JSON lengths expanded to new schema; 2 retained JSON copies; 4KiB file rounding and two directory blocks per task; doubled existing run-level files. Estimate only; response wrappers/diagnostics and failed retries vary.",
        "excludes": "Existing Test400 dataset, original panoramas, model weights and CPU replay RAM; no generated image files.",
    }
    path = ROOT / "outputs/analysis/lightweight_replay_validation/storage_estimate.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
