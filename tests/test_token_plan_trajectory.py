"""手动运行一次 Token Plan APRS 闭环搜索。"""

from collections import Counter
import math
from pathlib import Path
import random
from tempfile import mkdtemp
from time import perf_counter
from unittest.mock import patch

import numpy as np
import pyarrow.parquet as pq

from configs.paths import ROOT
from data_builder import aprs_search as search
from data_builder.aprs_trajectories import BUCKETS, OUTPUT, SOURCE, generation_config, read, save, task_name
from data_builder.aprs_visibility import box_angles, box_mask, frustum_planes, visible_fraction
from data_builder.teacher import accumulate
from memory.projection import perspective_to_erp
from data_builder.token_plan import BASE_URL, MODEL, prompt_key, stream_step, token_plan_client

STOP_VISIBLE_FRACTION = 0.80
SPLIT = "train"
RUNS = ROOT / "outputs/tests/token_plan_trajectory"
TIMEOUT = 240


def sample_row(parquet):
    split_dir = OUTPUT / SPLIT
    existing = {path.name for bucket in BUCKETS for path in (split_dir / bucket).glob("row-*")}
    progress = split_dir / "progress.json"
    if progress.is_file():
        existing.update(Path(task["directory"]).name for task in read(progress)["tasks"].values())
    existing.update(path.name.rsplit("-", 1)[0] for path in RUNS.glob("row-*-*"))

    table = pq.read_table(parquet)
    candidates = [index for index in range(table.num_rows) if task_name(index) not in existing]
    random.shuffle(candidates)
    blank = np.zeros((search.HEIGHT, search.WIDTH, 3), dtype=np.uint8)
    for index in candidates:
        row = table.slice(index, 1).to_pylist()[0]
        if (not row["image_path"] or not (row["Description"] or "").strip()
                or not (SOURCE / row["image_path"]).is_file()):
            continue
        yaw, pitch = row["Pt_Theta"], row["Pt_Phi"]
        if yaw is None or pitch is None or not (-180 <= yaw <= 180 and -90 <= pitch <= 90):
            continue
        try:
            box = box_angles(row)
        except (TypeError, ValueError):
            continue
        if not all(map(math.isfinite, box)):
            continue
        # 首帧的 EgoSphere 用初始朝向居中，沿用现有教师实验的首帧可见率算法。
        _, current = perspective_to_erp(search.observation(blank, 180, pitch, 1), *search.MEMORY_SIZE)
        target = box_mask(box, math.radians(yaw), *search.MEMORY_SIZE)
        planes = frustum_planes(math.radians(yaw), math.radians(pitch), search.HFOV, search.VFOV)
        if visible_fraction(box, target, current, planes) < STOP_VISIBLE_FRACTION:
            return index, row, box
    raise ValueError(f"{SPLIT} 中没有可用于多模态搜索的未处理样本")


def request_step(client, folder, body, key):
    record, _ = stream_step(client, folder.name, body, key)
    save(folder / "request.json", {field: value for field, value in record.items() if field != "analysis"})
    return record


def main():
    parquet = SOURCE / "data" / f"{SPLIT}.parquet"
    index, row, box = sample_row(parquet)
    try:
        key = prompt_key()
    except ValueError as error:
        raise SystemExit(str(error)) from None

    RUNS.mkdir(parents=True, exist_ok=True)
    directory = Path(mkdtemp(prefix=f"{task_name(index)}-", dir=RUNS))
    template = search.PROMPT.read_text(encoding="utf-8")
    config = generation_config(MODEL, template, BASE_URL)
    config.update(stop_visible_fraction=STOP_VISIBLE_FRACTION, timeout_seconds=TIMEOUT)
    save(directory / "configuration.json", config)
    with token_plan_client(key, TIMEOUT) as client:
        def request(_session, folder, body):
            return request_step(client, folder, body, key)

        start = perf_counter()
        # 80% 只在本次独立测试中生效，退出作用域后恢复模块原值。
        with patch.object(search, "STOP_VISIBLE_FRACTION", STOP_VISIBLE_FRACTION):
            result = search.run_search(directory, index + 1, row, box, template, key, MODEL, request,
                                       dataset=SOURCE, index=index, tag=f"[{SPLIT}:{index}]")
        elapsed = round(perf_counter() - start, 3)

    usage = Counter(requests=0, responses_with_usage=0, requests_without_usage=0)
    requests = []
    for step in result["steps"]:
        api = step["api"]
        if api is not None:
            accumulate(usage, api)
            requests.append({"step": step["step"], **{key: api[key] for key in (
                "model", "first_token_seconds", "elapsed_seconds", "usage", "finish_reason", "error")}})
    save(directory / "report.json", {
        "sample_id": f"{SPLIT}:{index}", "parquet": str(parquet), "configuration": config,
        "status": result["status"], "error": result["error"], "moves": result["moves"],
        "initial_visible_fraction": result["steps"][0]["box_visible_fraction"] if result["steps"] else None,
        "max_visible_fraction": max((step["box_visible_fraction"] for step in result["steps"]), default=None),
        "elapsed_seconds": elapsed, "api_seconds": round(sum(req["elapsed_seconds"] for req in requests), 3),
        "usage_totals": dict(usage), "requests": requests, "trajectory": "trajectory.json",
    })
    print(f"搜索结果 {result['status']}，实验报告 {directory / 'report.json'}", flush=True)
    return 0 if result["status"] in ("stopped", "move_limit") and requests else 1


if __name__ == "__main__":
    raise SystemExit(main())
