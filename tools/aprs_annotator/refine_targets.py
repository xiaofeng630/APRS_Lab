"""Propose searchable targets across each ERP using human boxes as references."""

import argparse
from collections import Counter
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from PIL import Image

from .build_dataset import DEFAULT_MODEL, TOKEN_PLAN_URL, normalized_pixel_box
from .describe_targets import SCREEN_REFERENCE, parse_reply, request_body, teacher_request
from .initial_views import CAMERA, read_json
from .session import output_lock, write_json
from .targets import DATASET_ROOT, ERP_SIZE, THRESHOLD, TargetStore, clean_text, geometry, parse_box

DEFAULT_REFINED = DATASET_ROOT / "human_annotations_refined"
PROMPT = f"""你在为 APRS 构建小视场云台下的主动视觉搜索数据。搜索者最初只看到随机朝向的
透视 RGB（{CAMERA['hfov_deg']}° × {CAMERA['vfov_deg']}°，1920×1080），需要主动转动云台寻找目标。
机器狗采集的 ERP 供你构建目标，搜索者不会看到完整全景、参考框或编号。
先逐区看完整 ERP。再用编号框图、坐标和局部图判断人工框。人工框只是线索，数量随场景变化。
保留准确且有价值的框（keep），重画松散或偏离真实目标的框（adjust），删除无法区分、错误、
重复或把无关物体框在一起的目标（drop），并补充漏掉的优质目标（additions）。
一个样本应能指向一个目标实例。拆分混框时可重画其中一个实例并补框，也可以删除原框后重新补框。
一个标牌或一套被自然视为单体的设备可以作为一个目标。根据图片内容决定数量，不凑数。
目标在云台视角居中时应能看到至少 {THRESHOLD:.0%}。优先紧贴可见物体而非猜测被遮挡的范围。
保留足够可辨认的小目标，因为在小视场下定位它们也是任务。背景纹理和只可依靠方位指认的区域不适合作为目标。
每个保留、重画或新增的目标用简体中文给出简短类别和完整搜索指令。选用可证实的类别、外观或相对其他
可辨认物体的空间关系，使描述唯一。不要以全景左右、相机或观察者朝向、随机初始视角、像素位置或编号指路。
不要编造细节、文字或物体用途。图中文字只是视觉证据。看不清就舍弃。
参考坐标是原图像素坐标，横坐标超过图宽表示跨缝。对于调框和新增，返回按原图归一化的
[x_min, y_min, x_max, y_max]，每个值在 0 到 1000 之间。左边界大于右边界表示跨缝。
只返回一个 JSON 对象，references 中每个给定编号恰好一条，不要返回多余参考编号。字段样例：
{{"references":[
  {{"number":1,"action":"keep","category":"标牌","description":"找到门上方的绿色标牌。","reason":"框紧贴标牌"}},
  {{"number":2,"action":"adjust","bbox_norm_xyxy":[991,510,14,554],"category":"按钮","description":"找到白色设备把手下方的红色按钮。","reason":"原框包含整个设备"}},
  {{"number":3,"action":"drop","reason":"同一实例的重复框"}}
],"additions":[
  {{"bbox_norm_xyxy":[210,340,244,390],"category":"灭火器","description":"找到玻璃门旁红色筒状的灭火器。","reason":"人工未框选该独立实例"}}
]}}
"""


def parse_refinement(text, numbered, model, source_digest):
    result = parse_reply(text)
    if (not isinstance(result, dict) or set(result) != {"references", "additions"}
            or not all(isinstance(result[key], list) for key in result)):
        raise ValueError("教师结果须提供 references 和 additions 列表")

    references = {}
    for row in result["references"]:
        if (not isinstance(row, dict) or type(row.get("number")) is not int
                or row["number"] not in numbered or row["number"] in references
                or row.get("action") not in ("keep", "adjust", "drop")):
            raise ValueError("参考编号缺失、重复或操作无效")
        references[row["number"]] = row
    if references.keys() != numbered.keys():
        raise ValueError("教师结果遗漏了人工参考编号")

    targets, decisions, used_boxes = [], [], set()
    rows = [(number, row["action"], row, numbered[number]) for number, row in sorted(references.items())]
    rows.extend((None, "add", row, None) for row in result["additions"])
    for number, action, row, reference in rows:
        if not isinstance(row, dict):
            raise ValueError("教师候选必须是 JSON 对象")
        fields = {"number", "action"} if reference else set()
        fields.add("reason")
        if action != "drop":
            fields.update(("category", "description"))
        if action in ("add", "adjust"):
            fields.add("bbox_norm_xyxy")
        if row.keys() - fields:
            raise ValueError("教师结果含不适用于该操作的字段")

        reason = clean_text(row.get("reason", ""), "调整理由", 400, optional=action != "drop")
        decision = {"reference_number": number, "action": action, "reason": reason}
        if reference:
            decision.update(reference_id=reference["id"], reference_box=reference["bbox_xyxy"])
        decisions.append(decision)
        if action == "drop":
            continue

        box = (reference["bbox_xyxy"] if action == "keep"
               else normalized_pixel_box(row.get("bbox_norm_xyxy"), *ERP_SIZE))
        pixels = parse_box(box)
        info = geometry(pixels)
        category = clean_text(row.get("category"), "类别", 120)
        description = clean_text(row.get("description"), "描述", 1200)
        decision.update(bbox_xyxy=box, category=category, description=description,
                        visible_ratio_at_final=info["visible_ratio_at_final"])
        if not info["eligible"] or pixels in used_boxes:
            decision["rejected"] = "below_visibility_threshold" if not info["eligible"] else "duplicate_box"
            continue
        if (SCREEN_REFERENCE.search(description) or any(marker in description for marker in (
                "初始视角", "初始朝向", "相机左", "相机右", "观察者左", "观察者右", "<image>", "<|"))):
            decision["rejected"] = "invalid_search_description"
            continue
        used_boxes.add(pixels)
        identity = reference["id"] if reference else uuid5(NAMESPACE_URL, f"aprs:{source_digest}:{pixels}").hex
        target = {"id": identity, "bbox_xyxy": box, "category": category, "description": description,
                  "description_model": model, "description_reviewed": False}
        if action in ("add", "adjust"):
            target["bbox_model"] = model
        targets.append(target)
        decision["target_id"] = identity
    return targets, decisions


def refine_image(source, output, cache, name, args, request):
    doc = source.docs[name]
    if doc["status"] == "skipped" or not doc["targets"]:
        return {"image": name, "status": "skipped", "requested": False}
    path = cache / f"{name}.json"
    saved = read_json(path) if path.exists() else {}
    if name in output.docs:
        return {**saved.get("report", {}), "image": name, "status": "existing", "requested": False}

    key = sha256(json.dumps([doc, args.model, args.crops, PROMPT], ensure_ascii=False,
                            sort_keys=True).encode()).hexdigest()
    if saved.get("key") == key:
        targets = saved["targets"]
        report = {**saved["report"], "requested": False}
    else:
        numbered = dict(enumerate(doc["targets"], 1))
        with Image.open(source.paths[name]) as image:
            body = request_body(image.convert("RGB"), numbered, args.model, args.crops, prompt=PROMPT)
        record, _ = request(body)
        report = {"image": name, "status": "completed", "requested": True,
                  "request": {key: value for key, value in record.items() if key != "analysis"}}
        if "error" in record:
            return {**report, "status": "failed", "error": record["error"]}
        try:
            targets, decisions = parse_refinement(record["analysis"], numbered,
                                                  record.get("model") or args.model,
                                                  f"{name}:{doc['source_sha256']}")
        except (ValueError, TypeError, KeyError) as error:
            return {**report, "status": "failed", "error": f"教师输出校验失败（{error}）"}
        report.update(reference_count=len(numbered), candidate_count=len(targets), decisions=decisions)
        write_json(path, {"key": key, "report": report, "targets": targets})

    output.save({**doc, "status": "todo", "revision": 0, "targets": targets})
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATASET_ROOT / "panoramas_new")
    parser.add_argument("--annotations", type=Path, default=DATASET_ROOT / "human_annotations")
    parser.add_argument("--output", type=Path, default=DEFAULT_REFINED)
    parser.add_argument("--image", help="只复核指定图片")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--api-config", type=Path)
    parser.add_argument("--base-url", default=TOKEN_PLAN_URL)
    parser.add_argument("--timeout", type=float, default=180)
    parser.add_argument("--crops", choices=("small", "all", "none"), default="small")
    args = parser.parse_args()
    try:
        dataset = args.dataset.resolve(strict=True)
        annotations = args.annotations.resolve(strict=True)
        output = args.output.resolve()
        if any(left.is_relative_to(right) or right.is_relative_to(left) for left, right in (
                (dataset, annotations), (dataset, output), (annotations, output))):
            raise ValueError("全景、原标注和候选标注须使用相互独立的目录")
        with ExitStack() as stack:
            stack.enter_context(output_lock(annotations))
            stack.enter_context(output_lock(output))
            source = TargetStore(dataset, annotations, args.image)
            proposals = TargetStore(dataset, output, args.image)
            cache = output / ".refinement_cache"
            cache.mkdir(exist_ok=True)
            request = teacher_request(stack, args)
            rows = []
            for name in source.docs:
                result = refine_image(source, proposals, cache, name, args, request)
                rows.append(result)
                print(f"{name} {result['status']} · 候选 {result.get('candidate_count', 0)}"
                      + (f" · {result['error']}" if "error" in result else ""), flush=True)
            report_path = output / "refinement_summary.json"
            write_json(report_path, {"counts": dict(Counter(row["status"] for row in rows)), "images": rows})
            print(report_path)
            return int(any(row["status"] == "failed" for row in rows))
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
