"""Render the accuracy and GPU-efficiency tables from the platform receipts."""

import argparse
from decimal import Decimal
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parent
START = "<!-- accuracy:start -->"
END = "<!-- accuracy:end -->"
PLATFORMS = ("cuda", "mx-c500", "author-source")
STATUS = {
    "training": "训练中",
    "paused": "已暂停，待续跑",
    "unavailable": "原训练源码未公开",
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"), parse_float=Decimal)


def cell(run, official):
    if run["status"] != "verified":
        return STATUS[run["status"]]
    baseline, value = official["score"], run["score"]
    if run["images"] != official["images"] or not 0 <= value <= 100:
        raise ValueError(f"Invalid validation result: {run}")
    delta = value - baseline
    relative = delta / baseline * 100
    unit = " AP" if official["unit"] == "AP" else "%"
    gap_unit = " AP" if unit == " AP" else " 个百分点"
    verdict = "通过" if abs(relative) <= 5 else "超出 5%"
    return f"{value:.3f}{unit}（{delta:+.3f}{gap_unit} / {relative:+.2f}%，{verdict}）"


def make_table():
    official = read_json(ROOT / "results" / "official.json")
    measured = [read_json(ROOT / platform / "results.json") for platform in PLATFORMS]
    if any(set(runs) != set(official) for runs in measured):
        raise ValueError("Platform receipts and official task IDs do not match")
    lines = [
        "| 模型 | 数据集与指标 | 官方配置 | 官方精度 | 改版 UP · NVIDIA A100/A800 | 改版 UP · 沐曦 C500 | 作者源码复跑 |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for task, spec in official.items():
        unit = " AP" if spec["unit"] == "AP" else "%"
        columns = [
            f"**{spec['model']}**", spec["dataset"], spec["recipe"], f"**{spec['score']}{unit}**",
            *(cell(runs[task], spec) for runs in measured),
        ]
        lines.append("| " + " | ".join(columns) + " |")
    return "\n".join(lines)


def efficiency_table():
    lines = [
        "| 模型 | 全局 BS / 训练精度 | 改版 UP · NVIDIA | 改版 UP · 沐曦 C500 | 作者源码复跑 · NVIDIA |",
        "| --- | --- | --- | --- | --- |",
    ]
    for task, model, recipe, batch, nvidia in (
        ("fair", "ResNet50（FAIR）", "256 / FP32", 64, "a800"),
        ("yolox", "YOLOX-S", "64 / AMP", 16, "a800"),
        ("detect", "YOLO26s 检测", "128 / AMP", 32, "a800"),
        ("classify", "YOLO26s 分类", "256 / AMP", 64, "a800"),
        ("detr", "DETR R50", "32 / FP32", 8, "a800"),
    ):
        pair = ROOT / "results" / f"epoch-efficiency-{task}.json"
        data = read_json(pair) if pair.exists() else {}
        cells = []
        author = "a100" if task in ("detect", "classify") else nvidia
        for key, platform in ((nvidia, nvidia), ("c500", "c500"), ("author", author)):
            receipt = ROOT / "results" / f"epoch-efficiency-{task}-{key}.json"
            if receipt.exists():
                data[key] = read_json(receipt)
            if key not in data:
                cells.append(f"{platform.upper()}，4×{batch}，待十轮回执")
                continue
            r = data[key]
            raw = r["mean_card_s"]
            rate = (f"（{data[nvidia]['mean_card_s'] / raw:.3f}×）"
                    if nvidia in data else "（待 NVIDIA 基准）")
            cells.append(f"{platform.upper()} [{raw:,.1f}](results/{receipt.name if receipt.exists() else pair.name}){rate}")
        lines.append("| " + " | ".join([model, recipe, *cells]) + " |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Fail if README.md is out of date")
    mode.add_argument("--update", action="store_true", help="Update the generated README table")
    args = parser.parse_args()
    tables = [(START, END, make_table()), ("<!-- efficiency:start -->", "<!-- efficiency:end -->", efficiency_table())]
    if not (args.check or args.update):
        if hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(encoding="utf-8")
        print("\n\n".join(table for _, _, table in tables))
        return
    path = ROOT / "README.md"
    before = path.read_text(encoding="utf-8")
    after = before
    for start, end, table in tables:
        if after.count(start) != 1 or after.count(end) != 1:
            parser.error(f"Missing or duplicated README markers: {start}")
        intro, _, region = after.partition(start)
        _, ending, rest = region.partition(end)
        if not ending:
            parser.error(f"Misordered README markers: {start}")
        after = f"{intro}{start}\n\n{table}\n\n{end}{rest}"
    if args.check and before != after:
        parser.exit(1, "README tables are stale. Run python generate_summary.py --update.\n")
    if args.update and before != after:
        path.write_text(after, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
