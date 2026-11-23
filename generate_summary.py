"""Render the accuracy table from the platform receipts."""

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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Fail if README.md is out of date")
    mode.add_argument("--update", action="store_true", help="Update the generated README table")
    args = parser.parse_args()
    table = make_table()
    if not (args.check or args.update):
        if hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(encoding="utf-8")
        print(table)
        return
    path = ROOT / "README.md"
    before = path.read_text(encoding="utf-8")
    intro, marker, region = before.partition(START)
    old, ending, rest = region.partition(END)
    if not marker or not ending:
        parser.error("Missing README accuracy markers")
    new = f"\n\n{table}\n\n"
    if args.check and old != new:
        parser.exit(1, "README table is stale. Run python generate_summary.py --update.\n")
    if args.update and old != new:
        path.write_text(intro + marker + new + ending + rest, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
