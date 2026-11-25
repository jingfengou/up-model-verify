"""Count GPU kernel time inside labeled ResNet50 batches in Nsight exports."""

from bisect import bisect_right
from collections import defaultdict
import json
from pathlib import Path
import sqlite3
from statistics import mean
import sys


OPERATOR_NAMES = {
    "conv_backward": "conv_backward",
    "ConvolutionBackward0": "conv_backward",
    "bn_backward": "bn_backward",
    "CudnnBatchNormBackward0": "bn_backward",
    "NativeBatchNormBackward0": "bn_backward",
}
METRICS = ("train_batch", "conv_backward", "bn_backward")


def busy_ms(intervals):
    total = previous_end = 0
    for start, end in sorted(intervals):
        total += max(0, end - max(start, previous_end))
        previous_end = max(end, previous_end)
    return total / 1_000_000


def summarize(path):
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as db:
        ranges = db.execute(
            """SELECT n.start, n.end, n.globalTid, coalesce(n.text, s.value)
               FROM NVTX_EVENTS n LEFT JOIN StringIds s ON s.id = n.textId
               WHERE n.end > n.start ORDER BY n.start"""
        ).fetchall()
        kernels = db.execute(
            """SELECT k.start, k.end, r.start, r.globalTid, k.deviceId
               FROM CUPTI_ACTIVITY_KIND_KERNEL k LEFT JOIN CUPTI_ACTIVITY_KIND_RUNTIME r
               ON k.correlationId = r.correlationId"""
        ).fetchall()
        assert len(kernels) == db.execute(
            "SELECT count(*) FROM CUPTI_ACTIVITY_KIND_KERNEL"
        ).fetchone()[0], "Ambiguous CUDA launch correlation"

    batches = [(start, end) for start, end, _, name in ranges if name == "train_batch"]
    assert len(batches) == 30 and len({row[-1] for row in kernels}) == 1
    batch_starts = [start for start, _ in batches]
    operators = defaultdict(list)
    for start, end, thread, name in ranges:
        tag = OPERATOR_NAMES.get((name or "").split(",", 1)[0])
        if tag is not None:
            operators[thread, tag].append((start, end))
    operator_starts = {key: [start for start, _ in records] for key, records in operators.items()}

    by_batch = [defaultdict(list) for _ in batches]
    for start, end, launch, thread, _ in kernels:
        assert launch is not None, "Missing CUDA launch correlation"
        index = bisect_right(batch_starts, launch) - 1
        assert index >= 0 and launch < batches[index][1], "Kernel outside profiled batches"
        by_batch[index]["train_batch"].append((start, end))
        for tag in METRICS[1:]:
            key = thread, tag
            op_index = bisect_right(operator_starts.get(key, ()), launch) - 1
            if op_index >= 0 and launch < operators[key][op_index][1]:
                by_batch[index][tag].append((start, end))

    measurements = {tag: [busy_ms(row[tag]) for row in by_batch] for tag in METRICS}
    assert all(x > 0 for values in measurements.values() for x in values)
    return {
        "batches": len(batches),
        "kernels": len(kernels),
        "mean_ms": {tag: mean(values) for tag, values in measurements.items()},
        "per_batch_ms": measurements,
    }


def main(paths):
    reports = {path.stem: summarize(path) for path in map(Path, paths)}
    results = {
        label: {
            tag: mean(run["mean_ms"][tag] for name, run in reports.items()
                      if name.startswith(label + "-"))
            for tag in METRICS
        }
        for label in ("fair", "up")
    }
    print(json.dumps({"mean_ms": results, "runs": reports}, indent=2))


if __name__ == "__main__":
    main(sys.argv[1:])
