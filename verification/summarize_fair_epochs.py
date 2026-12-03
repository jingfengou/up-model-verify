"""Verify every rank and chunk before reporting a four-GPU, ten-epoch mean."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean, median


def load(path):
    return json.loads(path.read_text())


def fp32(path):
    row = load(path)
    if (row["n"], row["warmup"], row["dtype"], row["allow_tf32"], len(row["ms"])) != (
        8192,
        10,
        "float32",
        False,
        21,
    ) or not (0 <= row["sample_relative_error"] < 5e-5):
        raise ValueError(f"Incompatible SGEMM receipt: {path}")
    if not all(math.isfinite(ms) and ms > 0 for ms in row["ms"]):
        raise ValueError(f"Invalid event time: {path}")
    return 2 * row["n"] ** 3 / (median(row["ms"]) * 1e9)


def timing_summary(root, epoch_size, epochs, ranks):
    seconds = [[0.0] * ranks for _ in range(epochs)]
    for rank in range(ranks):
        totals = [0] * epochs
        kernels = [0] * epochs
        comm = [0] * epochs
        next_step = 0
        with (root / f"chunks-r{rank}.jsonl").open() as stream:
            for line in stream:
                c = json.loads(line)
                a, b = c["first_step"], c["last_step"]
                if (
                    c["rank"] != rank
                    or c["device"] != rank
                    or a != next_step
                    or not a <= b < epochs * epoch_size
                    or a // epoch_size != b // epoch_size
                    or c["compute_ns"] <= 0
                    or c["kernels"] <= 0
                ):
                    raise ValueError(f"Invalid interval on rank {rank}: {a}..{b}")
                totals[a // epoch_size] += c["compute_ns"]
                kernels[a // epoch_size] += c["kernels"]
                comm[a // epoch_size] += c["communication"]
                next_step = b + 1
        if next_step != epochs * epoch_size:
            raise ValueError(
                f"Incomplete rank {rank}: {next_step} / {epochs * epoch_size} steps"
            )
        for i, total in enumerate(totals):
            r = load(root / f"epoch-{i + 1:02}-r{rank}.json")
            if (r["rank"], r["epoch"], r["steps"], r["compute_ns"]) != (
                rank,
                i + 1,
                epoch_size,
                total,
            ):
                raise ValueError(f"Invalid epoch receipt: rank {rank}, epoch {i + 1}")
            if (
                sum(r["compute_kernels"].values()),
                sum(r["communication_kernels"].values()),
            ) != (kernels[i], comm[i]):
                raise ValueError(f"Invalid kernel counts: rank {rank}, epoch {i + 1}")
            seconds[i][rank] = total / 1e9
    raw = list(map(sum, seconds))
    return dict(
        epochs=epochs,
        steps_per_rank_per_epoch=epoch_size,
        per_rank_s=seconds,
        raw_card_s_by_epoch=raw,
        total_measured_card_s=sum(raw),
        mean_card_s=mean(raw),
    )


def summarize(root, capacity, reference, epoch_size=5005):
    result = timing_summary(root, epoch_size, 10, 4)
    factor = fp32(capacity) / fp32(reference)
    return dict(
        result,
        fp32_factor=factor,
        mean_a100_equivalent_card_s=result["mean_card_s"] * factor,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("timing", type=Path)
    p.add_argument("capacity", type=Path)
    p.add_argument(
        "--steps-per-epoch", type=int, choices=(925, 1849, 3696, 5005), default=5005
    )
    p.add_argument(
        "--reference",
        type=Path,
        required=True,
        help="Path to your reference card calibration receipt",
    )
    args = p.parse_args()
    print(
        json.dumps(
            summarize(args.timing, args.capacity, args.reference, args.steps_per_epoch),
            indent=2,
        )
    )
