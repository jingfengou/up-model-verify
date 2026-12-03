"""GPU-only training windows for archived UP runners (one collector per rank)."""

import json
import os
from collections import Counter
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory


def reduce_trace(events, device):
    kernels = []
    names = Counter()
    communication = Counter()
    for event in events:
        if event.get("ph") != "X" or event.get("cat") != "kernel":
            continue
        if int(event["args"]["device"]) != device:
            raise RuntimeError("Trace contains kernels from a different local GPU")
        name = event["name"]
        if any(
            tag in name.lower()
            for tag in (
                "nccl",
                "mccl",
                "msccl",
                "rccl",
                "allreduce",
                "all_reduce",
                "allgather",
                "reduce_scatter",
                "all_gather",
            )
        ):
            communication[name] += 1
            continue
        start = round(event["ts"] * 1000)
        end = start + round(event["dur"] * 1000)
        kernels.append((start, end))
        names[name] += 1
    if not kernels:
        raise RuntimeError("Missing on-device compute kernels; cannot use CPU timings")
    total = last = 0
    for start, end in sorted(kernels):
        total += max(0, end - max(last, start))
        last = max(last, end)
    return total, names, communication


def append_chunks_atomically(root, rank, rows):
    dest = Path(root) / f"chunks-r{rank}.jsonl"
    previous = dest.read_text() if dest.exists() else ""
    with NamedTemporaryFile(
        dir=root, mode="w", encoding="utf-8", delete=False
    ) as stream:
        stream.write(previous)
        for row in rows:
            stream.write(json.dumps(row))
            stream.write("\n")
    Path(stream.name).replace(dest)


class EpochKernelTimer:
    def __init__(self, epoch_size, output_root=None):
        import torch

        self.torch = torch
        self.size = epoch_size
        self.rank = (
            torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
        )
        self.device = torch.cuda.current_device()
        self.root = (
            Path(output_root or os.environ["UP_FAIR_OUTPUT_ROOT"]) / "gpu-timing"
        )
        self.root.mkdir(exist_ok=True, parents=True)
        self.temp = TemporaryDirectory()
        self.trace = Path(self.temp.name) / "trace.json"
        self.profiler = None
        self.names, self.comm = Counter(), Counter()
        self.chunks = []
        self.total = self.steps = 0

    def start(self, step):
        if self.profiler is None:
            self.first = step
            self.torch.cuda.synchronize()
            self.profiler = self.torch.profiler.profile(
                activities=[self.torch.profiler.ProfilerActivity.CUDA]
            )
            self.profiler.start()

    def finish(self, step, *, flush=False):
        end_epoch = (step + 1) % self.size == 0
        if step - self.first + 1 < 16 and not (end_epoch or flush):
            return
        self.torch.cuda.synchronize()
        self.profiler.stop()
        self.profiler.export_chrome_trace(str(self.trace))
        self.profiler = None
        with self.trace.open() as file:
            trace = json.load(file)
        ns, names, comm = reduce_trace(trace["traceEvents"], self.device)
        self.total += ns
        self.names.update(names)
        self.comm.update(comm)
        self.steps += step - self.first + 1
        row = dict(
            rank=self.rank,
            device=self.device,
            first_step=self.first,
            last_step=step,
            compute_ns=ns,
            kernels=sum(names.values()),
            communication=sum(comm.values()),
        )
        self.chunks.append(row)
        if step == self.first + 15 and self.first == 0:
            import gzip

            with gzip.open(self.root / f"sample-r{self.rank}.json.gz", "wb") as out:
                out.write(self.trace.read_bytes())
        if end_epoch:
            assert self.steps == self.size
            append_chunks_atomically(self.root, self.rank, self.chunks)
            self.chunks.clear()
            epoch = (step + 1) // self.size
            record = dict(
                epoch=epoch,
                rank=self.rank,
                steps=self.steps,
                compute_ns=self.total,
                compute_kernels=self.names,
                communication_kernels=self.comm,
            )
            dest = self.root / f"epoch-{epoch:02}-r{self.rank}.json"
            tmp = dest.with_suffix(".tmp")
            tmp.write_text(json.dumps(record))
            tmp.replace(dest)
            self.names.clear()
            self.comm.clear()
            self.total = self.steps = 0
