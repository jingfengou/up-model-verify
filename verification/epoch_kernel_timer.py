"""Device-only training windows for archived UP runners (one collector per rank)."""

import gzip
import json
import multiprocessing as mp
import os
import shutil
import sqlite3
from collections import Counter
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

try:
    import torch
except ImportError:
    torch = None

try:
    import torch_npu
except ImportError:
    torch_npu = None

_NPU_CHUNK_STEPS = 64
_NPU_PARSE_WORKERS = 16
_NPU_MAX_PENDING_CHUNKS = 32

_CUDA_COMM_TAGS = (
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
_NPU_COMM_TAGS = (
    "hccl",
    "hcom_",
    "allreduce",
    "all_reduce",
    "allgather",
    "all_gather",
    "reduce_scatter",
)


def _merge_intervals(intervals):
    total = last = 0
    for start, end in sorted(intervals):
        total += max(0, end - max(last, start))
        last = max(last, end)
    return total


def reduce_trace(events, device):
    kernels, names, communication = [], Counter(), Counter()
    for event in events:
        if event.get("ph") != "X" or event.get("cat") != "kernel":
            continue
        if int(event["args"]["device"]) != device:
            raise RuntimeError("Trace contains kernels from a different local GPU")
        name = event["name"]
        if any(tag in name.lower() for tag in _CUDA_COMM_TAGS):
            communication[name] += 1
            continue
        start = round(event["ts"] * 1000)
        kernels.append((start, start + round(event["dur"] * 1000)))
        names[name] += 1
    if not kernels:
        raise RuntimeError("Missing on-device compute kernels; cannot use CPU timings")
    return _merge_intervals(kernels), names, communication


def reduce_npu_profiler_db(db_path, device):
    kernels, names, communication = [], Counter(), Counter()
    con = sqlite3.connect(str(db_path))
    try:
        tables = {
            row[0]
            for row in con.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
        if {"COMPUTE_TASK_INFO", "TASK", "STRING_IDS"} <= tables:
            query = """
                SELECT s.value, t.startNs, t.endNs, t.deviceId
                FROM COMPUTE_TASK_INFO c
                JOIN TASK t ON c.globalTaskId = t.globalTaskId
                JOIN STRING_IDS s ON c.name = s.id
            """
            for name, start_ns, end_ns, dev_id in con.execute(query):
                if dev_id is not None and int(dev_id) != device:
                    raise RuntimeError(
                        f"Trace contains kernels from NPU {dev_id}, expected {device}"
                    )
                lname = (name or "").lower()
                if any(tag in lname for tag in _NPU_COMM_TAGS):
                    communication[name] += 1
                    continue
                if lname.startswith("memcpy") or int(end_ns) <= int(start_ns):
                    continue
                kernels.append((int(start_ns), int(end_ns)))
                names[name] += 1
        if {"COMMUNICATION_OP", "STRING_IDS"} <= tables:
            comm_query = """
                SELECT s.value, o.deviceId
                FROM COMMUNICATION_OP o
                JOIN STRING_IDS s ON o.opName = s.id
            """
            for name, dev_id in con.execute(comm_query):
                if dev_id is None or int(dev_id) == device:
                    communication[name] += 1
    finally:
        con.close()
    if not kernels:
        raise RuntimeError(
            "Missing on-device NPU compute kernels; cannot use CPU timings"
        )
    return _merge_intervals(kernels), names, communication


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


def _detect_backend():
    if torch.cuda.is_available():
        return "cuda"
    if torch_npu is not None and torch.npu.is_available():
        return "npu"
    return "cuda"


class EpochKernelTimer:
    def __init__(self, epoch_size, output_root=None):
        if torch is None:
            raise ImportError("torch is required to run EpochKernelTimer")

        self.torch = torch
        self.backend = _detect_backend()
        self.torch_npu = torch_npu if self.backend == "npu" else None
        self.size = epoch_size
        self.rank = (
            torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
        )
        if self.backend == "npu":
            self.device = torch.npu.current_device()
            self.chunk_steps = _NPU_CHUNK_STEPS
            self.parse_workers = _NPU_PARSE_WORKERS
            self.max_pending_chunks = _NPU_MAX_PENDING_CHUNKS
        else:
            self.device = torch.cuda.current_device()
            self.chunk_steps = 16
        self.root = (
            Path(output_root or os.environ["UP_FAIR_OUTPUT_ROOT"]) / "gpu-timing"
        )
        self.root.mkdir(exist_ok=True, parents=True)
        self.temp = TemporaryDirectory()
        self.trace = Path(self.temp.name) / "trace.json"
        self.npu_dir = Path(self.temp.name) / "npu-prof"
        self.profiler = None
        self.names, self.comm = Counter(), Counter()
        self.chunks, self.pending_npu = [], []
        self._npu_dirs_before = set()
        self.total = self.steps = 0

    def start(self, step):
        if self.profiler is not None:
            return
        self.first = step
        if self.backend == "npu":
            self.torch.npu.synchronize()
            self.npu_dir.mkdir(parents=True, exist_ok=True)
            self._npu_dirs_before = {p.name for p in self.npu_dir.glob("*_ascend_pt")}
            prof = self.torch_npu.profiler
            exp_types = [prof.ExportType.Db] + (
                [prof.ExportType.Text] if step == 0 else []
            )
            self.profiler = prof.profile(
                activities=[prof.ProfilerActivity.NPU],
                on_trace_ready=prof.tensorboard_trace_handler(
                    str(self.npu_dir), analyse_flag=False
                ),
                experimental_config=prof._ExperimentalConfig(
                    profiler_level=prof.ProfilerLevel.Level0,
                    export_type=exp_types,
                ),
            )
        else:
            self.torch.cuda.synchronize()
            self.profiler = self.torch.profiler.profile(
                activities=[self.torch.profiler.ProfilerActivity.CUDA]
            )
        self.profiler.start()

    def _record_chunk(self, first_step, last_step, ns, names, comm):
        self.total += ns
        self.names.update(names)
        self.comm.update(comm)
        self.steps += last_step - first_step + 1
        self.chunks.append(
            dict(
                rank=self.rank,
                device=self.device,
                first_step=first_step,
                last_step=last_step,
                compute_ns=ns,
                kernels=sum(names.values()),
                communication=sum(comm.values()),
            )
        )

    def _analyse_npu(self, path, *, max_workers, export_type):
        # torch_npu's analyse() forces start_method="fork"; restore afterward.
        prev = mp.get_start_method(allow_none=True)
        try:
            self.torch_npu.profiler.profiler.analyse(
                str(path), max_process_number=max_workers, export_type=export_type
            )
        finally:
            if prev:
                mp.set_start_method(prev, force=True)

    def _reduce_npu_dir(self, prof_dir):
        dbs = sorted(
            p for p in prof_dir.rglob("*.db") if "ascend_pytorch_profiler" in p.name
        )
        if not dbs:
            raise RuntimeError(f"Missing profiler DB under {prof_dir}")
        return reduce_npu_profiler_db(dbs[0], self.device)

    def _flush_pending_npu(self):
        if not self.pending_npu:
            return
        self._analyse_npu(
            self.npu_dir,
            max_workers=min(self.parse_workers, len(self.pending_npu)),
            export_type=[self.torch_npu.profiler.ExportType.Db],
        )
        for first_step, last_step, prof_dir in self.pending_npu:
            self._record_chunk(first_step, last_step, *self._reduce_npu_dir(prof_dir))
            shutil.rmtree(prof_dir, ignore_errors=True)
        self.pending_npu.clear()

    def _finish_npu(self, step, *, end_epoch, flush):
        self.torch.npu.synchronize()
        self.profiler.stop()
        self.profiler = None
        new_dirs = sorted(
            p
            for p in self.npu_dir.glob("*_ascend_pt")
            if p.name not in self._npu_dirs_before
        )
        if len(new_dirs) != 1:
            raise RuntimeError(
                f"Expected one new Ascend profiler dir, found {new_dirs}"
            )
        prof_dir = new_dirs[0]
        if self.first == 0 and step == 15:
            prof = self.torch_npu.profiler
            self._analyse_npu(
                prof_dir,
                max_workers=1,
                export_type=[prof.ExportType.Db, prof.ExportType.Text],
            )
            self._record_chunk(self.first, step, *self._reduce_npu_dir(prof_dir))
            tvs = sorted(prof_dir.rglob("trace_view.json"))
            if tvs:
                with gzip.open(self.root / f"sample-r{self.rank}.json.gz", "wb") as out:
                    out.write(tvs[0].read_bytes())
            shutil.rmtree(prof_dir, ignore_errors=True)
            if end_epoch or flush:
                self._flush_pending_npu()
            return
        self.pending_npu.append((self.first, step, prof_dir))
        if end_epoch or flush or len(self.pending_npu) >= self.max_pending_chunks:
            self._flush_pending_npu()

    def finish(self, step, *, flush=False):
        end_epoch = (step + 1) % self.size == 0
        target_steps = 16 if self.first == 0 else self.chunk_steps
        if step - self.first + 1 < target_steps and not (end_epoch or flush):
            return
        if self.backend == "npu":
            self._finish_npu(step, end_epoch=end_epoch, flush=flush)
        else:
            self.torch.cuda.synchronize()
            self.profiler.stop()
            self.profiler.export_chrome_trace(str(self.trace))
            self.profiler = None
            with self.trace.open() as file:
                trace = json.load(file)
            ns, names, comm = reduce_trace(trace["traceEvents"], self.device)
            if step == self.first + 15 and self.first == 0:
                with gzip.open(self.root / f"sample-r{self.rank}.json.gz", "wb") as out:
                    out.write(self.trace.read_bytes())
            self._record_chunk(self.first, step, ns, names, comm)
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
