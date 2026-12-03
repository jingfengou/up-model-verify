"""Reduce one Nsight cudaProfilerApi epoch capture; never use CPU range duration."""

from bisect import bisect_right
from collections import Counter, defaultdict
from contextlib import closing
import json
import sqlite3


def convert(db_path, dest, steps=5005):
    with closing(
        sqlite3.connect(db_path.resolve().as_uri() + "?mode=ro", uri=True)
    ) as db:
        ranges = db.execute("""SELECT n.start,n.end,n.globalTid,coalesce(n.text,s.value)
            FROM NVTX_EVENTS n LEFT JOIN StringIds s ON s.id=n.textId
            WHERE n.end>n.start ORDER BY n.start""")
        batches, comm_windows = [], defaultdict(list)
        for start, end, thread, label in ranges:
            if label == "fair:comm":
                comm_windows[thread].append((start, end))
            elif label and label.startswith("fair:"):
                _, epoch, step = label.split(":")
                batches.append((int(epoch), int(step), start, end))
        if (
            len(batches) != steps
            or not 1 <= batches[0][0] <= 10
            or any(
                e != batches[0][0] or n != i
                for i, (e, n, _, _) in enumerate(batches, 1)
            )
        ):
            raise ValueError("Incomplete, repeated, or unordered FAIR epoch")
        epoch = batches[0][0]
        starts = [b[2] for b in batches]
        comm_starts = {
            tid: [a for a, _ in spans] for tid, spans in comm_windows.items()
        }
        totals, last = [0] * 4, [0] * 4
        counts, comm = [Counter() for _ in range(4)], [Counter() for _ in range(4)]
        seen = [set() for _ in range(4)]
        rows = db.execute("""SELECT k.start,k.end,k.deviceId,s.value,r.start,r.globalTid
            FROM CUPTI_ACTIVITY_KIND_KERNEL k LEFT JOIN StringIds s ON s.id=k.demangledName
            LEFT JOIN CUPTI_ACTIVITY_KIND_RUNTIME r ON k.correlationId=r.correlationId
            ORDER BY k.start""")
        count = 0
        for start, end, gpu, name, launched, tid in rows:
            count += 1
            if launched is None or not name or gpu not in range(4) or end <= start:
                raise ValueError("Unattributed CUDA launch or bad GPU interval")
            idx = bisect_right(starts, launched) - 1
            if idx < 0 or launched > batches[idx][3]:
                raise ValueError("GPU launch outside all marked training steps")
            j = bisect_right(comm_starts.get(tid, ()), launched) - 1
            if (
                j >= 0 and launched <= comm_windows[tid][j][1]
            ) or "nccl" in name.lower():
                comm[gpu][name] += 1
                continue
            seen[gpu].add(idx)
            counts[gpu][name] += 1
            totals[gpu] += max(0, end - max(start, last[gpu]))
            last[gpu] = max(last[gpu], end)
        if (
            count
            != db.execute("SELECT count(*) FROM CUPTI_ACTIVITY_KIND_KERNEL").fetchone()[
                0
            ]
        ):
            raise ValueError("Ambiguous launch correlations")
        if not all(len(s) == steps for s in seen) or not any(comm):
            raise ValueError(
                "Missing device/batch coverage or no identified communication"
            )
    for rank in range(4):
        chunk = dict(
            rank=rank,
            device=rank,
            first_step=(epoch - 1) * steps,
            last_step=epoch * steps - 1,
            compute_ns=totals[rank],
            kernels=sum(counts[rank].values()),
            communication=sum(comm[rank].values()),
        )
        receipt = dict(
            rank=rank,
            epoch=epoch,
            steps=steps,
            compute_ns=totals[rank],
            compute_kernels=counts[rank],
            communication_kernels=comm[rank],
        )
        for kind, data in (("chunk", chunk), ("epoch", receipt)):
            with (dest / f"{kind}-{epoch:02}-r{rank}.json").open("x") as out:
                json.dump(data, out)
