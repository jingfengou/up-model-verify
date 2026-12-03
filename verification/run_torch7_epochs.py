"""Run the archived four-card FAIR command, changing only the output and timing copy."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

from stage_reference_epochs import replace
from reduce_torch7_epochs import convert


def run():
    lane = Path(__file__).resolve().parent
    work = Path.cwd()
    recipe = json.loads((work / "input.json").read_text())
    command = list(recipe["command"])
    if (
        recipe["revision"] != "985e569d468d23baeef5b952954dcdf3c61c5e73"
        or recipe["train_batches_per_epoch"] != 5005
        or command[1] != "main.lua"
        or not recipe["fp32"]
        or recipe["tf32"]
    ):
        raise ValueError("Unexpected FAIR recipe")
    prefix = Path(command[0]).parents[1]
    root = prefix.parents[1]
    view = json.loads(
        (Path(command[command.index("-data") + 1]) / "READY.json").read_text()
    )
    if any(view[k] != recipe["image_index"][k] for k in ("counts", "indices_sha256")):
        raise ValueError("ImageNet view does not match archive")
    for flag, expected in (("-nGPU", "4"), ("-batchSize", "256"), ("-nEpochs", "90")):
        assert command[command.index(flag) + 1] == expected
    devices = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    assert len(set(devices)) == len(devices) == 4
    src = work / "timed-source"
    shutil.copytree(root / "fair", src, ignore=shutil.ignore_patterns(".git"))
    replace(
        src / "main.lua",
        "56c1b3e5d09fd3a1501f6dd08c9d57a1a4b07e50b00961dc237b9cdeeb96d823",
        [
            (
                "for epoch = startEpoch, opt.nEpochs do",
                "assert(startEpoch == 1 and opt.nEpochs == 90)\n"
                "assert(trainLoader:size() == 5005 and valLoader:size() == 196)\n"
                "local timing = require 'torch7_epoch_ranges'\nfor epoch = 1, 10 do\n   timing.begin_epoch()",
            ),
            (
                "   -- Run model on validation set",
                "   timing.end_epoch()\n\n   -- Run model on validation set",
            ),
        ],
        syntax="lua",
    )
    replace(
        src / "train.lua",
        "21d9567e76d09725c21d22f8999a9a9f345f1d2527b57dafd1e29d15ddee698a",
        [
            (
                "   local trainSize = dataloader:size()",
                "   local timing = require 'torch7_epoch_ranges'\n"
                "   local trainSize = dataloader:size()",
            ),
            (
                "   self.model:training()\n   for n, sample in dataloader:run() do",
                "   self.model:training()\n   for n, sample in dataloader:run() do\n      timing.begin_step(epoch, n)",
            ),
            (
                "      optim.sgd(feval, self.params, self.optimState)",
                "      optim.sgd(feval, self.params, self.optimState)\n      timing.end_step()",
            ),
        ],
        syntax="lua",
    )
    shutil.copy2(lane / "torch7_epoch_ranges.lua", src)
    env = os.environ | dict(
        PATH=f"{prefix}/bin:/usr/local/cuda/bin:{os.environ['PATH']}",
        LD_LIBRARY_PATH=f"{prefix}/lib:/usr/local/cuda/lib64",
        CUDA_DEVICE_ORDER="PCI_BUS_ID",
        NVIDIA_TF32_OVERRIDE="0",
        CUDNN_PATH="/lib/x86_64-linux-gnu/libcudnn.so.9",
        TERM="dumb",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        UP_NVTX_BRIDGE=str(work / "markers.so"),
    )
    for name, flag, extra in (
        ("LUA_PATH", "--lr-path", f"{prefix}/lua/?.lua;{prefix}/lua/?/init.lua;"),
        ("LUA_CPATH", "--lr-cpath", f"{prefix}/lib/?.so;"),
    ):
        env[name] = (
            extra
            + subprocess.check_output(
                [prefix / "bin/luarocks", "path", flag], text=True, env=env
            ).strip()
            + ";;"
        )
    subprocess.run(
        [
            "cc",
            "-shared",
            "-fPIC",
            "-I/usr/local/cuda/include",
            lane / "torch7_nvtx.c",
            "-ldl",
            "-o",
            env["UP_NVTX_BRIDGE"],
        ],
        check=True,
    )
    for file in ("main.lua", "train.lua", "torch7_epoch_ranges.lua"):
        subprocess.run(
            [command[0], "-e", f"assert(loadfile('{file}'))"],
            env=env,
            cwd=src,
            check=True,
        )
    for flag, folder in (("-save", "weights"), ("-gen", "gen")):
        (work / folder).mkdir()
        command[command.index(flag) + 1] = str(work / folder)
    (work / "effective.json").write_text(
        json.dumps(
            dict(
                command=command,
                devices=devices,
                hashes={
                    f: hashlib.sha256((src / f).read_bytes()).hexdigest()
                    for f in ("main.lua", "train.lua")
                },
            ),
            indent=2,
        )
    )
    # Put temporary SQLite and profiler exports on node-local scratch, not on shared storage.
    import tempfile

    with tempfile.TemporaryDirectory(prefix="up-fair-nsys-") as tmp:
        if shutil.disk_usage(tmp).free < 80 * 1024**3:
            raise OSError("Timing capture requires 80 GiB of free local scratch")
        env["TMPDIR"] = tmp
        subprocess.run(
            [
                "nsys",
                "profile",
                "--trace=cuda,nvtx",
                "--sample=none",
                "--cpuctxsw=none",
                "--capture-range=cudaProfilerApi",
                "--capture-range-end=repeat:10",
                "-o",
                str(work / "epoch"),
                *command,
            ],
            cwd=src,
            env=env,
            check=True,
        )
        reports = sorted(work.glob("*.nsys-rep"))
        if len(reports) != 10:
            raise ValueError(
                f"Expected ten distinct Nsight reports, got {len(reports)}"
            )
        dest = work / "gpu-timing"
        dest.mkdir()
        # Files are named by Nsight; use embedded epoch numbers, never lexicographic order.
        db = Path(tmp) / "epoch.sqlite"
        for report in reports:
            subprocess.run(
                ["nsys", "export", "--type=sqlite", "-o", db, report], check=True
            )
            convert(db, dest)
            db.unlink()
    for rank in range(4):
        with (dest / f"chunks-r{rank}.jsonl").open("x") as out:
            for epoch in range(1, 11):
                out.write((dest / f"chunk-{epoch:02}-r{rank}.json").read_text() + "\n")


if __name__ == "__main__":
    run()
