"""Instrument only private copies of the archived UP and Meta DETR implementations."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path


def replace(path, digest, edits, syntax="python"):
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Unexpected source: {path}")
    text = path.read_text()
    for old, new in edits:
        if text.count(old) != 1:
            raise ValueError(f"Ambiguous anchor in {path}: {old}")
        text = text.replace(old, new)
    if syntax == "python":
        compile(text, str(path), "exec")
    path.write_text(text)


def stage(task, source, config, work, expected):
    if hashlib.sha256(config.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Unexpected training recipe: {config}")
    work.mkdir(exist_ok=False)
    src = work / "source"
    shutil.copytree(
        source,
        src,
        symlinks=True,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".git"),
    )
    timer = Path(__file__).with_name("epoch_kernel_timer.py")
    if task == "yolox-author":
        shutil.copy2(config, work / "yolox_s_post_eval.py")
        shutil.copy2(timer, src)
        replace(
            src / "yolox/core/trainer.py",
            "7900bca8652249604d45d8e61adb04629b154bdc77effb4e579ff6ff9aff6a1f",
            [
                (
                    "        for self.epoch in range(self.start_epoch, self.max_epoch):",
                    "        from epoch_kernel_timer import EpochKernelTimer\n"
                    "        assert self.start_epoch == 0 and self.max_epoch == 300 and self.max_iter == 1849\n"
                    "        assert torch.distributed.get_world_size() == 4\n"
                    "        self.timer = EpochKernelTimer(self.max_iter, '.')\n        for self.epoch in range(10):",
                ),
                (
                    "            self.train_one_iter()",
                    "            step = self.epoch * self.max_iter + self.iter\n"
                    "            self.timer.start(step)\n            self.train_one_iter()",
                ),
                (
                    "            self.after_iter()",
                    "            self.after_iter()\n            self.timer.finish(step)",
                ),
            ],
        )
    elif task == "detr-author":
        shutil.copy2(config, work / "recipe.json")
        recipe = json.loads(config.read_text())
        assert (
            recipe["epochs"],
            recipe["batch_size"],
            recipe["lr_drop"],
            recipe["resume"],
        ) == (150, 8, 100, "")
        shutil.copy2(timer, src)
        replace(
            src / "main.py",
            "e4ccf3f577814b58505cc832ad03448366c215031e8d2e594b92eb018989d370",
            [
                (
                    "for epoch in range(args.start_epoch, args.epochs):",
                    "assert args.start_epoch == 0 and args.epochs == 150\n    for epoch in range(10):",
                ),
            ],
        )
        replace(
            src / "engine.py",
            "9b9221a849c888d5243389972cde15864bfaf91b8bff5e242680b6196969eeb0",
            [
                (
                    "    for samples, targets in metric_logger.log_every(data_loader, print_freq, header):",
                    "    from epoch_kernel_timer import EpochKernelTimer\n"
                    "    assert len(data_loader) == 3696 and torch.distributed.get_world_size() == 4\n"
                    "    timer = EpochKernelTimer(len(data_loader), '.')\n"
                    "    for i, (samples, targets) in enumerate(metric_logger.log_every(data_loader, print_freq, header)):\n"
                    "        step = epoch * len(data_loader) + i\n        timer.start(step)",
                ),
                (
                    "        optimizer.step()",
                    "        optimizer.step()\n        timer.finish(step)",
                ),
            ],
        )
    else:
        steps, epochs = {
            "detect": (925, 70),
            "classify": (5005, 200),
            "detr": (3696, 150),
        }[task]
        shutil.copy2(config, work / "archived-train.yaml")
        runner = src / "up/runner/base_runner.py"
        shutil.copy2(timer, runner.parent)
        replace(
            runner,
            "ac2712e003a1d5ae64e53c50339409f2f33a50aa1e8645c89b42b66905a1b01f",
            [
                (
                    "        self._hooks('before_train')",
                    "        from up.runner.epoch_kernel_timer import EpochKernelTimer\n"
                    f"        assert self.start_iter == 0 and self.train_epoch_size == {steps}\n"
                    f"        assert self.max_iter == {epochs} * self.train_epoch_size\n"
                    "        assert torch.distributed.get_world_size() == 4\n"
                    "        timer = EpochKernelTimer(self.train_epoch_size, '.')\n        self._hooks('before_train')",
                ),
                (
                    "range(self.start_iter, self.max_iter):",
                    "range(self.start_iter, 10 * self.train_epoch_size):",
                ),
                (
                    "            batch = self.get_batch('train')",
                    "            timer.start(iter_idx)\n            batch = self.get_batch('train')",
                ),
                (
                    "            # Keep cur_iter",
                    "            timer.finish(iter_idx)\n            # Keep cur_iter",
                ),
            ],
        )
    (work / "input.json").write_text(
        json.dumps(
            dict(
                task=task,
                source=str(source),
                recipe=str(config),
                recipe_sha256=expected,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "task", choices=("detect", "classify", "detr", "detr-author", "yolox-author")
    )
    for arg in ("source", "config", "work"):
        p.add_argument(arg, type=Path)
    p.add_argument("recipe_sha256")
    a = p.parse_args()
    stage(a.task, a.source, a.config, a.work, a.recipe_sha256)
