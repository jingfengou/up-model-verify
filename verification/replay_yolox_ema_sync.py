"""Replay the epoch after a trusted native UP checkpoint and capture one EMA BN sync."""

import argparse
from datetime import timedelta
import json
import os
from pathlib import Path
from unittest.mock import patch


def replay(args):
    import torch
    import torch.distributed as dist
    from up.runner.base_runner import BaseRunner
    from up.utils.env import dist_helper
    from up.utils.general.cfg_helper import merge_opts_into_cfg
    from up.utils.general.global_flag import DIST_BACKEND
    from up.utils.general.yaml_loader import load_yaml

    DIST_BACKEND.backend = "dist"
    archived = json.loads(args.config.read_text(encoding="utf-8"))
    # UP consumes optimizer/scheduler registry keys before writing running_config.json.
    cfg = merge_opts_into_cfg(archived["args"]["opts"], load_yaml(str(args.recipe), "up"))
    cfg["args"] = dict(archived["args"], opts=[], config_path=str(args.recipe), no_running_config=True)
    cfg["saver"]["resume_model"] = str(args.checkpoint)
    for key in ("save_dir", "results_dir"):
        if not Path(cfg["saver"][key]).resolve().is_relative_to(args.output):
            raise ValueError(f"Refusing to write outside the fresh output directory: {key}")

    runner = BaseRunner(cfg, work_dir=str(args.output))
    size = runner.train_epoch_size
    # Legacy checkpoints save the scheduler cursor before its end-of-batch update.
    if not args.epoch * size - 2 <= runner.start_iter <= args.epoch * size:
        raise ValueError(f"Checkpoint resumed at step {runner.start_iter}, expected epoch {args.epoch}")
    # Keep the archived optimizer/schedule. Sample exactly one epoch of updates
    # before the only validation, even when its saved cursor trails the boundary.
    runner.max_iter = runner.start_iter + size
    runner.is_test = lambda index: index + 1 == runner.max_iter
    real_sync = dist_helper.all_reduce_norm
    captures = 0

    def observed_sync(module):
        nonlocal captures
        if module is not runner.ema.model:
            return real_sync(module)
        captures += 1
        if captures != 1:
            raise RuntimeError(f"Unexpected EMA sync at step {runner.cur_iter}")
        master = dist.get_rank() == 0
        if master:
            before = {key: value.detach().cpu() for key, value in module.state_dict().items()}
            torch.save({"ema": {"ema_state_dict": before}}, args.output / "ema-before-sync.pth")
        real_sync(module)
        if master:
            after = {key: value.detach().cpu() for key, value in module.state_dict().items()}
            torch.save({"ema": {"ema_state_dict": after}}, args.output / "ema-after-sync.pth")
            changed = [key for key in before if not torch.equal(before[key], after[key])]
            record = {
                "source_epoch": args.epoch, "eval_epoch": args.epoch + 1,
                "train_world_size": dist.get_world_size(), "capture_rank": 0,
                "start_iter": runner.start_iter, "capture_iter": runner.cur_iter,
                "training_batches": runner.max_iter - runner.start_iter,
                "state_tensors": len(before), "changed_keys": changed,
                "l1_enabled": runner.model.module.yolox_post.use_l1,
            }
            (args.output / "capture.json").write_text(json.dumps(record, indent=2) + "\n")

    with patch.object(dist_helper, "all_reduce_norm", observed_sync):
        runner.train()
    if captures != 1:
        raise RuntimeError(f"Expected one EMA sync; captured {captures}")
    dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("recipe", "config", "checkpoint", "coco", "output"):
        parser.add_argument(f"--{arg}", type=Path, required=True)
    parser.add_argument("--epoch", type=int, required=True, help="Last completed checkpoint epoch")
    args = parser.parse_args()
    for arg in ("recipe", "config", "checkpoint", "coco"):
        setattr(args, arg, getattr(args, arg).resolve(strict=True))
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    os.environ.update(UP_COCO_ROOT=str(args.coco), UP_MEGVII_YOLOX_OUTPUT_ROOT=str(args.output))
    os.chdir(args.output)
    from up.utils.env.launch import launch

    launch(replay, 4, args=args, start_method="spawn", timeout=timedelta(minutes=5))


if __name__ == "__main__":
    main()
