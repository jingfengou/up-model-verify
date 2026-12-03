"""Time the original Ultralytics trainer with all-rank callbacks, outside validation."""

import hashlib
import json
import os
import sys
from pathlib import Path

from epoch_kernel_timer import EpochKernelTimer


def main(task):
    import ultralytics
    from ultralytics.models.yolo.classify import ClassificationTrainer
    from ultralytics.models.yolo.detect import DetectionTrainer

    detect = task == "detect-author"
    cfg = json.loads(Path("recipe.json").read_text())
    expected = Path(
        os.environ["YOLO26_DETECT_SOURCE" if detect else "YOLO26_CLASSIFY_SOURCE"]
    ).resolve()
    if Path(ultralytics.__file__).resolve().parent.parent != expected:
        raise ValueError("Wrong author checkout")
    assert (cfg["epochs"], cfg["batch"], cfg["resume"]) == (
        (70 if detect else 200),
        (128 if detect else 256),
        False,
    )
    cfg.update(
        data=os.environ["COCO_YOLO_YAML" if detect else "IMAGENET_ROOT"],
        project=str(Path.cwd()),
        name="outputs",
        exist_ok=False,
        device="0,1,2,3",
    )
    if detect:
        cfg["pretrained"] = os.environ["OBJECTS365_WEIGHTS"]
        if (
            hashlib.sha256(Path(cfg["pretrained"]).read_bytes()).hexdigest()
            != "9d879c1bf2f79703d0b6175220fb113c6d8b700d61d30fcf4e37a664911933f0"
        ):
            raise ValueError("Wrong Objects365 initialization")
    trainer = (DetectionTrainer if detect else ClassificationTrainer)(overrides=cfg)
    steps = 925 if detect else 5005
    timer = None
    step = 0

    def start(t):
        nonlocal timer
        assert (
            t.start_epoch == 0
            and t.world_size == 4
            and len(t.train_loader) == steps
            and bool(t.amp)
        )
        timer = EpochKernelTimer(steps, ".")

    def end_batch(t):
        nonlocal step
        timer.finish(step)
        step += 1

    def end_epoch(t):
        assert step == (t.epoch + 1) * steps
        if t.epoch == 9:
            t.stop = True

    trainer.add_callback("on_train_start", start)
    trainer.add_callback("on_train_batch_start", lambda t: timer.start(step))
    trainer.add_callback("on_train_batch_end", end_batch)
    trainer.add_callback("on_train_epoch_end", end_epoch)
    trainer.train()
    assert step == 10 * steps


if __name__ == "__main__":
    main(sys.argv[1])
