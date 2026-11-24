"""Re-estimate BN and score the retained MSRA-style ResNet50 checkpoints."""

import argparse
import hashlib
from itertools import islice
import json
from pathlib import Path
import time

import torch
from torch import nn
from torch.utils.data import DataLoader, DistributedSampler

import msra  # From the archived training source.


CALIBRATION_BATCHES = 128
CALIBRATION_BATCH = 128
VALIDATION_BATCH = 64
RANKS = 2
SEED = 131


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save_json(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2)
        stream.write("\n")


def prepare(imagenet, cache, workers):
    cache.mkdir()
    for split in ("train", "val"):
        calibration = split == "train"
        dataset = msra.ImageNet(imagenet, split)
        batch_size = CALIBRATION_BATCH if calibration else VALIDATION_BATCH
        count = CALIBRATION_BATCHES * batch_size if calibration else len(dataset) // RANKS
        for rank in range(RANKS):
            sampler = DistributedSampler(
                dataset, num_replicas=RANKS, rank=rank, seed=SEED,
                shuffle=calibration, drop_last=calibration,
            )
            if calibration:
                sampler.set_epoch(msra.EPOCHS)
            loader = DataLoader(
                dataset, batch_size=batch_size, sampler=sampler, num_workers=workers,
                generator=torch.Generator().manual_seed(SEED + rank),
            )
            pixels = torch.empty((count, 3, 224, 224), dtype=torch.float32)
            labels = torch.empty(count, dtype=torch.long)
            offset = 0
            for images, targets in islice(loader, CALIBRATION_BATCHES if calibration else None):
                end = offset + len(targets)
                pixels[offset:end].copy_(images)
                labels[offset:end].copy_(targets)
                offset = end
            assert offset == count, (split, rank, offset, count)
            torch.save((pixels, labels), cache / f"{split}-{rank}.pt")
            print(f"prepared {split} rank {rank}: {count} images", flush=True)
    save_json(cache / "ready.json", {
        "train_index_sha256": digest(imagenet / "train.txt"),
        "validation_index_sha256": digest(imagenet / "val.txt"),
        "dataset_code_sha256": digest(Path(msra.__file__)),
        "calibration_images": CALIBRATION_BATCHES * CALIBRATION_BATCH * RANKS,
        "validation_images": len(dataset),
        "calibration_group": msra.BN_BATCH,
        "validation_batch_per_rank": VALIDATION_BATCH,
        "sampler_seed": SEED,
        "sampler_epoch": msra.EPOCHS,
        "augmentation_worker_seed": "131 + rank",
        "augmentation_workers": workers,
    })


def recalibrate(model, calibration):
    norms = [layer for layer in model.modules() if isinstance(layer, nn.BatchNorm2d)]
    original_momentum = [layer.momentum for layer in norms]
    rank_stats = []
    for images, _ in calibration:
        for layer in norms:
            layer.reset_running_stats()
            layer.momentum = None
            layer.train()
        for group in images.split(msra.BN_BATCH):
            model(group)
        rank_stats.append([(layer.running_mean.clone(), layer.running_var.clone()) for layer in norms])
    for index, layer in enumerate(norms):
        for field, buffer in enumerate((layer.running_mean, layer.running_var)):
            buffer.copy_((rank_stats[0][index][field] + rank_stats[1][index][field]) / RANKS)
        layer.momentum = original_momentum[index]
    model.eval()


def accuracy(model, validation):
    counts = torch.zeros(2, dtype=torch.long, device="cuda")
    total = 0
    for images, labels in validation:
        for batch, targets in zip(images.split(VALIDATION_BATCH), labels.split(VALIDATION_BATCH), strict=True):
            hits = model(batch).topk(5, dim=1).indices.eq(targets[:, None])
            counts[0] += hits[:, 0].sum()
            counts[1] += hits.any(dim=1).sum()
            total += len(targets)
    assert total == 50000, total
    top1, top5 = counts.tolist()
    return {"images": total, "top1": 100 * top1 / total, "top5": 100 * top5 / total}


@torch.no_grad()
def sweep(cache, output, weights, controls):
    assert (cache / "ready.json").is_file(), cache
    assert torch.cuda.device_count() == 1, "Expose exactly one idle GPU per process"
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = True
    output.mkdir(parents=True)
    model = msra.build_model().cuda().eval()

    def inputs(split):
        return [
            tuple(value.cuda() for value in torch.load(
                cache / f"{split}-{rank}.pt", map_location="cpu", weights_only=True, mmap=True,
            ))
            for rank in range(RANKS)
        ]

    calibration, validation = inputs("train"), inputs("val")
    print(f"ready on {torch.cuda.get_device_name(0)}", flush=True)
    for control in controls:
        saved = torch.load(control, map_location="cpu", weights_only=True)
        model.load_state_dict({key.removeprefix("model."): value for key, value in saved["model"].items()})
        score = accuracy(model, validation)
        score["checkpoint_sha256"] = digest(control)
        save_json(output / f"control-{control.stem}.json", score)
        print(f"control {control.name}: {score}", flush=True)
    best = -1.0
    for path in weights:
        started = time.monotonic()
        saved = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        epoch = int(path.stem.split("-")[-1])
        assert saved["execution"]["completed_batches"] == epoch * 5004, path
        model.load_state_dict({key.removeprefix("model."): value for key, value in saved["model"].items()})
        recalibrate(model, calibration)
        score = accuracy(model, validation)
        score.update(
            epoch=epoch, source_sha256=saved.get("source_sha256") or digest(path),
            seconds=round(time.monotonic() - started, 2),
            device=torch.cuda.get_device_name(0),
        )
        if score["top1"] > best:
            state = {"model": {"model." + name: value.cpu() for name, value in model.state_dict().items()},
                     "epoch": epoch}
            path_out = output / "best-recalibrated.pth"
            temporary = output / "best-recalibrated.tmp"
            torch.save(state, temporary)
            temporary.replace(path_out)
            score["checkpoint_sha256"] = digest(path_out)
            best = score["top1"]
        save_json(output / f"{path.stem}.json", score)
        print(f"{path.stem}: {score['top1']:.3f}% Top-1, {score['seconds']:.1f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    commands = parser.add_subparsers(dest="command", required=True)
    cache_command = commands.add_parser("prepare")
    cache_command.add_argument("imagenet", type=Path)
    cache_command.add_argument("--workers", type=int, default=12)
    sweep_command = commands.add_parser("score")
    sweep_command.add_argument("output", type=Path)
    sweep_command.add_argument("weights", type=Path, nargs="+")
    sweep_command.add_argument("--control", type=Path, action="append", default=[])
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.imagenet, args.cache, args.workers)
    else:
        sweep(args.cache, args.output, args.weights, args.control)


if __name__ == "__main__":
    main()
