"""Run the YOLOX COCO evaluator, then take a distributed optimizer step."""

import argparse
from datetime import timedelta
import os
from types import SimpleNamespace
from unittest.mock import patch

import torch
from pycocotools.coco import COCO
from torch import distributed as dist
from torch.nn.parallel import DistributedDataParallel

from yolox.evaluators.coco_evaluator import COCOEvaluator
from yolox.layers.jit_ops import FastCOCOEvalOp
from yolox.utils import synchronize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("gloo", "nccl"), default="gloo")
    parser.add_argument("--preinstalled", action="store_true")
    args = parser.parse_args()

    device_ids = None
    device = torch.device("cpu")
    if args.backend == "nccl":
        device_ids = [int(os.environ["LOCAL_RANK"])]
        torch.cuda.set_device(device_ids[0])
        device = torch.device("cuda", device_ids[0])
    dist.init_process_group(args.backend, timeout=timedelta(seconds=90))
    try:
        rank = dist.get_rank()
        if dist.get_world_size() < 2:
            raise RuntimeError("Launch this check with at least two ranks")

        model = DistributedDataParallel(torch.nn.Linear(16, 16).to(device), device_ids)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        coco = COCO()
        box = {"image_id": 1, "category_id": 1, "bbox": [0, 0, 64, 64]}
        coco.dataset = {
            "info": {},
            "images": [{"id": 1, "width": 64, "height": 64}],
            "categories": [{"id": 1, "name": "test"}],
            "annotations": [dict(box, id=1, area=4096, iscrowd=0)],
        }
        coco.createIndex()
        loader = SimpleNamespace(dataset=SimpleNamespace(coco=coco), batch_size=1)
        evaluator = COCOEvaluator(loader, (64, 64), 0.001, 0.65, 1)
        with (
            patch.object(
                dist, "barrier", side_effect=AssertionError("Rank-local COCO evaluation entered a barrier")
            ),
            patch.object(FastCOCOEvalOp, "load", autospec=True, side_effect=FastCOCOEvalOp.load) as load,
            patch.object(
                FastCOCOEvalOp, "jit_load", autospec=True, side_effect=FastCOCOEvalOp.jit_load
            ) as jit_load,
        ):
            ap, ap50, _ = evaluator.evaluate_prediction([dict(box, score=1.0)], torch.ones(3))
            assert load.call_count == int(rank == 0)
            assert jit_load.call_count == int(rank == 0 and not args.preinstalled)
        if rank == 0:
            assert abs(ap - 1.0) < 1e-12 and abs(ap50 - 1.0) < 1e-12, (ap, ap50)
            print(f"COCO AP={ap:.6f}, AP50={ap50:.6f}, preinstalled={args.preinstalled}")

        # Mirror the evaluator and trainer barriers before the first DDP backward.
        synchronize()
        synchronize()
        model(torch.ones(2, 16, device=device)).sum().backward()
        optimizer.step()
        synchronize()
        print(f"rank={rank} {args.backend} post-evaluation optimizer step passed")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
