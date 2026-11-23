"""Run Megvii COCO evaluation on an UP EMA or native YOLOX-S checkpoint."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--coco", type=Path, required=True)
    parser.add_argument("--format", choices=("up", "megvii"), required=True)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--batch", type=int, default=16)
    args = parser.parse_args()

    import torch
    from yolox.exp import get_exp

    torch.cuda.set_device(args.device)
    exp = get_exp(None, "yolox-s")
    exp.data_dir = str(args.coco.resolve(strict=True))
    exp.test_conf = 0.001
    evaluator = exp.get_evaluator(args.batch, False)
    if len(evaluator.dataloader.dataset) != 5000:
        raise ValueError("Expected all 5,000 COCO val2017 images")
    model = exp.get_model()
    # Megvii training checkpoints can contain NumPy scalars. Use trusted weights.
    state = torch.load(args.weights, map_location="cpu", weights_only=args.format == "up")
    if args.format == "up":
        weights = {key.removeprefix("model."): val for key, val in state["ema"]["model"].items()}
    else:
        weights = state["model"]
    model.load_state_dict(weights, strict=True)
    model.cuda(args.device).eval()
    with torch.no_grad():
        ap, ap50, summary = exp.eval(model, evaluator, False, half=False)
    print(summary)
    print(json.dumps({"images": 5000, "ap": 100 * ap, "ap50": 100 * ap50}))


if __name__ == "__main__":
    main()
