"""Run Megvii COCO evaluation on an UP EMA or native YOLOX-S checkpoint."""

import argparse
import json
from pathlib import Path


def _up_ema_state(state):
    ema = state.get("ema")
    if not isinstance(ema, dict):
        raise ValueError("UP checkpoint has no EMA state")
    weights = ema.get("ema_state_dict")
    if weights is None:
        model = ema.get("model")
        weights = model if isinstance(model, dict) else None
    if weights is None:
        raise ValueError(f"Unsupported UP EMA checkpoint keys: {sorted(ema)}")
    return {key.removeprefix("model."): value for key, value in weights.items()}


def _native_up_model(config_path, weights, decoder):
    import torch
    from up.models.model_helper import ModelHelper
    from up.utils.model.normalize import is_bn

    with config_path.open(encoding="utf-8") as stream:
        config = json.load(stream)
    net = ModelHelper(config["net"])
    if config["runtime"].get("special_bn_init", False):
        for module in net.modules():
            if is_bn(module):
                module.eps, module.momentum = 1e-3, 0.03
    net.load_state_dict(weights, strict=True)

    class NativePredictions(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.net = net

        def forward(self, images):
            features = self.net.neck(self.net.backbone({"image": images}))
            levels = self.net.roi_head(features)["preds"]
            decoder.hw = [box.shape[-2:] for _, box, _ in levels]
            outputs = [
                torch.cat((box, obj.sigmoid(), cls.sigmoid()), dim=1).flatten(2)
                for cls, box, obj in levels
            ]
            return decoder.decode_outputs(torch.cat(outputs, dim=2).permute(0, 2, 1), images.type())

    return NativePredictions()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--coco", type=Path, required=True)
    parser.add_argument("--format", choices=("up", "megvii"), required=True)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument(
        "--up-config", type=Path,
        help="Native UP running_config.json. Put the training source on PYTHONPATH.",
    )
    parser.add_argument(
        "--trust-up-checkpoint",
        action="store_true",
        help="Allow full pickle loading for a provenance-verified UP checkpoint.",
    )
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
    # Full pickle loading is opt-in because it can execute checkpoint code.
    state = torch.load(
        args.weights,
        map_location="cpu",
        weights_only=args.format == "up" and not args.trust_up_checkpoint,
    )
    if args.format == "up":
        weights = _up_ema_state(state)
        if args.up_config is None:
            model.load_state_dict(weights, strict=True)
        else:
            model = _native_up_model(args.up_config, weights, model.head)
    else:
        model.load_state_dict(state["model"], strict=True)
    model.cuda(args.device).eval()
    with torch.no_grad():
        ap, ap50, summary = exp.eval(model, evaluator, False, half=False)
    print(summary)
    print(json.dumps({"images": 5000, "ap": 100 * ap, "ap50": 100 * ap50}))


if __name__ == "__main__":
    main()
