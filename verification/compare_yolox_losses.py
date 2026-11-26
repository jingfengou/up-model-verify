"""Compare UP and Megvii training losses and gradients for identical raw predictions."""

import argparse
import json
from pathlib import Path


def compare(config, seed, l1):
    import torch
    from up.tasks.det.plugins.yolox.models.postprocess.yolox_postprocess import YoloxPostProcess
    from up.utils.general.global_flag import ALIGNED_FLAG
    from yolox.exp import get_exp

    ALIGNED_FLAG.aligned, ALIGNED_FLAG.offset = True, 0
    strides = (8, 16, 32)
    rng = torch.Generator().manual_seed(seed)
    arrays = [
        [torch.randn(2, c, 128 // s, 128 // s, generator=rng) * 0.5 for c in (80, 4, 1)]
        for s in strides
    ]
    native = [[x.clone().requires_grad_() for x in level] for level in arrays]
    source = [[x.clone().requires_grad_() for x in level] for level in arrays]
    zeros = torch.zeros(2, 3, 128, 128)
    boxes = torch.tensor([[5., 8., 49., 56., 2.], [38., 35., 110., 122., 8.]])
    targets = torch.zeros(2, 2, 5)
    targets[0, :, 0] = boxes[:, 4] - 1
    targets[0, :, 1:3] = (boxes[:, :2] + boxes[:, 2:4]) / 2
    targets[0, :, 3:5] = boxes[:, 2:4] - boxes[:, :2]

    kwargs = next(m["kwargs"] for m in config["net"] if m["name"] == "yolox_post")
    up = YoloxPostProcess(**kwargs)
    up.use_l1 = l1
    losses = up({
        "preds": native, "features": [zeros], "strides": strides,
        "gt_bboxes": [boxes, torch.empty(0, 5)], "image_info": [[128, 128]] * 2,
    })
    order = ("loc_loss", "obj_loss", "cls_loss", "l1_loss")
    up_values = torch.stack([losses[f"{up.prefix}.{name}"] for name in order])
    up_values.sum().backward()

    head = get_exp(None, "yolox-s").get_model().head
    head.use_l1 = l1
    decoded, xs, ys, expanded, origins = [], [], [], [], []
    for k, (cls, box, obj) in enumerate(source):
        out, grid = head.get_output_and_grid(torch.cat([box, obj, cls], 1), k, strides[k], box.type())
        decoded.append(out)
        xs.append(grid[..., 0])
        ys.append(grid[..., 1])
        expanded.append(torch.full_like(xs[-1], strides[k]))
        origins.append(box.flatten(2).transpose(1, 2))
    values = head.get_losses(zeros, xs, ys, expanded, targets, torch.cat(decoded, 1), origins, zeros.dtype)
    values[0].backward()
    reference = torch.stack([torch.as_tensor(v) for v in values[1:5]])
    torch.testing.assert_close(up_values, reference, rtol=1e-5, atol=2e-5)
    grad_gap = 0.0
    for up_level, source_level in zip(native, source):
        for a, b in zip(up_level, source_level):
            torch.testing.assert_close(a.grad, b.grad, rtol=1e-5, atol=2e-5)
            grad_gap = max(grad_gap, (a.grad - b.grad).abs().max().item())
    return {
        "seed": seed, "l1": l1, "components": dict(zip(order, up_values.detach().tolist())),
        "max_abs_loss_gap": (up_values - reference).abs().max().item(), "max_abs_grad_gap": grad_gap,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--up-config", required=True, type=Path)
    args = parser.parse_args()
    cfg = json.loads(args.up_config.read_text(encoding="utf-8"))
    print(json.dumps([compare(cfg, seed, l1) for seed in (3, 11, 23) for l1 in (False, True)]))
