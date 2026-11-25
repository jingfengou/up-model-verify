"""Run the registered UP FAIR graph on Torch7's weight and input fixture."""

import argparse
import json
from pathlib import Path

import torch

from up.models.model_helper import ModelHelper


def setup_model(config, fixture):
    assert config["runtime"]["fp16"] is False
    assert config["runtime"]["random_seed"] == 0
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    model = ModelHelper(config).cuda()
    count = sum(p.numel() for p in model.parameters())
    weights = torch.from_file(str(fixture / "weights.f32"), size=count, dtype=torch.float32).cuda()
    with torch.no_grad():
        offset = 0
        for parameter in model.parameters():
            next_offset = offset + parameter.numel()
            parameter.copy_(weights[offset:next_offset].reshape_as(parameter))
            offset = next_offset
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("warmup", type=int)
    parser.add_argument("batches", type=int)
    parser.add_argument("--kineto-trace", type=Path, help="Export a MetaX GPU trace")
    args = parser.parse_args()
    assert torch.cuda.device_count() == 1
    config = json.loads(args.config.read_text())
    model = setup_model(config, args.fixture)
    x = torch.from_file(str(args.fixture / "input.f32"), size=64 * 3 * 224 * 224,
                        dtype=torch.float32).reshape(64, 3, 224, 224).cuda()
    y = torch.arange(64, device="cuda")
    reference = torch.from_file(str(args.fixture / "logits.f32"), size=64 * 1000,
                                dtype=torch.float32).reshape(64, 1000)

    def logits():
        return model.head(model.backbone({"image": x}))["logits"]

    with torch.no_grad():
        model.eval()
        actual = logits().cpu()
        torch.testing.assert_close(actual, reference, atol=0.003, rtol=0.002)
        print(f"initial_fp32_logit_max_abs_diff={(actual - reference).abs().max().item():.8f}")
    model.train()
    sgd = config["trainer"]["optimizer"]
    assert sgd["type"] == "SGD"
    optimizer = torch.optim.SGD(model.parameters(), **sgd["kwargs"])

    def step():
        optimizer.zero_grad()
        loss = model.post_process.cls_loss(logits(), y)
        loss.backward()
        optimizer.step()
        return loss

    for _ in range(args.warmup):
        step()
    torch.cuda.synchronize()

    def profile_batches(mark_batch):
        for _ in range(args.batches):
            with mark_batch("train_batch"):
                last_loss = step()
        torch.cuda.synchronize()
        return last_loss

    if args.kineto_trace:
        with torch.profiler.profile(activities=[
            torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA
        ]) as profiler:
            loss = profile_batches(torch.profiler.record_function)
        profiler.export_chrome_trace(str(args.kineto_trace))
    else:
        torch.cuda.profiler.start()
        with torch.autograd.profiler.emit_nvtx():
            loss = profile_batches(torch.cuda.nvtx.range)
        torch.cuda.profiler.stop()
    assert loss.isfinite().item()
    print(f"profiled_steps={args.batches} last_loss={loss.item():.6f}")


if __name__ == "__main__":
    main()
