"""Measure sustained dense FP32 SGEMM on one allocated device, without TF32."""

import json
from statistics import median

import torch


def main():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(0)
    n = 8192
    a = torch.randn((n, n), device="cuda", dtype=torch.float32)
    b = torch.randn_like(a)
    out = torch.empty_like(a)
    for _ in range(10):
        torch.mm(a, b, out=out)
    torch.cuda.synchronize()
    times = []
    for _ in range(21):
        start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        start.record()
        torch.mm(a, b, out=out)
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end))
    # A small high-precision cross-check catches silently reduced mantissas.
    pts = a[:8].cpu().double() @ b[:, :8].cpu().double()
    err = ((out[:8, :8].cpu().double() - pts).norm() / pts.norm()).item()
    if not err < 5e-5:
        raise ValueError(f"Result inconsistent with dense FP32: {err}")
    print(
        json.dumps(
            dict(
                device=torch.cuda.get_device_name(0),
                torch=torch.__version__,
                n=n,
                warmup=10,
                dtype="float32",
                allow_tf32=False,
                sample_relative_error=err,
                ms=times,
                tflops=2 * n**3 / (median(times) * 1e9),
            )
        )
    )


if __name__ == "__main__":
    main()
