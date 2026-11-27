"""Generate the four matched UP recipes or validate a finished ten-epoch arm."""

import argparse
import copy
import hashlib
import json
import math
from pathlib import Path


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def prepare(base, historical, output):
    from up.utils.general.yaml_loader import load_yaml

    template = load_yaml(str(base))
    old = json.loads(historical.read_text())
    old_train = old["dataset"]["train"]["dataset"]["kwargs"]["transformer"]
    old_hook = {h["type"]: h.get("kwargs", {}) for h in old["hooks"]}
    assert old_hook["yolox_batch_resize"]["random_size"] == [14, 26]
    assert old_train[1]["type"] == "random_perspective_yolox"
    assert template["net"][1]["kwargs"]["csp_shortcut"] is False
    assert template["dataset"]["train"]["dataset"]["kwargs"]["transformer"][1]["type"] == "yolox_megvii_affine"
    assert template["trainer"]["lr_scheduler"]["kwargs"]["T_max"] == 300
    output.mkdir(exist_ok=False)
    controls = []
    for residual in (0, 1):
        for augment in (0, 1):
            cfg = copy.deepcopy(template)
            cfg["runtime"].update(random_seed=0, rank_init=False)
            cfg["runtime"]["dnn"].update(benchmark=False, deterministic=True)
            assert cfg["dataset"]["dataloader"]["kwargs"]["worker_init"] is False
            cfg["trainer"]["max_iter"] = 1849 * 10
            cfg["hooks"].append({"type": "factorial_audit"})
            neck = cfg["net"][1]["kwargs"]
            neck["csp_shortcut"] = not residual
            train = cfg["dataset"]["train"]["dataset"]["kwargs"]
            hooks = {h["type"]: h.get("kwargs", {}) for h in cfg["hooks"]}
            if not augment:
                train["transformer"] = copy.deepcopy(old_train)
                hooks["yolox_noaug"]["transformer"] = copy.deepcopy(old_hook["yolox_noaug"]["transformer"])
                hooks["yolox_batch_resize"]["random_size"] = [14, 26]
            # JSON is also a UP-readable YAML document; no inherited keys remain implicit.
            (output / f"r{residual}a{augment}.yaml").write_text(json.dumps(cfg, indent=2) + "\n")
            del neck["csp_shortcut"], train["transformer"]
            del hooks["yolox_noaug"]["transformer"], hooks["yolox_batch_resize"]["random_size"]
            controls.append(canonical(cfg))
    if len(set(controls)) != 1:
        raise ValueError("Recipes differ outside the two assigned factors")
    print("Non-factor settings SHA-256:", hashlib.sha256(controls[0].encode()).hexdigest())


def finish(arm, baseline):
    receipt = json.loads((arm / "initial.json").read_text())
    samples = [(arm / f"sample-rank{i}.json").read_text() for i in range(4)]
    if arm != baseline:
        if json.loads((baseline / "initial.json").read_text()) != receipt:
            raise ValueError("Initial model or data differs from the baseline")
        if any(x != (baseline / f"sample-rank{i}.json").read_text() for i, x in enumerate(samples)):
            raise ValueError("Primary image order differs from the baseline")
    rows = json.loads((arm / "outputs/results/metrics.json").read_text())
    assert len(rows) == 1 and rows[0]["epoch"] == 10 and rows[0]["iter"] == 18489
    ap = rows[0]["metrics"]["bbox.AP"] * 100
    assert math.isfinite(ap) and 0 < ap < 100
    ckpts = arm / "outputs/checkpoints"
    receipt = dict(receipt, ap=ap, arm=arm.name,
                   checkpoint_sha256={p: sha(ckpts / p) for p in ("ckpt_e10.pth", "ckpt_best.pth")},
                   metrics_sha256=sha(arm / "outputs/results/metrics.json"))
    (arm / "complete.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"{arm.name}: epoch 10 = {ap:.4f} AP", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    prep = sub.add_parser("prepare")
    for key in ("base", "historical", "output"):
        prep.add_argument(key, type=Path)
    final = sub.add_parser("finish")
    for key in ("arm", "baseline"):
        final.add_argument(key, type=Path)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.base, args.historical, args.output)
    else:
        finish(args.arm, args.baseline)
