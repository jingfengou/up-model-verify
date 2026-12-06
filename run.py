"""Run an accuracy or GPU-time experiment described by a YAML file."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent
UP = ROOT / "vendor" / "UP-MultiVendor"


def run(config_path, up_root=UP):
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    unknown = config.keys() - {
        "experiment",
        "recipe",
        "platform",
        "gpus",
        "paths",
        "mounts",
        "checkpoint",
        "epochs",
        "output",
    }
    if unknown:
        raise ValueError(f"Unknown experiment settings: {sorted(unknown)}")
    mode = config["experiment"]
    if mode not in ("accuracy", "efficiency"):
        raise ValueError("experiment must be accuracy or efficiency")
    gpus = config["gpus"]
    if type(gpus) is not int or gpus < 1:
        raise ValueError("gpus must be a positive integer")
    if not (up_root / "up" / "__main__.py").is_file():
        raise FileNotFoundError(
            "Fetch the sources with git submodule update --init --recursive"
        )
    recipe_path = (config_path.parent / config["recipe"]).resolve(strict=True)
    checkpoint = config.get("checkpoint")
    epochs = config.get("epochs", 10)
    if mode == "efficiency" and (checkpoint or type(epochs) is not int or epochs < 1):
        raise ValueError("efficiency requires positive epochs and a fresh training run")
    if checkpoint:
        checkpoint = (config_path.parent / checkpoint).resolve(strict=True)
        if not checkpoint.is_file():
            raise ValueError("checkpoint must be a UP checkpoint file")
    for key, path in config.get("paths", {}).items():
        os.environ[key] = str((config_path.parent / path).resolve(strict=True))
    mounts = {}
    for name, path in config.get("mounts", {}).items():
        if name in (".", "..", "") or Path(name).name != name:
            raise ValueError("Mount names must be single directory names")
        mounts[name] = (config_path.parent / path).resolve(strict=True)
    out = config_path.parent / config["output"]
    out.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=mode + "-", dir=out)).resolve()
    print(f"Output: {work}", flush=True)
    for name, path in mounts.items():
        (work / name).symlink_to(path, target_is_directory=path.is_dir())
    os.environ["UP_FAIR_OUTPUT_ROOT"] = str(work)
    os.environ.setdefault("DEFAULT_TASKS", "cls:det")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    os.environ["UP_PLATFORM"] = config["platform"]
    sys.path.insert(0, str(up_root))
    from up.utils.general.yaml_loader import load_yaml

    recipe = load_yaml(str(recipe_path))
    runtime = recipe["runtime"]
    expected = runtime.get("expected_world_size")
    if expected is not None and gpus != expected:
        raise ValueError(f"This recipe requires {expected} processes; requested {gpus}")
    runtime.setdefault("expected_world_size", gpus)
    runtime["platform"] = config["platform"]
    saver = recipe["saver"]
    if "type" in saver:
        saver = saver["kwargs"]["save_cfg"]
    saver.pop("resume_model", None)
    saver.update(
        auto_resume=False,
        save_dir=str(work / "checkpoints"),
        results_dir=str(work / "results"),
    )
    if checkpoint:
        saver["resume_model"] = str(checkpoint)
    if mode == "efficiency":
        recipe["trainer"]["run_epochs"] = epochs
    hook = "verify_kernel_time" if mode == "efficiency" else "verify_accuracy"
    recipe.setdefault("hooks", []).append({"type": hook})
    resolved = work / "recipe.yaml"
    resolved.write_text(yaml.safe_dump(recipe, sort_keys=False), encoding="utf-8")
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        filter(None, (str(up_root), str(ROOT / "verification"), env.get("PYTHONPATH")))
    )
    env["PLUGINPATH"] = ":".join(
        filter(None, (env.get("PLUGINPATH"), "experiment_hooks"))
    )
    command = [
        sys.executable,
        "-m",
        "up",
        "train",
        "--ng",
        str(gpus),
        "--config",
        str(resolved),
    ]
    if checkpoint:
        command.append("--evaluate")
    subprocess.run(command, cwd=work, env=env, check=True)
    if mode == "efficiency":
        sys.path.insert(0, str(ROOT / "verification"))
        from summarize_fair_epochs import timing_summary

        traces = work / "gpu-timing"
        steps = json.loads((traces / "epoch-01-r0.json").read_text())["steps"]
        metrics = timing_summary(traces, steps, epochs, gpus)
        (work / "efficiency.json").write_text(json.dumps(metrics, indent=2))
    result = work / ("efficiency.json" if mode == "efficiency" else "accuracy.jsonl")
    if not result.is_file() or not result.stat().st_size:
        raise RuntimeError(f"No results produced: {result}")
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--up-root", type=Path, default=UP, help="UP training source checkout")
    args = parser.parse_args()
    run(args.config.resolve(strict=True), args.up_root.resolve(strict=True))
