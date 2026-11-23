"""Evaluate a checkpoint with the UP source snapshot and resolved run configuration."""

import argparse
import os
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True, help="Resolved YAML or running_config.json")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    parser.add_argument("--gpus", type=int, required=True)
    args = parser.parse_args()
    import yaml

    source = args.source.resolve(strict=True)
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    weights = args.weights.resolve(strict=True)
    output = args.output.resolve()
    expected = config.get("runtime", {}).get("expected_world_size")
    if args.gpus < 1 or (expected is not None and args.gpus != expected):
        parser.error(f"GPU count incompatible with config (expected_world_size={expected})")
    if not (source / "up" / "__main__.py").is_file() or not weights.is_file():
        parser.error("Expected an UP source root and a local checkpoint file")

    saver = config["saver"]
    if "type" in saver:
        saver = saver["kwargs"]["save_cfg"]
    saver.pop("resume_model", None)
    saver.update(
        auto_resume=False,
        pretrain_model=str(weights),
        save_dir=str(output / "weights"),
        results_dir=str(output / "results"),
    )
    output.mkdir(parents=True)
    effective = output / "eval.yaml"
    effective.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(source), env.get("PYTHONPATH")]))
    with (output / "validation.log").open("xb") as log:
        subprocess.run(
            [sys.executable, "-m", "up", "train", "--evaluate",
             "--config", str(effective), "--ng", str(args.gpus)],
            cwd=output, env=env, stdout=log, stderr=subprocess.STDOUT, check=True,
        )
    print(output / "validation.log")


if __name__ == "__main__":
    main()
