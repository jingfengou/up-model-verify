"""Prepare a fresh, isolated 10-epoch measurement using the archived FAIR launch."""

import argparse
import hashlib
import shutil
import tarfile
from pathlib import Path


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"Archived source differs at {old!r}")
    return text.replace(old, new)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "stage", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    out = args.output.resolve()
    src = args.archive / "source-v2.tar.gz"
    if hashlib.sha256(src.read_bytes()).hexdigest() != (
        "d91a4268f613d46a59d6b237e65f606e528eeabb9d26e32fa19976880965c399"
    ):
        raise ValueError("Unexpected training snapshot")
    out.mkdir(exist_ok=False)
    with tarfile.open(src) as tar:
        tar.extractall(out / "source-v2", filter="data")
    if (args.archive / "c500-extension.sha256-check").exists():
        rel = Path(
            "source-v2/up/platform/metax_cuda/_C.cpython-312-x86_64-linux-gnu.so"
        )
        if hashlib.sha256((args.archive / rel).read_bytes()).hexdigest() != (
            "7b634786fb388f3ad7c45155550e0d84655b34203d2ec4d8ea363d410bc0ab32"
        ):
            raise ValueError("Unexpected C500 native extension")
        shutil.copy2(args.archive / rel, out / rel)
    shutil.copy2(src, out / src.name)
    shutil.copytree(args.stage / "imagenet", out / "imagenet", symlinks=True)
    (runner,) = (out / "source-v2").rglob("up/runner/base_runner.py")
    assert runner.parents[2] == out / "source-v2"
    text = runner.read_text()
    text = replace_once(
        text,
        "        self._hooks('before_train')",
        "        from up.runner.epoch_kernel_timer import EpochKernelTimer\n"
        "        assert self.start_iter == 0 and self.train_epoch_size == 5005\n"
        "        timer = EpochKernelTimer(self.train_epoch_size)\n"
        "        self._hooks('before_train')",
    )
    text = replace_once(
        text,
        "            batch = self.get_batch('train')",
        "            timer.start(iter_idx)\n            batch = self.get_batch('train')",
    )
    text = replace_once(
        text,
        "            # Keep cur_iter",
        "            timer.finish(iter_idx)\n"
        "            if iter_idx + 1 == 10 * self.train_epoch_size:\n"
        "                self.stop_training = True\n            # Keep cur_iter",
    )
    runner.write_text(text)
    shutil.copy2(Path(__file__).with_name("epoch_kernel_timer.py"), runner.parent)
    launch = (args.archive / "launch-native.sh").read_text()
    launch = replace_once(launch, "up-native-$model-20261125", "up-epoch-${model}-$$")
    (out / "launch.sh").write_text(launch)


if __name__ == "__main__":
    main()
