"""Stage the archived YOLOX-S recipe and its platform extension in a fresh run."""

import argparse
import hashlib
import shutil
import tarfile
from pathlib import Path

from prepare_fair_epoch_timing import replace_once


def checked(path, digest):
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Archive mismatch: {path}")
    return path


def prepare(archive, work, platform):
    tarball = checked(
        archive / "main-source.tar",
        "6d6df0558cfc77d2079406044c3c26586588b12f8240cec2349f43b11f949084",
    )
    ext_path, ext_sha = {
        "a800": (
            "up/extensions",
            "1e3e84f5f92b9f0b6a5199dfc1a440e1f820a7fdd75b8426e3d2c88a8a6799d5",
        ),
        "c500": (
            "up/platform/metax_cuda",
            "7b634786fb388f3ad7c45155550e0d84655b34203d2ec4d8ea363d410bc0ab32",
        ),
    }[platform]
    ext = checked(
        archive / "source-afb76c6" / ext_path / "_C.cpython-312-x86_64-linux-gnu.so",
        ext_sha,
    )
    work.mkdir(exist_ok=False)
    src = work / "source"
    with tarfile.open(tarball) as tar:
        tar.extractall(src, filter="data")
    shutil.copy2(ext, src / ext_path / ext.name)
    runner = checked(
        src / "up/runner/base_runner.py",
        "e62fc13b871ffa9a64b392e314172a76ed9c6a748bd05dae8e159c1aa2aa6f42",
    )
    # The main-result jobs overlaid the repaired resize recipe and its include.
    for rel, digest in (
        (
            "three_vendor/yolox_s_megvii_aligned.yaml",
            "221b652511d4db31a703f488356bf59b6acfd40721dd1a5eef03771cf329b2ad",
        ),
        (
            "_components/yolox_s.yaml",
            "20e4f56163fcaecabf383900684acc9de85480cde2d63787d59a086656516ba6",
        ),
    ):
        path = Path("configs/benchmarks") / rel
        (src / path).parent.mkdir(exist_ok=True)
        shutil.copy2(checked(archive / "source-afb76c6" / path, digest), src / path)
    text = replace_once(
        runner.read_text(),
        "        self._hooks('before_train')",
        "        from up.runner.epoch_kernel_timer import EpochKernelTimer\n"
        "        assert self.start_iter == 0 and self.train_epoch_size == 1849\n"
        "        assert torch.distributed.get_world_size() == 4\n"
        "        timer = EpochKernelTimer(self.train_epoch_size, '.')\n"
        "        self._hooks('before_train')",
    )
    text = replace_once(
        text,
        "range(self.start_iter, self.max_iter):",
        "range(self.start_iter, 10 * self.train_epoch_size):",
    )
    text = replace_once(
        text,
        "            batch = self.get_batch('train')",
        "            timer.start(iter_idx)\n            batch = self.get_batch('train')",
    )
    text = replace_once(
        text,
        "            # Keep cur_iter",
        "            timer.finish(iter_idx)\n            # Keep cur_iter",
    )
    compile(text, str(runner), "exec")
    runner.write_text(text)
    shutil.copy2(Path(__file__).with_name("epoch_kernel_timer.py"), runner.parent)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("platform", choices=("a800", "c500"))
    args = parser.parse_args()
    prepare(args.archive, args.work, args.platform)
