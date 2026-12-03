"""UP hooks used by the public experiment entry point."""

import json
from pathlib import Path

from epoch_kernel_timer import EpochKernelTimer
from up.utils.env.dist_helper import env
from up.utils.general.hook_helper import Hook
from up.utils.general.registry_factory import HOOK_REGISTRY


@HOOK_REGISTRY.register("verify_kernel_time")
class KernelTime(Hook):
    def before_train(self):
        runner = self.runner_ref()
        if runner.start_iter != 0:
            raise ValueError("Efficiency measurements must start at step zero")
        self.timer = EpochKernelTimer(runner.train_epoch_size, Path.cwd())

    def before_train_step(self, cur_iter):
        self.timer.start(cur_iter)

    def after_train_step(self, cur_iter):
        runner = self.runner_ref()
        saving = (
            (cur_iter + 1) % runner.save_latest_freq == 0
            if runner.only_save_latest
            else runner.is_save(cur_iter)
        )
        self.timer.finish(cur_iter, flush=saving or runner.is_test(cur_iter))


@HOOK_REGISTRY.register("verify_accuracy")
class Accuracy(Hook):
    def after_eval(self, metrics):
        if env.is_master():
            runner = self.runner_ref()
            row = {"metrics": dict(metrics)}
            if runner.training:
                row["step"] = runner.cur_iter + 1
            with Path("accuracy.jsonl").open("a", encoding="utf-8") as out:
                print(json.dumps(row), file=out)
