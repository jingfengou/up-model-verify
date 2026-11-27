"""Read-only UP hook: fingerprint the initial model and the primary image order."""

import hashlib
import json
from pathlib import Path

import torch.distributed as dist
from up.utils.general.hook_helper import Hook
from up.utils.general.registry_factory import HOOK_REGISTRY


@HOOK_REGISTRY.register("factorial_audit")
class FactorialAudit(Hook):
    def before_train(self):
        runner = self.runner_ref()
        assert runner.start_iter == 0 and runner.train_epoch_size == 1849
        assert runner.max_iter == 18490 and dist.get_world_size() == 4
        self.samples = []
        self.baseline = Path.cwd().parent / "r0a0"
        if dist.get_rank() != 0:
            return
        model = runner.model.module.state_dict()
        h = hashlib.sha256()
        for name, value in sorted(model.items()):
            h.update(name.encode() + b"\0")
            h.update(value.detach().cpu().contiguous().numpy().tobytes())
        ids = runner.data_loaders["train"].dataset.img_ids
        assert len(ids) == 118287 and len(runner.data_loaders["test"].dataset) == 5000
        rec = {"model_sha256": h.hexdigest(), "tensors": len(model), "world_size": 4,
               "train_ids_sha256": hashlib.sha256(json.dumps(list(ids)).encode()).hexdigest()}
        text = json.dumps(rec, sort_keys=True) + "\n"
        Path("initial.json").write_text(text)
        if Path.cwd() != self.baseline and (self.baseline / "initial.json").read_text() != text:
            raise ValueError("Initial state differs from same-hardware control")

    def before_forward(self, cur_iter, input):
        if cur_iter < 4:
            ids = list(map(int, input["image_id"]))
            assert len(ids) == 16
            self.samples.append(ids)
            if cur_iter == 3:
                name = f"sample-rank{dist.get_rank()}.json"
                text = json.dumps(self.samples) + "\n"
                Path(name).write_text(text)
                if Path.cwd() != self.baseline and (self.baseline / name).read_text() != text:
                    raise ValueError("First paired batches differ in primary image order")
