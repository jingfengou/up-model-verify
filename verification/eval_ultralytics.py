"""Independently evaluate YOLO26s using the native Ultralytics validator."""

import argparse
import json
from pathlib import Path

from score_coco import score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("detect", "classify"), required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, help="COCO instances_val2017.json for detect")
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    parser.add_argument("--device", default="0")
    parser.add_argument("--workers", type=int, help="Defaults to 8 for detection and 16 for classification")
    args = parser.parse_args()
    detect = args.task == "detect"
    if detect and args.annotations is None:
        parser.error("--annotations is required for detection")

    from ultralytics import YOLO

    weights = args.weights.resolve(strict=True)
    data = args.data.resolve(strict=True)
    output = args.output.resolve()
    output.mkdir(parents=True)
    model = YOLO(str(weights))
    workers = args.workers if args.workers is not None else (8 if detect else 16)
    options = dict(data=str(data), device=args.device, plots=False, workers=workers,
                   project=str(output), name="validation")
    if detect:
        from ultralytics.models.yolo.detect import DetectionValidator

        class CapturedValidator(DetectionValidator):
            def eval_json(self, stats):
                self.image_ids = [int(Path(path).stem) for path in self.dataloader.dataset.im_files]
                return super().eval_json(stats.copy())

        validator = None

        def capture(*positional, **keywords):
            nonlocal validator
            validator = CapturedValidator(*positional, **keywords)
            return validator

        model.val(validator=capture, imgsz=640, batch=64, half=False, save_json=True, **options)
        receipt = score(args.annotations, validator.save_dir / "predictions.json", validator.image_ids)
    else:
        def check_validation(validator):
            if len(validator.dataloader.dataset) != 50000:
                raise ValueError("Expected all 50,000 ImageNet-1K validation images")
            if not validator.args.half or validator.dataloader.batch_size != 128:
                raise ValueError("Expected FP16 validation with a batch size of 128")

        model.add_callback("on_val_start", check_validation)
        metrics = model.val(imgsz=224, batch=128, half=True, **options)
        receipt = {"images": 50000, "top1": 100 * float(metrics.top1), "top5": 100 * float(metrics.top5)}
    with (output / "evaluation.json").open("x", encoding="utf-8") as stream:
        json.dump(receipt, stream, indent=2)
        stream.write("\n")
    print(json.dumps(receipt))


if __name__ == "__main__":
    main()
