"""Score COCO bbox predictions at the 5,000-image val2017 annotation scope."""

import argparse
import json
from pathlib import Path


def score(annotations, predictions, inferred_ids=None):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    truth = COCO(str(annotations))
    ids = truth.getImgIds()
    if len(ids) != 5000:
        raise ValueError(f"Expected 5,000 COCO images, found {len(ids)}")
    if inferred_ids is not None and (len(inferred_ids) != len(ids) or set(inferred_ids) != set(ids)):
        raise ValueError("Validator image IDs do not match the annotation set")
    results = json.loads(predictions.read_text(encoding="utf-8"))
    if not results:
        return {"images": len(ids), "ap": 0.0, "ap50": 0.0, "ap75": 0.0}
    evaluator = COCOeval(truth, truth.loadRes(results), "bbox")
    evaluator.params.imgIds = sorted(ids)
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()
    ap, ap50, ap75 = (float(value) * 100 for value in evaluator.stats[:3])
    return {"images": len(ids), "ap": ap, "ap50": ap50, "ap75": ap75}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(score(args.annotations, args.predictions)))


if __name__ == "__main__":
    main()
