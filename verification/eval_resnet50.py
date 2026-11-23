"""Validate the MSRA-style UP ResNet50 using saved BN statistics and a center crop."""

import argparse
from collections import Counter
import json
from pathlib import Path, PurePosixPath


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--imagenet", type=Path, required=True, help="Directory with val.txt and images/")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()

    from PIL import Image
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, Dataset
    from torchvision import models, transforms

    class ImageNetVal(Dataset):
        def __init__(self, root):
            self.root = root / "images"
            self.samples = []
            for line in (root / "val.txt").read_text(encoding="utf-8").splitlines():
                name, label = line.rsplit(maxsplit=1)
                path = PurePosixPath(name)
                if path.is_absolute() or ".." in path.parts:
                    raise ValueError(f"Invalid ImageNet path: {name}")
                self.samples.append((name, int(label)))
            if Counter(y for _, y in self.samples) != {y: 50 for y in range(1000)}:
                raise ValueError("Expected all 50,000 ImageNet-1K validation labels")
            if len({name for name, _ in self.samples}) != 50000:
                raise ValueError("ImageNet index contains duplicate image paths")
            self.transform = transforms.Compose([
                transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(),
            ])
            self.mean = torch.tensor([123.68, 116.78, 103.94])[:, None, None] / 255

        def __len__(self):
            return len(self.samples)

        def __getitem__(self, index):
            name, label = self.samples[index]
            with Image.open(self.root / name) as source:
                pixels = self.transform(source.convert("RGB"))
            return (pixels - self.mean) * 255, label

    device = torch.device(args.device)
    # Match the graph in scripts/author_recipe/msra.py used to train these weights.
    model = models.resnet50(weights=None)
    model.maxpool = nn.MaxPool2d(3, stride=2, ceil_mode=True)
    model.conv1.bias = nn.Parameter(torch.zeros(64))
    for stage in (model.layer2, model.layer3, model.layer4):
        stage[0].conv1.stride = (2, 2)
        stage[0].conv2.stride = (1, 1)
    saved = torch.load(args.weights, map_location="cpu", weights_only=True)["model"]
    model.load_state_dict({key.removeprefix("model."): value for key, value in saved.items()})
    model.to(device).eval()
    loader = DataLoader(ImageNetVal(args.imagenet), batch_size=args.batch, num_workers=args.workers)
    counts = torch.zeros(2, dtype=torch.int64, device=device)
    images = 0
    with torch.inference_mode():
        for pixels, labels in loader:
            matches = model(pixels.to(device)).topk(5, dim=1).indices.eq(labels.to(device)[:, None])
            counts[0] += matches[:, 0].sum()
            counts[1] += matches.any(dim=1).sum()
            images += len(labels)
    top1, top5 = counts.tolist()
    print(json.dumps({"images": images, "top1": 100 * top1 / images, "top5": 100 * top5 / images}))


if __name__ == "__main__":
    main()
