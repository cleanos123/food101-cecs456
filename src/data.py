"""Datasets and transforms. Every model uses the same split files and pipeline."""
import csv
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

from .classes import CLASSES

REPO = Path(__file__).resolve().parent.parent
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class Food20(Dataset):
    """Reads splits/<split>.csv and loads images from <data_dir>/<split>/<relpath>."""

    def __init__(self, data_dir, split, transform=None):
        self.root = Path(data_dir) / split
        with open(REPO / "splits" / f"{split}.csv") as f:
            rows = list(csv.DictReader(f))
        self.relpaths = [r["relpath"] for r in rows]
        self.targets = [int(r["label_idx"]) for r in rows]
        self.transform = transform
        self.classes = CLASSES

    def __len__(self):
        return len(self.relpaths)

    def __getitem__(self, i):
        with Image.open(self.root / self.relpaths[i]) as im:
            img = im.convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, self.targets[i]


def build_transforms(img_size=224, aug="strong"):
    """Train-time augmentation and deterministic eval transform.

    standard: random resized crop + horizontal flip + mild color jitter
    strong:   standard + TrivialAugmentWide + random erasing (default; helps the
              from-scratch CNN, which overfits 600 images/class quickly)
    none:     resize + center crop only (for ablations)
    """
    norm = T.Normalize(IMAGENET_MEAN, IMAGENET_STD)
    eval_tf = T.Compose([T.Resize(int(img_size * 1.143)), T.CenterCrop(img_size), T.ToTensor(), norm])
    if aug == "none":
        return eval_tf, eval_tf
    train = [T.RandomResizedCrop(img_size, scale=(0.35, 1.0)), T.RandomHorizontalFlip()]
    if aug == "strong":
        train.append(T.TrivialAugmentWide())
    else:
        train.append(T.ColorJitter(0.2, 0.2, 0.2))
    train += [T.ToTensor(), norm]
    if aug == "strong":
        train.append(T.RandomErasing(p=0.25, value="random"))
    return T.Compose(train), eval_tf


def build_loaders(data_dir, img_size, aug, batch_size, workers, seed):
    train_tf, eval_tf = build_transforms(img_size, aug)
    sets = {
        "train": Food20(data_dir, "train", train_tf),
        "val": Food20(data_dir, "val", eval_tf),
        "test": Food20(data_dir, "test", eval_tf),
    }
    g = torch.Generator().manual_seed(seed)
    common = dict(batch_size=batch_size, num_workers=workers, pin_memory=torch.cuda.is_available(),
                  persistent_workers=workers > 0)
    loaders = {
        "train": DataLoader(sets["train"], shuffle=True, drop_last=True, generator=g, **common),
        "val": DataLoader(sets["val"], shuffle=False, **common),
        "test": DataLoader(sets["test"], shuffle=False, **common),
    }
    return sets, loaders
