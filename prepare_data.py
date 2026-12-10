"""Build the 20-class Food-101 subset used by every model in this project.

Steps
1. Locate the Food-101 folder (the one containing `images/` and usually `meta/`).
   It can come from Kaggle or from `--download` (torchvision, official ETH source).
2. Keep only the 20 classes in src/classes.py.
3. Test set = the official Food-101 test list (250 images/class, manually cleaned
   by the dataset authors). Train pool = the official train list (750/class).
4. Remove duplicates so no image (or near-identical copy) appears in two splits:
   exact byte duplicates (MD5) and near duplicates (identical 64-bit difference
   hash). Test images always win; a duplicate is removed from the train pool.
5. Stratified split of the train pool into train / val (80/20, fixed seed).
6. Write the split lists to splits/*.csv and resized copies (short side 256 px)
   to data/food20/{train,val,test}/<class>/<id>.jpg, which makes training much
   faster than decoding the original 512 px JPEGs every epoch.

If splits/*.csv already exist (they are committed to the repo), they are reused
so everyone gets exactly the same split. Use --resplit to regenerate them.
"""
import argparse
import csv
import hashlib
import json
import os
import random
import sys
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.classes import CLASSES  # noqa: E402

REPO = Path(__file__).resolve().parent
SPLIT_DIR = REPO / "splits"
SPLITS = ("train", "val", "test")


def find_food101_root(start: Path) -> Path:
    """Return the directory that holds `images/<class>/*.jpg` for our classes."""
    start = start.resolve()
    candidates = [start] + [p for p in start.rglob("images") if p.is_dir()]
    for c in candidates:
        root = c if (c / "images").is_dir() else c.parent
        if all((root / "images" / cls).is_dir() for cls in CLASSES):
            return root
    raise FileNotFoundError(
        f"Could not find a Food-101 'images/' folder with all 20 classes under {start}. "
        "Pass --food101-root pointing at the unzipped dataset, or use --download."
    )


def read_official_lists(root: Path):
    """Official train/test lists, or None if this copy has no meta/ folder."""
    meta = root / "meta"
    if not (meta / "train.txt").exists() or not (meta / "test.txt").exists():
        return None
    out = {}
    for name in ("train", "test"):
        with open(meta / f"{name}.txt") as f:
            ids = [line.strip() for line in f if line.strip()]
        out[name] = [i + ".jpg" for i in ids if i.split("/")[0] in CLASSES]
    return out


def fallback_lists(root: Path, seed: int):
    """No meta/ folder: hold out 250 images per class as test (seeded)."""
    rng = random.Random(seed)
    lists = {"train": [], "test": []}
    for cls in CLASSES:
        files = sorted(f.name for f in (root / "images" / cls).glob("*.jpg"))
        rng.shuffle(files)
        n_test = min(250, len(files) // 4)
        lists["test"] += [f"{cls}/{f}" for f in files[:n_test]]
        lists["train"] += [f"{cls}/{f}" for f in files[n_test:]]
    return lists


def _hashes(path: str):
    data = open(path, "rb").read()
    md5 = hashlib.md5(data).hexdigest()
    try:
        with Image.open(path) as im:
            g = np.asarray(im.convert("L").resize((9, 8), Image.BILINEAR), dtype=np.int16)
        bits = 0
        for v in (g[:, 1:] > g[:, :-1]).ravel():
            bits = (bits << 1) | int(v)
        dhash = f"{bits:016x}"
    except Exception:
        dhash = None  # unreadable image, dropped later
    return md5, dhash


def deduplicate(root: Path, train_pool, test, workers):
    """Drop train-pool images that duplicate a test image or each other."""
    paths = [str(root / "images" / r) for r in train_pool + test]
    with Pool(workers) as pool:
        hashes = pool.map(_hashes, paths, chunksize=64)
    h_train = hashes[: len(train_pool)]
    h_test = hashes[len(train_pool):]

    test_keys = set()
    for md5, dh in h_test:
        test_keys.add(("md5", md5))
        if dh:
            test_keys.add(("dh", dh))

    kept, removed, seen = [], [], set()
    for rel, (md5, dh) in zip(train_pool, h_train):
        keys = {("md5", md5)} | ({("dh", dh)} if dh else set())
        if dh is None:
            removed.append((rel, "unreadable"))
        elif keys & test_keys:
            removed.append((rel, "duplicate_of_test"))
        elif keys & seen:
            removed.append((rel, "duplicate_within_train"))
        else:
            kept.append(rel)
            seen |= keys
    return kept, removed


def stratified_split(items, val_frac, seed):
    by_cls = defaultdict(list)
    for rel in items:
        by_cls[rel.split("/")[0]].append(rel)
    rng = random.Random(seed)
    train, val = [], []
    for cls in CLASSES:
        files = sorted(by_cls[cls])
        rng.shuffle(files)
        n_val = round(len(files) * val_frac)
        val += files[:n_val]
        train += files[n_val:]
    return sorted(train), sorted(val)


def write_split_csv(name, rels):
    SPLIT_DIR.mkdir(exist_ok=True)
    with open(SPLIT_DIR / f"{name}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["relpath", "label", "label_idx"])
        for rel in rels:
            cls = rel.split("/")[0]
            w.writerow([rel, cls, CLASSES.index(cls)])


def read_split_csv(name):
    with open(SPLIT_DIR / f"{name}.csv") as f:
        return [row["relpath"] for row in csv.DictReader(f)]


def _resize_one(args):
    src, dst, size = args
    if os.path.exists(dst):
        return
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    with Image.open(src) as im:
        im = im.convert("RGB")
        w, h = im.size
        s = size / min(w, h)
        if s < 1:
            im = im.resize((round(w * s), round(h * s)), Image.BICUBIC)
        im.save(dst, quality=95)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--food101-root", default="data/raw", help="folder containing the unzipped Food-101 dataset")
    ap.add_argument("--download", action="store_true", help="download Food-101 (~5 GB) with torchvision into --food101-root")
    ap.add_argument("--out", default="data/food20", help="where the resized 20-class subset is written")
    ap.add_argument("--size", type=int, default=256, help="short side of the resized images")
    ap.add_argument("--val-frac", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--resplit", action="store_true", help="regenerate splits/*.csv instead of reusing them")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 2)
    args = ap.parse_args()

    raw = Path(args.food101_root)
    if args.download:
        from torchvision.datasets import Food101
        raw.mkdir(parents=True, exist_ok=True)
        Food101(root=str(raw), split="train", download=True)
    root = find_food101_root(raw)
    print(f"Food-101 found at: {root}")

    if all((SPLIT_DIR / f"{s}.csv").exists() for s in SPLITS) and not args.resplit:
        print("Reusing committed splits in splits/*.csv")
        split = {s: read_split_csv(s) for s in SPLITS}
    else:
        lists = read_official_lists(root)
        source = "official meta/train.txt and meta/test.txt"
        if lists is None:
            lists = fallback_lists(root, args.seed)
            source = "no meta/ folder found: seeded 250-per-class test hold-out"
        print(f"Split source: {source}")
        print("Checking for duplicate / near-duplicate images ...")
        kept, removed = deduplicate(root, lists["train"], lists["test"], args.workers)
        train, val = stratified_split(kept, args.val_frac, args.seed)
        split = {"train": train, "val": val, "test": sorted(lists["test"])}
        for s in SPLITS:
            write_split_csv(s, split[s])
        with open(SPLIT_DIR / "removed_duplicates.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["relpath", "reason"])
            w.writerows(removed)
        summary = {
            "split_source": source,
            "seed": args.seed,
            "val_frac": args.val_frac,
            "removed": dict(Counter(r for _, r in removed)),
            "counts": {s: dict(sorted(Counter(r.split("/")[0] for r in split[s]).items())) for s in SPLITS},
            "totals": {s: len(split[s]) for s in SPLITS},
        }
        with open(SPLIT_DIR / "summary.json", "w") as f:
            json.dump(summary, f, indent=2)
        print(f"Removed duplicates: {summary['removed'] or 'none'}")

    jobs = []
    for s in SPLITS:
        for rel in split[s]:
            jobs.append((str(root / "images" / rel), str(Path(args.out) / s / rel), args.size))
    print(f"Writing {len(jobs)} resized images to {args.out} ...")
    with Pool(args.workers) as pool:
        for i, _ in enumerate(pool.imap_unordered(_resize_one, jobs, chunksize=32), 1):
            if i % 2000 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)}")

    print("\nImages per split:")
    print(f"  {'class':24s} {'train':>6s} {'val':>6s} {'test':>6s}")
    counts = {s: Counter(r.split("/")[0] for r in split[s]) for s in SPLITS}
    for cls in CLASSES:
        print(f"  {cls:24s} " + " ".join(f"{counts[s][cls]:6d}" for s in SPLITS))
    print(f"  {'TOTAL':24s} " + " ".join(f"{len(split[s]):6d}" for s in SPLITS))


if __name__ == "__main__":
    main()
