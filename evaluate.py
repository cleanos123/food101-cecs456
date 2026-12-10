"""Evaluate a trained run on the held-out test set.

  python evaluate.py --run runs/scratch
  python evaluate.py --run runs/resnet50

Writes to runs/<name>/eval/:
  metrics.json            accuracy, macro-F1, macro precision/recall, top-5, loss, speed
  per_class.csv           precision / recall / F1 / support per class
  confusion_matrix.csv    raw counts (rows = true class, columns = predicted)
  confusion_matrix.png    row-normalised confusion matrix
  top_confusions.csv      most frequent (true -> predicted) mistakes
  predictions.csv         every test image with its prediction and confidence
  examples_correct.png    representative correct predictions
  examples_incorrect.png  the most confident mistakes
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support,
                             top_k_accuracy_score)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.classes import CLASSES, pretty  # noqa: E402
from src.data import Food20, build_transforms  # noqa: E402
from src.engine import predict  # noqa: E402
from src.models import build_model, get_device  # noqa: E402
from src.plotting import BAD, GOOD, SEQ, TEXT, apply_style, model_label, plt  # noqa: E402


def plot_confusion(cm, title, path):
    rates = cm / cm.sum(1, keepdims=True).clip(min=1)
    names = [pretty(c) for c in CLASSES]
    fig, ax = plt.subplots(figsize=(9.5, 8.5))
    ax.grid(False)
    im = ax.imshow(rates, cmap=SEQ, vmin=0, vmax=1)
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            if cm[i, j] > 0:
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=6.5,
                        color="#ffffff" if rates[i, j] > 0.5 else TEXT)
    ax.set_xticks(range(len(names)), names, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(len(names)), names, fontsize=8)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title(title, loc="left")
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("Share of the true class (row-normalised)")
    cb.outline.set_visible(False)
    fig.savefig(path)
    plt.close(fig)


def plot_examples(ds, idxs, preds, confs, title, path, ncols=4):
    nrows = max(1, int(np.ceil(len(idxs) / ncols)))
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 2.6, nrows * 3.0))
    axes = np.atleast_1d(axes).ravel()
    for ax in axes:
        ax.axis("off")
    for ax, i in zip(axes, idxs):
        with Image.open(ds.root / ds.relpaths[i]) as im:
            img = im.convert("RGB")
        w, h = img.size
        s = min(w, h)
        ax.imshow(img.crop(((w - s) // 2, (h - s) // 2, (w + s) // 2, (h + s) // 2)))
        t, p = ds.targets[i], int(preds[i])
        ok = t == p
        ax.set_title(f"true: {pretty(CLASSES[t])}\npred: {pretty(CLASSES[p])} ({confs[i]:.0%})",
                     fontsize=8, color=GOOD if ok else BAD)
    fig.suptitle(title, x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="run folder created by train.py")
    ap.add_argument("--data", default=None, help="defaults to the data folder used for training")
    ap.add_argument("--split", default="test", choices=["test", "val"])
    ap.add_argument("--checkpoint", default="best.pt")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-batches", type=int, default=None, help="debug only")
    args = ap.parse_args()

    run = Path(args.run)
    cfg = json.load(open(run / "config.json"))
    out = run / ("eval" if args.split == "test" else "eval_val")
    out.mkdir(exist_ok=True)
    device = get_device()
    apply_style()

    model = build_model(cfg["model"], pretrained=False).to(device)
    ck = torch.load(run / args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(ck["model"])

    _, eval_tf = build_transforms(cfg["img_size"], cfg["aug"])
    ds = Food20(args.data or cfg["data"], args.split, eval_tf)
    loader = torch.utils.data.DataLoader(ds, batch_size=args.batch_size, num_workers=args.workers,
                                         pin_memory=device.type == "cuda")
    logits, y, seconds = predict(model, loader, device, args.max_batches)
    probs = F.softmax(logits, 1).numpy()
    pred, conf = probs.argmax(1), probs.max(1)
    n = len(y)
    labels = list(range(len(CLASSES)))

    p, r, f1, sup = precision_recall_fscore_support(y, pred, labels=labels, zero_division=0)
    metrics = {
        "model": cfg["model"], "split": args.split, "n_images": int(n),
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, labels=labels, average="macro", zero_division=0)),
        "macro_precision": float(p.mean()), "macro_recall": float(r.mean()),
        "top5_accuracy": float(top_k_accuracy_score(y, probs, k=5, labels=labels)),
        "loss": float(F.cross_entropy(logits, torch.from_numpy(y)).item()),
        "ms_per_image": 1000 * seconds / n, "checkpoint_epoch": ck.get("epoch"),
        "params": cfg.get("params"), "train_minutes": cfg.get("train_minutes"),
    }
    json.dump(metrics, open(out / "metrics.json", "w"), indent=2)

    with open(out / "per_class.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["class", "precision", "recall", "f1", "support"])
        for c, a, b, d, s in zip(CLASSES, p, r, f1, sup):
            w.writerow([c, f"{a:.4f}", f"{b:.4f}", f"{d:.4f}", int(s)])

    cm = confusion_matrix(y, pred, labels=labels)
    with open(out / "confusion_matrix.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["true\\pred"] + CLASSES)
        for c, row in zip(CLASSES, cm):
            w.writerow([c] + row.tolist())
    plot_confusion(cm, f"{model_label(cfg['model'])}: {args.split} confusion matrix "
                       f"(accuracy {metrics['accuracy']:.1%}, macro-F1 {metrics['macro_f1']:.3f})",
                   out / "confusion_matrix.png")

    pairs = [(cm[i, j], i, j) for i in labels for j in labels if i != j and cm[i, j] > 0]
    pairs.sort(reverse=True)
    with open(out / "top_confusions.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["true", "predicted", "count", "share_of_true_class"])
        for c, i, j in pairs[:25]:
            w.writerow([CLASSES[i], CLASSES[j], int(c), f"{c / cm[i].sum():.3f}"])

    with open(out / "predictions.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["relpath", "true", "pred", "confidence", "correct"])
        for k in range(n):
            w.writerow([ds.relpaths[k], CLASSES[y[k]], CLASSES[pred[k]], f"{conf[k]:.4f}", int(y[k] == pred[k])])

    # Representative correct predictions: one random correct image from 12 different classes.
    rng = np.random.default_rng(0)
    correct_idx = []
    for c in rng.permutation(len(CLASSES)):
        cand = np.where((y == c) & (pred == c))[0]
        if len(cand):
            correct_idx.append(int(rng.choice(cand)))
        if len(correct_idx) == 12:
            break
    # Most confident mistakes, at most 2 per (true, predicted) pair so one pair can't fill the grid.
    wrong = np.where(pred != y)[0]
    wrong_idx, per_pair = [], {}
    for i in wrong[np.argsort(-conf[wrong])]:
        key = (int(y[i]), int(pred[i]))
        if per_pair.get(key, 0) < 2:
            wrong_idx.append(int(i))
            per_pair[key] = per_pair.get(key, 0) + 1
        if len(wrong_idx) == 12:
            break
    label = model_label(cfg["model"])
    if correct_idx:
        plot_examples(ds, correct_idx, pred, conf, f"{label}: correct predictions", out / "examples_correct.png")
    if wrong_idx:
        plot_examples(ds, wrong_idx, pred, conf, f"{label}: most confident mistakes", out / "examples_incorrect.png")

    print(json.dumps(metrics, indent=2))
    print("Top confusions:")
    for c, i, j in pairs[:8]:
        print(f"  {CLASSES[i]:22s} -> {CLASSES[j]:22s} {int(c)}")
    print(f"Saved evaluation files to {out}/")


if __name__ == "__main__":
    main()
