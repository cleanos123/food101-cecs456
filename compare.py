"""Compare evaluated runs side by side (run evaluate.py on each run first).

  python compare.py --runs runs/scratch runs/resnet50

Writes to results/:
  comparison.md / .csv     test metrics, size, training time, best epoch
  learning_curves.png      train/val loss and accuracy per epoch for every run
  per_class_f1.png         per-class test F1 for every run
  similar_groups.md / .csv within-group confusion for visually similar dishes
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from matplotlib.ticker import MaxNLocator

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.classes import CLASSES, SIMILAR_GROUPS, pretty  # noqa: E402
from src.plotting import apply_style, model_color, model_label, plt  # noqa: E402


def load_run(path):
    run = Path(path)
    cfg = json.load(open(run / "config.json"))
    with open(run / "history.csv") as f:
        hist = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(f)]
    metrics = json.load(open(run / "eval" / "metrics.json"))
    with open(run / "eval" / "per_class.csv") as f:
        per_class = {r["class"]: float(r["f1"]) for r in csv.DictReader(f)}
    with open(run / "eval" / "confusion_matrix.csv") as f:
        rows = list(csv.reader(f))[1:]
    cm = np.array([[int(x) for x in r[1:]] for r in rows])
    return {"name": cfg["model"], "dir": run, "cfg": cfg, "hist": hist, "metrics": metrics,
            "per_class": per_class, "cm": cm}


def learning_curves(runs, path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for i, r in enumerate(runs):
        ep = [h["epoch"] for h in r["hist"]]
        c, lab = model_color(r["name"], i), model_label(r["name"])
        for ax, key in zip(axes, ("loss", "acc")):
            ax.plot(ep, [h[f"train_{key}"] for h in r["hist"]], color=c, ls="--", lw=1.5, label=f"{lab}, train")
            ax.plot(ep, [h[f"val_{key}"] for h in r["hist"]], color=c, lw=2, label=f"{lab}, validation")
        best = r["cfg"].get("best_epoch")
        if best:
            axes[1].plot([best], [r["hist"][int(best) - 1]["val_acc"]], "o", ms=8, color=c,
                         markeredgecolor="#ffffff", markeredgewidth=2, zorder=5)
    axes[0].set_title("Loss per epoch", loc="left")
    axes[0].set_ylabel("Cross-entropy loss")
    axes[1].set_title("Accuracy per epoch (dot = selected checkpoint)", loc="left")
    axes[1].set_ylabel("Accuracy")
    for ax in axes:
        ax.set_xlabel("Epoch")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    axes[1].legend(loc="lower right", fontsize=8)
    fig.text(0.01, -0.04, "Train curves use augmented images and label smoothing, so train loss is not "
             "directly comparable to validation loss.", fontsize=8, color="#52514e")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def per_class_plot(runs, path):
    order = sorted(CLASSES, key=lambda c: runs[0]["per_class"][c])
    y = np.arange(len(order))
    h = 0.8 / len(runs)
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.grid(axis="y", visible=False)
    for i, r in enumerate(runs):
        ax.barh(y + (i - (len(runs) - 1) / 2) * h, [r["per_class"][c] for c in order], height=h * 0.9,
                color=model_color(r["name"], i), label=model_label(r["name"]))
    ax.set_yticks(y, [pretty(c) for c in order])
    ax.set_xlim(0, 1)
    ax.set_xlabel("Test F1 score")
    ax.set_title(f"Per-class test F1 (sorted by {model_label(runs[0]['name'])})", loc="left")
    ax.legend(loc="lower right")
    fig.savefig(path)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(exist_ok=True)
    apply_style()
    runs = [load_run(r) for r in args.runs]

    cols = ["Model", "Params (M)", "Epochs", "Best epoch", "Train time (min)", "Test accuracy",
            "Test macro-F1", "Top-5 accuracy", "Inference (ms/img)"]
    rows = []
    for r in runs:
        m, c = r["metrics"], r["cfg"]
        rows.append([model_label(r["name"]), f"{c['params']/1e6:.2f}", c["epochs"], c.get("best_epoch"),
                     c.get("train_minutes"), f"{m['accuracy']:.4f}", f"{m['macro_f1']:.4f}",
                     f"{m['top5_accuracy']:.4f}", f"{m['ms_per_image']:.2f}"])
    with open(out / "comparison.csv", "w", newline="") as f:
        csv.writer(f).writerows([cols] + rows)
    md = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    md += ["| " + " | ".join(str(x) for x in row) + " |" for row in rows]
    (out / "comparison.md").write_text("\n".join(md) + "\n")

    # Within-group confusion: of the test images in a similar group, what share was
    # predicted as a *different* class from the same group?
    gcols = ["Group", "Classes"] + [f"{model_label(r['name'])}: group accuracy" for r in runs] + \
            [f"{model_label(r['name'])}: within-group confusion" for r in runs]
    grows = []
    for g, members in SIMILAR_GROUPS.items():
        idx = [CLASSES.index(c) for c in members]
        acc, conf = [], []
        for r in runs:
            cm = r["cm"]
            total = cm[idx].sum()
            correct = sum(cm[i, i] for i in idx)
            within = cm[np.ix_(idx, idx)].sum() - correct
            acc.append(f"{correct/total:.3f}")
            conf.append(f"{within/total:.3f}")
        grows.append([g, ", ".join(members)] + acc + conf)
    with open(out / "similar_groups.csv", "w", newline="") as f:
        csv.writer(f).writerows([gcols] + grows)
    md = ["| " + " | ".join(gcols) + " |", "|" + "---|" * len(gcols)]
    md += ["| " + " | ".join(row) + " |" for row in grows]
    (out / "similar_groups.md").write_text("\n".join(md) + "\n")

    learning_curves(runs, out / "learning_curves.png")
    per_class_plot(runs, out / "per_class_f1.png")
    print((out / "comparison.md").read_text())
    print((out / "similar_groups.md").read_text())
    print(f"Saved comparison files to {out}/")


if __name__ == "__main__":
    main()
