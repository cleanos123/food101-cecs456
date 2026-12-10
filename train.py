"""Train one model on the 20-class Food-101 subset.

Examples
  python train.py --model scratch                   # from-scratch CNN (40 epochs)
  python train.py --model resnet50                  # transfer learning (15 epochs)
  python train.py --model efficientnet_b0 --out runs/effnet

Outputs in runs/<name>/: best.pt (highest validation macro-F1), last.pt (for
--resume), history.csv (per-epoch curves), config.json (all settings).
"""
import argparse
import csv
import json
import platform
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.data import build_loaders  # noqa: E402
from src.engine import evaluate, seed_everything, train_one_epoch, warmup_cosine  # noqa: E402
from src.models import ALL_MODELS, build_model, count_params, get_device, set_backbone_trainable  # noqa: E402

# Per-model defaults; any of them can be overridden on the command line.
DEFAULTS = {
    "scratch":  dict(epochs=40, lr=2e-3, weight_decay=0.05, warmup_epochs=2, freeze_epochs=0),
    "transfer": dict(epochs=15, lr=1e-3, weight_decay=0.01, warmup_epochs=1, freeze_epochs=2),
}


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=ALL_MODELS)
    ap.add_argument("--data", default="data/food20", help="output folder of prepare_data.py")
    ap.add_argument("--out", default=None, help="run folder (default runs/<model>)")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--lr", type=float, help="peak learning rate (the head's LR for transfer models)")
    ap.add_argument("--backbone-lr-mult", type=float, default=0.1,
                    help="transfer models: backbone LR = lr * this after unfreezing")
    ap.add_argument("--weight-decay", type=float)
    ap.add_argument("--warmup-epochs", type=int)
    ap.add_argument("--freeze-epochs", type=int, help="transfer models: epochs training only the new head")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--aug", default="strong", choices=["strong", "standard", "none"])
    ap.add_argument("--label-smoothing", type=float, default=0.1)
    ap.add_argument("--no-pretrained", action="store_true", help="transfer architecture with random init (ablation)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--deterministic", action="store_true", help="slower, bit-for-bit cuDNN reproducibility")
    ap.add_argument("--resume", action="store_true", help="continue from runs/<name>/last.pt")
    ap.add_argument("--max-batches", type=int, default=None, help="debug: limit batches per epoch")
    args = ap.parse_args()

    d = DEFAULTS["scratch" if args.model == "scratch" else "transfer"]
    for k, v in d.items():
        if getattr(args, k) is None:
            setattr(args, k, v)
    if args.out is None:
        args.out = f"runs/{args.model}"
    return args


def make_optimizer(model, args):
    if args.model == "scratch":
        groups = [{"params": model.parameters(), "lr": args.lr}]
    else:  # discriminative LR: small for pretrained layers, larger for the new head
        groups = [
            {"params": model.backbone.parameters(), "lr": args.lr * args.backbone_lr_mult},
            {"params": model.head.parameters(), "lr": args.lr},
        ]
    return torch.optim.AdamW(groups, weight_decay=args.weight_decay)


def main():
    args = parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    seed_everything(args.seed, args.deterministic)
    device = get_device()

    _, loaders = build_loaders(args.data, args.img_size, args.aug, args.batch_size, args.workers, args.seed)
    model = build_model(args.model, pretrained=not args.no_pretrained).to(device)
    optimizer = make_optimizer(model, args)
    steps_per_epoch = len(loaders["train"]) if not args.max_batches else min(args.max_batches, len(loaders["train"]))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, warmup_cosine(args.epochs * steps_per_epoch, args.warmup_epochs * steps_per_epoch))
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")

    start_epoch, best_f1, history, train_seconds = 1, -1.0, [], 0.0
    if args.resume and (out / "last.pt").exists():
        ck = torch.load(out / "last.pt", map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        scaler.load_state_dict(ck["scaler"])
        start_epoch, best_f1, history, train_seconds = ck["epoch"] + 1, ck["best_f1"], ck["history"], ck["train_seconds"]
        print(f"Resumed from epoch {ck['epoch']}")

    n_params = count_params(model)
    print(f"Model: {args.model} | params: {n_params/1e6:.2f}M | device: {device} | "
          f"train batches/epoch: {steps_per_epoch}")

    config = {**vars(args), "device": str(device), "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
              "torch": torch.__version__, "python": platform.python_version(), "params": n_params,
              "train_size": len(loaders["train"].dataset), "val_size": len(loaders["val"].dataset),
              "test_size": len(loaders["test"].dataset)}

    for epoch in range(start_epoch, args.epochs + 1):
        frozen = args.model != "scratch" and epoch <= args.freeze_epochs
        set_backbone_trainable(model, not frozen) if args.model != "scratch" else None
        t0 = time.time()
        tr_loss, tr_acc = train_one_epoch(model, loaders["train"], optimizer, scheduler, scaler, device,
                                          args.label_smoothing, freeze_backbone=frozen, max_batches=args.max_batches)
        val = evaluate(model, loaders["val"], device, args.max_batches)
        dt = time.time() - t0
        train_seconds += dt
        row = {"epoch": epoch, "train_loss": tr_loss, "train_acc": tr_acc, "val_loss": val["loss"],
               "val_acc": val["acc"], "val_macro_f1": val["macro_f1"],
               "lr": optimizer.param_groups[-1]["lr"], "frozen": int(frozen), "seconds": dt}
        history.append(row)
        is_best = val["macro_f1"] > best_f1
        if is_best:
            best_f1 = val["macro_f1"]
            torch.save({"model": model.state_dict(), "epoch": epoch, "val": val}, out / "best.pt")
        print(f"ep {epoch:3d}/{args.epochs} {'[frozen] ' if frozen else ''}"
              f"train loss {tr_loss:.3f} acc {tr_acc:.3f} | val loss {val['loss']:.3f} "
              f"acc {val['acc']:.3f} F1 {val['macro_f1']:.3f} | {dt:.0f}s{' *' if is_best else ''}", flush=True)

        with open(out / "history.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            w.writeheader()
            w.writerows(history)
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(), "epoch": epoch,
                    "best_f1": best_f1, "history": history, "train_seconds": train_seconds}, out / "last.pt")

    best = max(history, key=lambda r: r["val_macro_f1"])
    config.update({"best_epoch": best["epoch"], "best_val_macro_f1": best["val_macro_f1"],
                   "best_val_acc": best["val_acc"], "train_minutes": round(train_seconds / 60, 2)})
    with open(out / "config.json", "w") as f:
        json.dump(config, f, indent=2)
    print(f"Done. Best val macro-F1 {best['val_macro_f1']:.4f} at epoch {best['epoch']}. "
          f"Training time {train_seconds/60:.1f} min. Saved to {out}/")


if __name__ == "__main__":
    main()
