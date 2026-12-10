"""Training / evaluation loops shared by train.py and evaluate.py."""
import math
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score


def seed_everything(seed, deterministic=False):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    else:
        torch.backends.cudnn.benchmark = True


def warmup_cosine(total_steps, warmup_steps, floor=0.01):
    """LR multiplier: linear warm-up, then cosine decay to `floor`."""
    def f(step):
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        t = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * min(1.0, t)))
    return f


def train_one_epoch(model, loader, optimizer, scheduler, scaler, device, label_smoothing,
                    freeze_backbone=False, max_batches=None):
    model.train()
    if freeze_backbone:
        model.backbone.eval()  # keep pretrained BatchNorm statistics fixed while frozen
    use_amp = device.type == "cuda"
    tot_loss, correct, n = 0.0, 0, 0
    for i, (x, y) in enumerate(loader):
        if max_batches and i >= max_batches:
            break
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits = model(x)
            loss = F.cross_entropy(logits, y, label_smoothing=label_smoothing)
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        tot_loss += loss.item() * y.size(0)
        correct += (logits.argmax(1) == y).sum().item()
        n += y.size(0)
    return tot_loss / n, correct / n


@torch.no_grad()
def predict(model, loader, device, max_batches=None):
    """Returns (logits [N,C] float32 cpu tensor, targets [N] numpy, seconds)."""
    model.eval()
    use_amp = device.type == "cuda"
    all_logits, all_y = [], []
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for i, (x, y) in enumerate(loader):
        if max_batches and i >= max_batches:
            break
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            out = model(x.to(device, non_blocking=True))
        all_logits.append(out.float().cpu())
        all_y.append(y)
    if device.type == "cuda":
        torch.cuda.synchronize()
    return torch.cat(all_logits), torch.cat(all_y).numpy(), time.perf_counter() - t0


def evaluate(model, loader, device, max_batches=None):
    logits, y, _ = predict(model, loader, device, max_batches)
    loss = F.cross_entropy(logits, torch.from_numpy(y)).item()  # plain CE (no smoothing) for comparability
    pred = logits.argmax(1).numpy()
    return {
        "loss": loss,
        "acc": float((pred == y).mean()),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
    }
