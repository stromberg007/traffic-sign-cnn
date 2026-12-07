"""Train TrafficSignNet on the train split, select the epoch on the validation split.

The test split is never touched here. Run: python -m src.train [--epochs 40]
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2 as T

from src.data import ROOT, load_cache
from src.model import TrafficSignNet, n_params

SEED = 42


def seed_everything(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class SignSet(Dataset):
    def __init__(self, x: np.ndarray, y: np.ndarray, tf):
        self.x = torch.from_numpy(x).permute(0, 3, 1, 2)  # N,3,48,48 uint8
        self.y = torch.from_numpy(y)
        self.tf = tf

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, i):
        return self.tf(self.x[i]), self.y[i]


def transforms(mean: list[float], std: list[float]):
    norm = [T.ToDtype(torch.float32, scale=True), T.Normalize(mean, std)]
    train = T.Compose([
        # no flips: mirroring changes a sign's meaning (turn left vs turn right)
        T.RandomAffine(degrees=12, translate=(0.1, 0.1), scale=(0.9, 1.1), shear=6),
        T.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.3),
        T.RandomApply([T.GaussianBlur(3, sigma=(0.1, 1.0))], p=0.2),
        *norm,
    ])
    return train, T.Compose(norm)


def run_epoch(model, loader, loss_fn, dev, opt=None, sched=None):
    train = opt is not None
    model.train(train)
    total, correct, loss_sum = 0, 0, 0.0
    with torch.set_grad_enabled(train):
        for xb, yb in loader:
            xb, yb = xb.to(dev), yb.to(dev)
            out = model(xb)
            loss = loss_fn(out, yb)
            if train:
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                sched.step()
            loss_sum += loss.item() * len(yb)
            correct += (out.argmax(1) == yb).sum().item()
            total += len(yb)
    return loss_sum / total, correct / total


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--patience", type=int, default=8)
    args = ap.parse_args()

    seed_everything()
    dev = device()
    d = load_cache()
    mean = (d["x_train"].reshape(-1, 3).mean(0) / 255).tolist()
    std = (d["x_train"].reshape(-1, 3).std(0) / 255).tolist()
    tf_train, tf_eval = transforms(mean, std)
    g = torch.Generator().manual_seed(SEED)
    train_dl = DataLoader(SignSet(d["x_train"], d["y_train"], tf_train), batch_size=args.batch, shuffle=True, generator=g)
    val_dl = DataLoader(SignSet(d["x_val"], d["y_val"], tf_eval), batch_size=512)

    model = TrafficSignNet().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, epochs=args.epochs, steps_per_epoch=len(train_dl))
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)

    models_dir, results = ROOT / "models", ROOT / "results"
    models_dir.mkdir(exist_ok=True)
    results.mkdir(exist_ok=True)
    print(f"device {dev} | params {n_params(model):,} | train {len(train_dl.dataset)} | val {len(val_dl.dataset)}", flush=True)

    history, best_loss, best_epoch, bad = [], float("inf"), 0, 0
    start = time.time()
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        tr_loss, tr_acc = run_epoch(model, train_dl, loss_fn, dev, opt, sched)
        va_loss, va_acc = run_epoch(model, val_dl, loss_fn, dev)
        row = dict(epoch=epoch, train_loss=round(tr_loss, 5), train_acc=round(tr_acc, 5),
                   val_loss=round(va_loss, 5), val_acc=round(va_acc, 5), lr=round(sched.get_last_lr()[0], 6),
                   seconds=round(time.time() - t0, 1))
        history.append(row)
        mark = ""
        if va_loss < best_loss:
            best_loss, best_epoch, bad = va_loss, epoch, 0
            torch.save({"state_dict": model.state_dict(), "mean": mean, "std": std, "epoch": epoch}, models_dir / "best.pt")
            mark = "  * best"
        elif epoch > 0.3 * args.epochs:
            # OneCycle peaks at 30% of the run; noisy high-LR epochs before that don't count against patience
            bad += 1
        print(f"epoch {epoch:2d}/{args.epochs}  train loss {tr_loss:.4f} acc {tr_acc:.4f} | "
              f"val loss {va_loss:.4f} acc {va_acc:.4f} | {row['seconds']}s{mark}", flush=True)
        with open(results / "history.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            w.writeheader()
            w.writerows(history)
        if bad >= args.patience:
            print(f"early stop: no validation improvement for {args.patience} epochs", flush=True)
            break

    best = history[best_epoch - 1]
    summary = dict(epochs_run=len(history), epochs_max=args.epochs, best_epoch=best_epoch,
                   best_val_loss=best["val_loss"], best_val_acc=best["val_acc"],
                   train_minutes=round((time.time() - start) / 60, 1), device=str(dev),
                   params=n_params(model), batch=args.batch, lr=args.lr)
    (results / "train_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
