"""Final evaluation on the official GTSRB test set, with the best-validation checkpoint. Run once.

Run: python -m src.evaluate
"""
from __future__ import annotations

import csv
import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.classes import CLASSES
from src.data import ROOT, load_cache
from src.model import TrafficSignNet
from src.train import SignSet, transforms

FIG = ROOT / "results" / "figures"


def predict(model, x, y, tf, dev, batch=512):
    dl = torch.utils.data.DataLoader(SignSet(x, y, tf), batch_size=batch)
    probs = []
    model.eval()
    with torch.no_grad():
        for xb, _ in dl:
            probs.append(torch.softmax(model(xb.to(dev)), 1).cpu())
    return torch.cat(probs).numpy()


def confusion(y, p, n=43):
    m = np.zeros((n, n), np.int64)
    np.add.at(m, (y, p), 1)
    return m


def plot_history():
    rows = list(csv.DictReader(open(ROOT / "results" / "history.csv")))
    ep = [int(r["epoch"]) for r in rows]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    for key, a, title in [("loss", ax[0], "Loss"), ("acc", ax[1], "Accuracy")]:
        a.plot(ep, [float(r[f"train_{key}"]) for r in rows], label="Train", lw=2)
        a.plot(ep, [float(r[f"val_{key}"]) for r in rows], label="Validation", lw=2)
        a.set_title(f"{title} per epoch")
        a.set_xlabel("Epoch")
        a.grid(alpha=.3)
        a.legend()
    best = json.loads((ROOT / "results" / "train_summary.json").read_text())["best_epoch"]
    for a in ax:
        a.axvline(best, color="gray", ls="--", lw=1)
    ax[1].set_ylim(0.8, 1.0)
    fig.tight_layout()
    fig.savefig(FIG / "learning_curves.png", dpi=150)
    plt.close(fig)


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cpu")
    ckpt = torch.load(ROOT / "models" / "best.pt", map_location=dev)
    model = TrafficSignNet()
    model.load_state_dict(ckpt["state_dict"])
    _, tf_eval = transforms(ckpt["mean"], ckpt["std"])
    d = load_cache()
    x, y = d["x_test"], d["y_test"]

    probs = predict(model, x, y, tf_eval, dev)
    pred = probs.argmax(1)
    top3 = (np.argsort(-probs, 1)[:, :3] == y[:, None]).any(1).mean()
    cm = confusion(y, pred)
    tp = np.diag(cm).astype(float)
    recall = tp / cm.sum(1)
    precision = np.divide(tp, cm.sum(0), out=np.zeros(43), where=cm.sum(0) > 0)
    f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros(43), where=(precision + recall) > 0)

    # speed: batch-1 CPU inference
    model.eval()
    one = tf_eval(torch.from_numpy(x[:1]).permute(0, 3, 1, 2))
    with torch.no_grad():
        for _ in range(20):
            model(one)
        t0 = time.perf_counter()
        for _ in range(200):
            model(one)
    ms = (time.perf_counter() - t0) / 200 * 1000

    off = cm.copy()
    np.fill_diagonal(off, 0)
    pairs = [(int(i), int(j), int(off[i, j])) for i, j in zip(*np.unravel_index(np.argsort(-off, None)[:8], off.shape)) if off[i, j] > 0]
    metrics = dict(
        test_images=int(len(y)), test_accuracy=round(float((pred == y).mean()), 5),
        test_errors=int((pred != y).sum()), macro_f1=round(float(f1.mean()), 5), top3_accuracy=round(float(top3), 5),
        cpu_ms_per_image=round(ms, 2), checkpoint_epoch=int(ckpt["epoch"]),
        worst_classes=[dict(id=int(c), name=CLASSES[c], recall=round(float(recall[c]), 4)) for c in np.argsort(recall)[:5]],
        top_confusions=[dict(true=CLASSES[i], predicted=CLASSES[j], count=n) for i, j, n in pairs],
    )
    (ROOT / "results" / "metrics.json").write_text(json.dumps(metrics, indent=2))
    with open(ROOT / "results" / "per_class.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["class_id", "name", "test_images", "precision", "recall", "f1"])
        for c in range(43):
            w.writerow([c, CLASSES[c], int(cm[c].sum()), round(precision[c], 4), round(recall[c], 4), round(f1[c], 4)])

    plot_history()

    fig, ax = plt.subplots(figsize=(11, 10))
    norm = cm / cm.sum(1, keepdims=True)
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(43))
    ax.set_yticks(range(43))
    ax.set_xticklabels(range(43), fontsize=6)
    ax.set_yticklabels([f"{i} {n}" for i, n in enumerate(CLASSES)], fontsize=6)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title(f"Confusion matrix, GTSRB test set (accuracy {metrics['test_accuracy']:.2%})")
    fig.colorbar(im, fraction=.04)
    fig.tight_layout()
    fig.savefig(FIG / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(13, 4.5))
    ax.bar(range(43), recall * 100, color=["#FF5B2E" if r < .97 else "#0F3D2E" for r in recall])
    ax.set_ylim(min(80, recall.min() * 100 - 2), 100.5)
    ax.set_xticks(range(43))
    ax.set_xticklabels(range(43), fontsize=7)
    ax.set_xlabel("Class id")
    ax.set_ylabel("Test accuracy (%)")
    ax.set_title("Per-class accuracy on the test set (orange: below 97%)")
    ax.grid(axis="y", alpha=.3)
    fig.tight_layout()
    fig.savefig(FIG / "per_class_accuracy.png", dpi=150)
    plt.close(fig)

    wrong = np.where(pred != y)[0][:24]
    if len(wrong):
        cols = 8
        rows = int(np.ceil(len(wrong) / cols))
        fig, axs = plt.subplots(rows, cols, figsize=(cols * 1.9, rows * 2.3))
        for a in np.atleast_1d(axs).ravel():
            a.axis("off")
        for a, i in zip(np.atleast_1d(axs).ravel(), wrong):
            a.imshow(x[i])
            a.set_title(f"true: {CLASSES[y[i]]}\npred: {CLASSES[pred[i]]}", fontsize=6)
        fig.suptitle("Test images the model got wrong (first 24)")
        fig.tight_layout()
        fig.savefig(FIG / "mistakes.png", dpi=150)
        plt.close(fig)

    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
