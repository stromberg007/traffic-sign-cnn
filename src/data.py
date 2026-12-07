"""GTSRB download, ROI crop + resize straight from the zips, track-based split, and a compact cache.

Run: python -m src.data
"""
from __future__ import annotations

import csv
import io
import json
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
CACHE = DATA / "gtsrb48.npz"
SIZE = 48
SEED = 42
VAL_FRACTION = 0.15

BASE = "https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370/"
FILES = {
    "train": "GTSRB-Training_fixed.zip",
    "test_images": "GTSRB_Final_Test_Images.zip",
    "test_gt": "GTSRB_Final_Test_GT.zip",
}


def download() -> None:
    DATA.mkdir(exist_ok=True)
    for name in FILES.values():
        dest = DATA / name
        if dest.exists():
            continue
        print(f"downloading {name} ...", flush=True)
        tmp = dest.with_suffix(".part")
        urllib.request.urlretrieve(BASE + name, tmp)
        tmp.rename(dest)
        print(f"  {dest.stat().st_size / 1e6:.0f} MB", flush=True)


def _crop_resize(raw: bytes, box: tuple[int, int, int, int]) -> np.ndarray:
    img = Image.open(io.BytesIO(raw)).convert("RGB")
    x1, y1, x2, y2 = box
    img = img.crop((x1, y1, x2 + 1, y2 + 1)).resize((SIZE, SIZE), Image.BICUBIC)
    return np.asarray(img, dtype=np.uint8)


def _rows(text: str) -> list[dict]:
    return list(csv.DictReader(io.StringIO(text), delimiter=";"))


def _box(r: dict) -> tuple[int, int, int, int]:
    return int(r["Roi.X1"]), int(r["Roi.Y1"]), int(r["Roi.X2"]), int(r["Roi.Y2"])


def load_train() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Images, labels and a global track id for every training image."""
    xs, ys, tracks = [], [], []
    with zipfile.ZipFile(DATA / FILES["train"]) as z:
        names = z.namelist()
        for gt in sorted(n for n in names if n.endswith(".csv") and "/GT-" in n):
            folder = gt.rsplit("/", 1)[0]
            for r in _rows(z.read(gt).decode()):
                label = int(r["ClassId"])
                track = int(r["Filename"].split("_")[0])  # <track>_<frame>.ppm
                xs.append(_crop_resize(z.read(f"{folder}/{r['Filename']}"), _box(r)))
                ys.append(label)
                tracks.append(label * 10_000 + track)  # unique across classes
    return np.stack(xs), np.array(ys, np.int64), np.array(tracks, np.int64)


def load_test() -> tuple[np.ndarray, np.ndarray]:
    with zipfile.ZipFile(DATA / FILES["test_gt"]) as z:
        gt = next(n for n in z.namelist() if n.endswith(".csv"))
        rows = _rows(z.read(gt).decode())
    xs, ys = [], []
    with zipfile.ZipFile(DATA / FILES["test_images"]) as z:
        by_name = {n.rsplit("/", 1)[-1]: n for n in z.namelist() if n.endswith(".ppm")}
        for r in rows:
            xs.append(_crop_resize(z.read(by_name[r["Filename"]]), _box(r)))
            ys.append(int(r["ClassId"]))
    return np.stack(xs), np.array(ys, np.int64)


def split_by_track(y: np.ndarray, tracks: np.ndarray, frac: float = VAL_FRACTION, seed: int = SEED) -> np.ndarray:
    """Boolean mask of validation images: ~frac of each class's tracks, whole tracks only."""
    rng = np.random.default_rng(seed)
    val = np.zeros(len(y), bool)
    for c in np.unique(y):
        ts = np.unique(tracks[y == c])
        rng.shuffle(ts)
        n = max(1, round(len(ts) * frac))
        val |= np.isin(tracks, ts[:n])
    return val


def build_cache() -> None:
    download()
    print("decoding training set ...", flush=True)
    x, y, tracks = load_train()
    val = split_by_track(y, tracks)
    print("decoding test set ...", flush=True)
    xt, yt = load_test()
    np.savez_compressed(
        CACHE,
        x_train=x[~val], y_train=y[~val], t_train=tracks[~val],
        x_val=x[val], y_val=y[val], t_val=tracks[val],
        x_test=xt, y_test=yt,
    )
    counts = {
        "train": int((~val).sum()), "val": int(val.sum()), "test": len(yt),
        "train_tracks": int(len(np.unique(tracks[~val]))), "val_tracks": int(len(np.unique(tracks[val]))),
        "classes": int(len(np.unique(y))),
    }
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "split.json").write_text(json.dumps(counts, indent=2))
    print(json.dumps(counts, indent=2), f"\ncache {CACHE.stat().st_size / 1e6:.0f} MB", flush=True)


def load_cache() -> dict[str, np.ndarray]:
    with np.load(CACHE) as f:
        return {k: f[k] for k in f.files}


if __name__ == "__main__":
    build_cache()
