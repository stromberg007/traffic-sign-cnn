import json
from pathlib import Path

import numpy as np
import pytest
import torch

from src.classes import CLASSES
from src.data import CACHE, split_by_track
from src.model import TrafficSignNet

ROOT = Path(__file__).resolve().parent.parent


def test_model_output_shape():
    out = TrafficSignNet()(torch.zeros(4, 3, 48, 48))
    assert out.shape == (4, 43)


def test_class_names():
    assert len(CLASSES) == 43 and len(set(CLASSES)) == 43


def test_split_keeps_whole_tracks_together():
    y = np.repeat(np.arange(3), 300)
    tracks = y * 10_000 + np.tile(np.repeat(np.arange(10), 30), 3)
    val = split_by_track(y, tracks, frac=0.2)
    assert not set(tracks[val]) & set(tracks[~val])
    for c in range(3):
        assert val[y == c].any() and (~val[y == c]).any()


@pytest.mark.skipif(not CACHE.exists(), reason="dataset cache not built")
def test_cached_splits_are_disjoint_and_complete():
    with np.load(CACHE) as d:
        assert not set(d["t_train"]) & set(d["t_val"]), "a track is in both train and validation"
        for k in ("y_train", "y_val", "y_test"):
            assert set(np.unique(d[k])) == set(range(43)), f"{k} is missing classes"
        assert len(d["y_test"]) == 12630
        assert d["x_train"].shape[1:] == (48, 48, 3)


@pytest.mark.skipif(not (ROOT / "results" / "export.json").exists(), reason="model not exported")
def test_onnx_matches_pytorch():
    r = json.loads((ROOT / "results" / "export.json").read_text())
    assert r["max_abs_diff"] < 1e-3 and r["argmax_agreement"] == 1.0
