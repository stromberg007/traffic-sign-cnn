"""Copy the ONNX model into demo/ and write one random test image per class as a sample.

Run: python -m src.demo_assets
"""
import json
import shutil

import numpy as np
from PIL import Image

from src.classes import CLASSES
from src.data import ROOT, load_cache

DEMO = ROOT / "demo"


def main() -> None:
    (DEMO / "samples").mkdir(parents=True, exist_ok=True)
    shutil.copy(ROOT / "models" / "traffic_sign.onnx", DEMO / "traffic_sign.onnx")
    d = load_cache()
    rng = np.random.default_rng(7)
    samples = []
    for c in range(43):
        i = int(rng.choice(np.where(d["y_test"] == c)[0]))
        name = f"samples/{c:02d}.png"
        Image.fromarray(d["x_test"][i]).save(DEMO / name)
        samples.append({"src": name, "label": c})
    (DEMO / "samples.json").write_text(json.dumps({"classes": CLASSES, "samples": samples}))
    print(f"{len(samples)} samples written")


if __name__ == "__main__":
    main()
