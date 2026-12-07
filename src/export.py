"""Export the best checkpoint to ONNX (normalisation baked in) and check it matches PyTorch.

The ONNX model takes float32 RGB in [0, 1], shape (N, 3, 48, 48), and returns logits for 43 classes.
Run: python -m src.export
"""
import json

import numpy as np
import onnxruntime as ort
import torch
from torch import nn

from src.data import ROOT, load_cache
from src.model import TrafficSignNet


class WithNorm(nn.Module):
    def __init__(self, net: nn.Module, mean, std):
        super().__init__()
        self.net = net
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1))

    def forward(self, x):
        return self.net((x - self.mean) / self.std)


def main() -> None:
    ckpt = torch.load(ROOT / "models" / "best.pt", map_location="cpu")
    net = TrafficSignNet()
    net.load_state_dict(ckpt["state_dict"])
    model = WithNorm(net, ckpt["mean"], ckpt["std"]).eval()
    out = ROOT / "models" / "traffic_sign.onnx"
    torch.onnx.export(model, torch.zeros(1, 3, 48, 48), out, input_names=["image"], output_names=["logits"],
                      dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}}, opset_version=17, dynamo=False)

    x = load_cache()["x_test"][:256].astype(np.float32).transpose(0, 3, 1, 2) / 255
    with torch.no_grad():
        ref = model(torch.from_numpy(x)).numpy()
    got = ort.InferenceSession(str(out)).run(None, {"image": x})[0]
    diff = float(np.abs(ref - got).max())
    agree = float((ref.argmax(1) == got.argmax(1)).mean())
    report = dict(onnx_bytes=out.stat().st_size, max_abs_diff=diff, argmax_agreement=agree)
    (ROOT / "results" / "export.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    assert diff < 1e-3 and agree == 1.0, "ONNX output does not match PyTorch"


if __name__ == "__main__":
    main()
