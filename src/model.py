"""TrafficSignNet: a compact CNN for 48x48 RGB traffic sign crops."""
import torch
from torch import nn


def block(c_in: int, c_out: int, drop: float) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
        nn.Conv2d(c_out, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
        nn.MaxPool2d(2), nn.Dropout(drop),
    )


class TrafficSignNet(nn.Module):
    def __init__(self, n_classes: int = 43):
        super().__init__()
        self.features = nn.Sequential(block(3, 32, 0.1), block(32, 64, 0.2), block(64, 128, 0.3))  # 48 -> 6
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.4), nn.Linear(128, n_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())
