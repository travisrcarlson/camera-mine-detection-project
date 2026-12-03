"""The tile classifier: P4's CNN family, written in full in PyTorch.

Each block is two 3 x 3 convolutions with batch normalisation and ReLU, then 2 x 2 max-pooling;
after the blocks, global average pooling, dropout and a linear layer to two logits
(background, mine). Any square input of at least 2 ** len(widths) pixels works.
"""
import torch
from torch import nn


class TileCNN(nn.Module):
    def __init__(self, in_channels: int = 3, widths=(32, 64, 128, 256), dropout: float = 0.3):
        super().__init__()
        self.config = {"in_channels": int(in_channels), "widths": [int(w) for w in widths], "dropout": float(dropout)}
        layers, c = [], in_channels
        for w in widths:
            layers += [nn.Conv2d(c, w, 3, padding=1, bias=False), nn.BatchNorm2d(w), nn.ReLU(inplace=True),
                       nn.Conv2d(w, w, 3, padding=1, bias=False), nn.BatchNorm2d(w), nn.ReLU(inplace=True),
                       nn.MaxPool2d(2)]
            c = w
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(dropout), nn.Linear(c, 2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))
