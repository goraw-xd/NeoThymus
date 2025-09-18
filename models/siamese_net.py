# Siamese network architecture
"""Simple Siamese-style encoder used by ThreatClassifier.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class SimpleSiamese(nn.Module):
    def __init__(self, input_dim: int = 128, hidden: int = 64, out_dim: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, out_dim),
            nn.ReLU(),
        )

    def forward(self, x):
        return self.net(x)


if __name__ == "__main__":
    import torch
    m = SimpleSiamese(16, 8, 4)
    print(m(torch.randn(2, 16)).shape)