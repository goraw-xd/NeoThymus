# Data loading utilities
"""Utilities to create synthetic datasets for simulation and tests.

- SyntheticContrastiveDataset: generates anchor/positive/negative pairs
  from gaussian-clustered centers to enable contrastive training.
"""
from __future__ import annotations

import numpy as np
from torch.utils.data import Dataset
import torch
from typing import Tuple


class SyntheticContrastiveDataset(Dataset):
    def __init__(self, n_anchors: int = 500, embedding_dim: int = 128, n_clusters: int = 5, negative_rate: float = 0.5):
        rng = np.random.RandomState(42)
        self.embedding_dim = embedding_dim
        self.n_clusters = n_clusters
        self.cluster_centers = rng.randn(n_clusters, embedding_dim) * 2.0
        self.anchors = []
        for i in range(n_anchors):
            c = rng.randint(0, n_clusters)
            emb = self.cluster_centers[c] + 0.1 * rng.randn(embedding_dim)
            self.anchors.append((emb.astype(float), int(c)))
        self.negative_rate = negative_rate

    def __len__(self):
        return len(self.anchors)

    def __getitem__(self, idx):
        anchor, c = self.anchors[idx]
        # sample a positive (same cluster) or negative (different cluster)
        if np.random.rand() < self.negative_rate:
            # negative sample
            other_c = (c + 1 + np.random.randint(0, self.n_clusters - 1)) % self.n_clusters
            probe = self.cluster_centers[other_c] + 0.1 * np.random.randn(self.embedding_dim)
            label = 0.0
        else:
            # positive sample
            probe = self.cluster_centers[c] + 0.1 * np.random.randn(self.embedding_dim)
            label = 1.0
        return (torch.from_numpy(anchor).float(), torch.from_numpy(probe).float()), torch.tensor(label).float()

    def get_anchor_probe_pair(self) -> Tuple[np.ndarray, np.ndarray]:
        a, c = self.anchors[np.random.randint(0, len(self.anchors))]
        # pick positive probe
        probe = self.cluster_centers[c] + 0.1 * np.random.randn(self.embedding_dim)
        return a, probe


if __name__ == "__main__":
    ds = SyntheticContrastiveDataset(n_anchors=200, embedding_dim=32)
    (x1, x2), label = ds[0]
    print(x1.shape, x2.shape, label)