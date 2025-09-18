# Contrastive learning + zero-day detection
"""ThreatClassifier

Builds a siamese-style contrastive detector to compute a threat score for an
incoming embedding relative to benign anchors. This file contains a simple
simulation-friendly ContrastiveTrainer orchestrator and a wrapper
ThreatClassifier class for inference.

This implementation uses PyTorch but keeps the model small to aid testing.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import numpy as np
from typing import Tuple, Optional

from models.siamese_net import SimpleSiamese
from utils.data_loader import SyntheticContrastiveDataset


class ThreatClassifier:
    """High-level class that fits a siamese/contrastive model and returns
    a normalized threat score in [0,1].
    """

    def __init__(self, embedding_dim: int = 128, device: Optional[str] = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = SimpleSiamese(embedding_dim).to(self.device)
        self.threshold = 0.6

    def fit(self, dataset: SyntheticContrastiveDataset, lr: float = 1e-3, epochs: int = 6, batch_size: int = 64) -> None:
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        opt = torch.optim.Adam(self.model.parameters(), lr=lr)
        for epoch in range(epochs):
            self.model.train()
            total_loss = 0.0
            for (x1, x2), label in loader:
                x1 = x1.to(self.device).float()
                x2 = x2.to(self.device).float()
                label = label.to(self.device).float()
                opt.zero_grad()
                out1, out2 = self.model(x1), self.model(x2)
                # contrastive loss (simplified)
                sim = F.cosine_similarity(out1, out2)
                # we want sim high if label==1 (same/benign), low if label==0
                loss = F.mse_loss(sim, label)
                loss.backward()
                opt.step()
                total_loss += loss.item()
            print(f"Epoch {epoch+1}/{epochs} loss={total_loss/len(loader):.4f}")

    def threat_score(self, anchor: np.ndarray, probe: np.ndarray) -> float:
        """Compute a threat score for probe relative to anchor(s).

        We'll compute cosine similarity in embedding space produced by siamese
        model, then map similarity -> threat: low similarity -> high threat.
        """
        self.model.eval()
        with torch.no_grad():
            a = torch.from_numpy(anchor).unsqueeze(0).to(self.device).float()
            p = torch.from_numpy(probe).unsqueeze(0).to(self.device).float()
            out_a, out_p = self.model(a), self.model(p)
            sim = F.cosine_similarity(out_a, out_p).item()
        sim_norm = (sim + 1.0) / 2.0
        threat = 1.0 - sim_norm
        return float(threat)


if __name__ == "__main__":
    # quick sanity demo
    ds = SyntheticContrastiveDataset(n_anchors=200, embedding_dim=32)
    tc = ThreatClassifier(embedding_dim=32)
    tc.fit(ds, epochs=3, batch_size=32)
    a, p = ds.get_anchor_probe_pair()
    print("threat:", tc.threat_score(a, p))