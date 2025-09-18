# Contrastive trainer implementation
"""Helpers for training siamese/contrastive models. This file focuses on
simplicity: a training loop wrapper and a contrastive dataset are provided
in utils so this file remains compact.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader


def train_siamese(model, dataset, epochs: int = 5, batch_size: int = 64, lr: float = 1e-3, device: str = None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for epoch in range(epochs):
        total_loss = 0.0
        model.train()
        for (x1, x2), label in loader:
            x1 = x1.to(device).float()
            x2 = x2.to(device).float()
            label = label.to(device).float()
            opt.zero_grad()
            o1, o2 = model(x1), model(x2)
            sim = F.cosine_similarity(o1, o2)
            loss = F.mse_loss(sim, label)
            loss.backward()
            opt.step()
            total_loss += loss.item()
        print(f"Epoch {epoch+1}/{epochs} loss={total_loss/len(loader):.4f}")


if __name__ == "__main__":
    print("Use ThreatClassifier or this helper to train models.")