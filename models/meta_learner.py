# Meta learner implementation
"""Simple placeholder for a meta-learner (e.g., MAML-like) for rapid
adaptation. This file contains utilities to do parameter cloning and
fast adaptation steps. Kept intentionally simple and educational.
"""
from __future__ import annotations
import copy
import torch


def clone_model(model: torch.nn.Module) -> torch.nn.Module:
    return copy.deepcopy(model)


def fast_adapt(model: torch.nn.Module, loss_fn, x, y, lr: float = 1e-2):
    # simple one-step gradient update on copied params
    adapted = clone_model(model)
    adapted.train()
    opt = torch.optim.SGD(adapted.parameters(), lr=lr)
    opt.zero_grad()
    out = adapted(x)
    loss = loss_fn(out, y)
    loss.backward()
    opt.step()
    return adapted

