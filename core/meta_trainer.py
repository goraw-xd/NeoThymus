# Federated & continual learning orchestration
"""MetaTrainer

Simulates a simple federated/continual training orchestrator.
- Nodes register with local datasets and produce model updates
- Aggregation uses FedAvg weighted by trust weights

The implementation is intentionally lightweight and safe: it performs
local model updates on simulated data and aggregates by parameter averaging.
"""
from __future__ import annotations

import copy
import torch
from typing import Dict, Any, List


class MetaTrainer:
    def __init__(self, base_model: torch.nn.Module):
        self.global_model = copy.deepcopy(base_model)
        self.nodes: Dict[str, Dict[str, Any]] = {}

    def register_node(self, node_id: str, model: torch.nn.Module, trust_weight: float = 1.0) -> None:
        self.nodes[node_id] = {
            "model": copy.deepcopy(model),
            "trust": float(trust_weight),
        }

    def local_update(self, node_id: str, train_fn, epochs: int = 1) -> None:
        assert node_id in self.nodes
        node = self.nodes[node_id]
        model = node["model"]
        train_fn(model, epochs)
        node["model"] = model

    def aggregate(self) -> None:
        # FedAvg with trust weights (normalized)
        total_trust = sum(n["trust"] for n in self.nodes.values())
        if total_trust == 0:
            return
        global_state = None
        for node in self.nodes.values():
            state = node["model"].state_dict()
            if global_state is None:
                global_state = {k: v.clone().float() * (node["trust"] / total_trust) for k, v in state.items()}
            else:
                for k, v in state.items():
                    global_state[k] += v.clone().float() * (node["trust"] / total_trust)
        self.global_model.load_state_dict({k: v for k, v in global_state.items()})

    def set_trust(self, node_id: str, trust: float) -> None:
        if node_id in self.nodes:
            self.nodes[node_id]["trust"] = float(trust)

    def get_global_model(self) -> torch.nn.Module:
        return self.global_model


if __name__ == "__main__":
    import torch.nn as nn

    class Tiny(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = nn.Linear(8, 4)

        def forward(self, x):
            return self.linear(x)

    mt = MetaTrainer(Tiny())
    n1 = Tiny()
    n2 = Tiny()
    mt.register_node("n1", n1, trust_weight=1.0)
    mt.register_node("n2", n2, trust_weight=2.0)
    # aggregate without updates
    mt.aggregate()
    print("Aggregated")