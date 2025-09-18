# Connects outputs back to TrustFabric
"""Feedback loop

Connects pipeline outcomes back into TrustFabric and MetaTrainer to
close the learning cycle.
"""
from __future__ import annotations

from typing import Dict, Any
from .trust_fabric import TrustFabric
from .meta_trainer import MetaTrainer


class FeedbackLoop:
    def __init__(self, trust: TrustFabric, meta: MetaTrainer):
        self.trust = trust
        self.meta = meta

    def ingest_outcome(self, entity_id: str, incident: Dict[str, Any]) -> None:
        """Given an incident outcome, update trust and optionally node trust.

        incident should contain keys: {"success": bool, "trust_delta": float}
        """
        success = bool(incident.get("success", False))
        weight = float(incident.get("trust_delta", 1.0))
        # bayesian update on entity
        try:
            self.trust.bayesian_update(entity_id, positive=success, weight=weight)
        except KeyError:
            # unknown entity: register with neutral embedding
            import numpy as np
            emb = np.random.rand(self.trust.embedding_dim)
            self.trust.register_entity(entity_id, emb)
            self.trust.bayesian_update(entity_id, positive=success, weight=weight)
        # optionally update meta node trust if entity_id corresponds to a node
        if entity_id in self.meta.nodes:
            new_trust = self.trust.expected_trust(entity_id)
            self.meta.set_trust(entity_id, new_trust)


if __name__ == "__main__":
    from .trust_fabric import TrustFabric
    import torch.nn as nn

    tf = TrustFabric(embedding_dim=8)
    class Tiny(nn.Module):
        def __init__(self):
            super().__init__()
            self.l = nn.Linear(8, 4)

        def forward(self, x):
            return self.l(x)

    mt = MetaTrainer(Tiny())
    fb = FeedbackLoop(tf, mt)
    tf.register_entity("node-1", __import__("numpy").random.rand(8))
    fb.ingest_outcome("node-1", {"success": True, "trust_delta": 2.0})
    print(tf.get_entities())