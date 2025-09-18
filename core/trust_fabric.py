# Self/Non-Self scoring engine
"""TrustFabric module

Responsibilities:
- Maintain a registry of known entities (agents/processes) with embeddings
- Provide dynamic trust (self vs non-self) scoring
- Update trust via Bayesian updates and time-based decay

This implementation is intentionally simple and reproducible: embeddings
are numpy vectors; a real deployment should replace the embedding
modules with secured, deterministic feature pipelines.
"""

from __future__ import annotations

import time
import threading
from typing import Dict, Any, Optional
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity


class TrustFabric:
    """A lightweight in-memory trust manager.

    Entities are stored with:
      - embedding: np.ndarray
      - stats: alpha/beta (beta distribution) representing trust belief
      - last_seen: timestamp
    """

    def __init__(self, embedding_dim: int = 128, prior_alpha: float = 1.0, prior_beta: float = 1.0, decay_per_day: float = 0.01):
        self.embedding_dim = embedding_dim
        self.entities: Dict[str, Dict[str, Any]] = {}
        self.lock = threading.RLock()
        self.prior_alpha = prior_alpha
        self.prior_beta = prior_beta
        self.decay_per_day = decay_per_day

    # ------------------ Entity management ------------------
    def register_entity(self, entity_id: str, embedding: np.ndarray) -> None:
        """Register a new entity with an embedding."""
        assert embedding.shape[0] == self.embedding_dim
        with self.lock:
            self.entities[entity_id] = {
                "embedding": embedding.astype(float),
                "alpha": float(self.prior_alpha),
                "beta": float(self.prior_beta),
                "last_seen": time.time(),
            }

    def update_embedding(self, entity_id: str, embedding: np.ndarray) -> None:
        with self.lock:
            if entity_id in self.entities:
                self.entities[entity_id]["embedding"] = embedding.astype(float)
                self.entities[entity_id]["last_seen"] = time.time()
            else:
                self.register_entity(entity_id, embedding)

    # ------------------ Trust scoring ------------------
    def score_identity(self, embedding: np.ndarray, top_k: int = 5) -> Dict[str, float]:
        """Return similarity scores to known entities.

        The score returned is cosine similarity in [ -1, 1 ]. We map to [0,1]
        so higher means more similar to a known 'self'.
        """
        with self.lock:
            if not self.entities:
                return {}
            corpus = np.stack([v["embedding"] for v in self.entities.values()])
            keys = list(self.entities.keys())
        sims = cosine_similarity(embedding.reshape(1, -1), corpus).ravel()
        sims_norm = (sims + 1.0) / 2.0
        ix = np.argsort(-sims_norm)[:top_k]
        return {keys[i]: float(sims_norm[i]) for i in ix}

    def expected_trust(self, entity_id: str) -> float:
        with self.lock:
            if entity_id not in self.entities:
                return 0.5
            e = self.entities[entity_id]
            # Beta distribution mean
            return float(e["alpha"] / (e["alpha"] + e["beta"]))

    # ------------------ Bayesian updates ------------------
    def bayesian_update(self, entity_id: str, positive: bool, weight: float = 1.0) -> None:
        """Update the alpha/beta counts for an entity.

        positive=True means evidence of "self"; False means evidence of "non-self".
        """
        with self.lock:
            if entity_id not in self.entities:
                raise KeyError(f"Unknown entity {entity_id}")
            e = self.entities[entity_id]
            if positive:
                e["alpha"] += weight
            else:
                e["beta"] += weight
            e["last_seen"] = time.time()

    # ------------------ Decay / maintenance ------------------
    def decay_trust(self) -> None:
        """Apply a simple decay to alpha/beta to reflect ageing of evidence."""
        with self.lock:
            now = time.time()
            for _id, e in self.entities.items():
                days = (now - e["last_seen"]) / 86400.0
                if days <= 0:
                    continue
                decay = 1 - min(1.0, self.decay_per_day * days)
                e["alpha"] *= decay
                e["beta"] *= decay

    def remove_stale(self, ttl_days: float = 90.0) -> None:
        threshold = time.time() - ttl_days * 86400.0
        with self.lock:
            to_remove = [eid for eid, v in self.entities.items() if v["last_seen"] < threshold]
            for eid in to_remove:
                del self.entities[eid]

    # ------------------ Utilities ------------------
    def get_entities(self) -> Dict[str, Any]:
        with self.lock:
            return {k: {**v} for k, v in self.entities.items()}


if __name__ == "__main__":
    # quick smoke test
    tf = TrustFabric(embedding_dim=8)
    a = np.random.rand(8)
    b = np.random.rand(8)
    tf.register_entity("agent-A", a)
    tf.register_entity("agent-B", b)
    print(tf.score_identity(np.random.rand(8)))