# Fast reactive policies from micro-incidents
"""PolicyReflex

Translates micro-incidents into quick, auditable policies. The module
stores recent incidents and finds k nearest incidents to propose a
policy based on historical outcomes.

Actions are representational: e.g., 'quarantine' is a policy name; no
network action is performed by this module—calls are logged and
expected to be executed by a separate, authorized responder component.
"""
from __future__ import annotations

from typing import List, Dict, Any, Optional
import numpy as np
from sklearn.neighbors import NearestNeighbors
import time


class PolicyReflex:
    def __init__(self, embedding_dim: int = 128, few_shot_k: int = 3):
        self.embedding_dim = embedding_dim
        self.few_shot_k = few_shot_k
        # store incidents as list of dicts {"embedding": np.array, "outcome": {...}, "policy": {...}}
        self.incidents: List[Dict[str, Any]] = []

    def remember_incident(self, embedding: np.ndarray, policy: Dict[str, Any], outcome: Dict[str, Any]) -> None:
        assert embedding.shape[0] == self.embedding_dim
        self.incidents.append({"embedding": embedding.astype(float), "policy": policy, "outcome": outcome, "ts": time.time()})

    def _build_index(self):
        if not self.incidents:
            return None
        X = np.stack([i["embedding"] for i in self.incidents])
        nn = NearestNeighbors(n_neighbors=min(self.few_shot_k, len(self.incidents))).fit(X)
        return nn

    def propose_policy(self, probe_embedding: np.ndarray) -> Dict[str, Any]:
        """Propose a policy by retrieving similar incidents and majority-voting
        on successful outcomes. If no history, return a conservative default.
        """
        if not self.incidents:
            return {"action": "alert", "confidence": 0.25, "explain": "no-history"}
        nn = self._build_index()
        X = np.stack([i["embedding"] for i in self.incidents])
        dists, idxs = nn.kneighbors(probe_embedding.reshape(1, -1))
        chosen = [self.incidents[i] for i in idxs.ravel()]
        # simple heuristic: prefer policies with positive outcomes
        policy_votes: Dict[str, int] = {}
        policy_scores: Dict[str, float] = {}
        for c in chosen:
            pkey = c["policy"].get("action", "alert")
            succ = float(c["outcome"].get("success", 0.0))
            policy_votes[pkey] = policy_votes.get(pkey, 0) + 1
            policy_scores[pkey] = policy_scores.get(pkey, 0.0) + succ
        best = max(policy_votes.items(), key=lambda kv: (kv[1], policy_scores.get(kv[0], 0.0)))[0]
        conf = policy_scores.get(best, 0.0) / max(1.0, policy_votes[best])
        return {"action": best, "confidence": float(conf), "explain": "k-nearest-vote"}


if __name__ == "__main__":
    pr = PolicyReflex(embedding_dim=8, few_shot_k=2)
    a = np.random.rand(8)
    pr.remember_incident(a, {"action": "quarantine"}, {"success": 1.0})
    b = np.random.rand(8)
    pr.remember_incident(b, {"action": "alert"}, {"success": 0.0})
    probe = a + 0.01
    print(pr.propose_policy(probe))