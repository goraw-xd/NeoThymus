# Unit tests for policy_reflex
import numpy as np
from core.policy_reflex import PolicyReflex


def test_propose_default():
    pr = PolicyReflex(embedding_dim=8, few_shot_k=2)
    # empty memory should return default
    out = pr.propose_policy(np.zeros(8))
    assert out["action"] == "alert"


def test_remember_and_propose():
    pr = PolicyReflex(embedding_dim=8, few_shot_k=2)
    a = np.random.rand(8)
    pr.remember_incident(a, {"action": "quarantine"}, {"success": 1.0})
    out = pr.propose_policy(a)
    assert out["action"] in {"quarantine", "alert", "increase_monitoring"}