# Unit tests for trust_fabric
import numpy as np
from core.trust_fabric import TrustFabric


def test_register_and_score():
    tf = TrustFabric(embedding_dim=8)
    a = np.ones(8)
    b = np.zeros(8)
    tf.register_entity("a", a)
    tf.register_entity("b", b)
    scores = tf.score_identity(np.ones(8))
    assert "a" in scores


def test_bayesian_update():
    tf = TrustFabric(embedding_dim=4)
    e = np.random.rand(4)
    tf.register_entity("x", e)
    before = tf.expected_trust("x")
    tf.bayesian_update("x", positive=True, weight=5.0)
    after = tf.expected_trust("x")
    assert after > before