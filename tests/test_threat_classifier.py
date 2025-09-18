# Unit tests for threat_classifier
from core.threat_classifier import ThreatClassifier
from utils.data_loader import SyntheticContrastiveDataset
import numpy as np


def test_threat_score_range():
    ds = SyntheticContrastiveDataset(n_anchors=200, embedding_dim=16)
    tc = ThreatClassifier(embedding_dim=16)
    tc.fit(ds, epochs=1, batch_size=32)
    a, b = ds.get_anchor_probe_pair()
    score = tc.threat_score(a, b)
    assert 0.0 <= score <= 1.0