# Event handler implementation
"""Event processor that wires the NeoThymus core components together.

This script demonstrates a simulation flow: create components, generate a
synthetic event, compute trust, detect threat, ask policy_reflex for a
policy, and use responder to execute the policy (logged only).
"""
from __future__ import annotations

import numpy as np
from core.trust_fabric import TrustFabric
from core.threat_classifier import ThreatClassifier
from core.meta_trainer import MetaTrainer
from core.policy_reflex import PolicyReflex
from core.feedback_loop import FeedbackLoop
from models.siamese_net import SimpleSiamese
from utils.data_loader import SyntheticContrastiveDataset
from pipeline.responder import Responder
from utils.logger import get_logger


logger = get_logger(__name__)


def simulate_flow():
    embedding_dim = 32
    tf = TrustFabric(embedding_dim=embedding_dim)
    # create threat classifier and train on synthetic data
    tc = ThreatClassifier(embedding_dim=embedding_dim)
    ds = SyntheticContrastiveDataset(n_anchors=400, embedding_dim=embedding_dim, n_clusters=6)
    tc.fit(ds, epochs=4, batch_size=64)

    # meta trainer with tiny model
    base = SimpleSiamese(input_dim=embedding_dim, hidden=64, out_dim=32)
    meta = MetaTrainer(base)

    pr = PolicyReflex(embedding_dim=embedding_dim, few_shot_k=3)
    fb = FeedbackLoop(tf, meta)
    responder = Responder(tf)

    # register some "known" entity
    known_emb, _ = ds.get_anchor_probe_pair()
    tf.register_entity("agent-known", known_emb)
    # remember an incident: agent-known seen and quarantined successfully
    pr.remember_incident(known_emb, {"action": "monitor"}, {"success": 1.0})

    # incoming event
    probe = ds.get_anchor_probe_pair()[1]
    sims = tf.score_identity(probe)
    logger.info(f"Most similar knowns: {sims}")

    # threat scoring against best anchor
    if sims:
        best_id = list(sims.keys())[0]
        anchor = tf.entities[best_id]["embedding"]
    else:
        anchor = np.zeros(embedding_dim)
    threat = tc.threat_score(anchor, probe)
    logger.info(f"Threat score: {threat:.3f}")

    # policy proposal
    policy = pr.propose_policy(probe)
    logger.info(f"Proposed policy: {policy}")

    # responder executes action (logged only)
    responder.execute(policy, entity_id="unknown-1")

    # ingest outcome (simulate success if threat low)
    outcome = {"success": float(threat < 0.5), "trust_delta": 1.0}
    fb.ingest_outcome("unknown-1", outcome)
    logger.info("Ingested outcome into trustfabric")


if __name__ == "__main__":
    simulate_flow()