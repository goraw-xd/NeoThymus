"""
NeoThymus Main Entry Point
"""
# main.py - Entry Point for Neo Thymus Core Engine

import argparse
import logging
import sys
import json
import numpy as np

from core.trust_fabric import TrustFabric
from core.threat_classifier import ThreatClassifier
from core.meta_trainer import MetaTrainer
from core.policy_reflex import PolicyReflex
from core.feedback_loop import FeedbackLoop
from pipeline.responder import Responder
from utils.logger import get_logger

logger = get_logger("neo_main")

def load_demo_events(file_path: str):
    try:
        with open(file_path, 'r') as f:
            events = json.load(f)
        return events
    except Exception as e:
        logger.error(f"Failed to load demo events: {e}")
        return []

def main(args):
    np.random.seed(args.seed)

    # Initialize Core Engine Modules
    trust_fabric = TrustFabric(embedding_dim=32)
    threat_classifier = ThreatClassifier(embedding_dim=32)
    meta_trainer = MetaTrainer()
    policy_reflex = PolicyReflex()
    feedback_loop = FeedbackLoop(trust_fabric, meta_trainer)
    responder = Responder(trust_fabric)

    logger.info("Neo Thymus Core Engine initialized.")

    # If demo mode, run events from sample file
    events = []
    if args.demo:
        events = load_demo_events('demo_events.json')

    # Run main event loop
    for i, event in enumerate(events):
        logger.info(f"Processing event {i+1}: {event['description']}")

        # Step 1: Score self/non-self
        entity_vec = np.array(event.get('embedding', np.random.rand(32)))
        trust_fabric.register_entity(event.get('id', f'entity_{i}'), entity_vec)
        trust_scores = trust_fabric.score_identity(entity_vec)
        logger.info(f"Trust scores: {trust_scores}")

        # Step 2: Threat classification
        threat_score = threat_classifier.threat_score(entity_vec, entity_vec)
        logger.info(f"Threat score: {threat_score:.3f}")

        # Step 3: Policy suggestion
        policy = policy_reflex.propose_policy(entity_vec)
        logger.info(f"Proposed policy: {policy}")

        # Step 4: Execute policy
        outcome = responder.execute(policy, entity_id=event.get('id', f'entity_{i}'))
        logger.info(f"Policy execution outcome: {outcome}")

        # Step 5: Feedback loop
        feedback_loop.ingest_outcome(event.get('id', f'entity_{i}'), {'success': float(threat_score < 0.5)})

    logger.info("All events processed. Neo Thymus simulation complete.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Neo Thymus Core Engine Entry Point")
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--demo', action='store_true', help='Run with demo events')
    args = parser.parse_args()

    try:
        main(args)
    except KeyboardInterrupt:
        logger.warning("Execution interrupted by user.")
        sys.exit(0)
