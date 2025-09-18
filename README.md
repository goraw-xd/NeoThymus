# NeoThymus

--------------------------------------------------------------------

Neo Thymus: AI Self/Non-Self Core Engine

**Neo Thymus** is a biologically-inspired AI framework designed to mimic the thymus' function of distinguishing "self" vs "non-self". It integrates trust scoring, threat classification, meta-learning, and rapid policy execution in a modular architecture for adaptive cyber-defense, anomaly detection, and autonomous decision-making.

---

## Project Concept

- **Biological Analogy:** Like the thymus in the human immune system, Neo Thymus evaluates incoming entities/events to determine trustworthiness and potential threat.
- **Core Modules:**
  - `TrustFabric`: Scores and stores entity identity (self/non-self).
  - `ThreatClassifier`: Uses contrastive learning and zero-day detection to assess threat levels.
  - `MetaTrainer`: Orchestrates federated and continual learning for adaptive behavior.
  - `PolicyReflex`: Suggests and executes immediate micro-policies based on recent incidents.
  - `FeedbackLoop`: Connects outcomes back into TrustFabric to evolve system responses.

- **Pipeline Modules:**
  - `Processor`: Handles incoming events.
  - `Responder`: Executes defense policies.

- **Utility Modules:**
  - Logging, visualization, and synthetic data loaders for testing and simulation.




--------------------------------------------------------------------

NeoThymus Architecture Diagram :


                        ┌───────────────────────────┐
                        │        Input Stream       │
                        │ (Signals, Packets, Events)│
                        └───────────────┬───────────┘
                                        │
                                        ▼
                           ┌─────────────────────────┐
                           │      📈 TrustFabric     │
                           │ - Self/Non-Self scoring │
                           │ - GNNs, Bayesian update │
                           └───────────────┬────────┘
                                           │
                             ┌─────────────┴─────────────┐
                             ▼                           ▼
                 ┌─────────────────────┐      ┌─────────────────────┐
                 │ 🧪 ThreatClassifier │      │    📚 MetaTrainer  │
                 │ - Zero-day anomaly  │      │ - Federated learning│
                 │ - Contrastive nets  │      │ - Continual updates │
                 └──────────┬──────────┘      └──────────┬──────────┘
                            │                            │
                            ▼                            │
                  ┌──────────────────┐                   │
                  │  🧠 PolicyReflex │◄──────────────────┘
                  │ - Few-shot policy│
                  │ - Reflex actions │
                  └──────────┬───────┘
                             │
                             ▼
                     ┌───────────────────┐
                     │ Response/Defense  │
                     │ - Mitigation step │
                     │ - Reflex policy   │
                     └───────────────────┘


Feedback loop: Every incident outcome is fed back into TrustFabric and MetaTrainer, continuously reshaping the self/non-self boundary.

Flow: Input → Trust scoring → Threat detection → Model evolution → Reflex policy → Action.

--------------------------------------------------------------------

File Structure (Core Engine):

        neothymus/
        │── README.md                 # Project overview, biological analogy
        │── requirements.txt          # ML/DL dependencies (PyTorch, sklearn, etc.)
        │── config/
        │   └── neothymus.yaml        # Core engine configuration (learning rates, thresholds)
        │
        ├── core/                     # Core Engine
        │   ├── __init__.py
        │   ├── trust_fabric.py       # Self/Non-Self scoring engine
        │   ├── threat_classifier.py  # Contrastive learning + zero-day detection
        │   ├── meta_trainer.py       # Federated & continual learning orchestration
        │   ├── policy_reflex.py      # Fast reactive policies from micro-incidents
        │   └── feedback_loop.py      # Connects outputs back to TrustFabric
        │
        ├── models/                   # Saved models + architectures
        │   ├── siamese_net.py
        │   ├── contrastive_trainer.py
        │   └── meta_learner.py
        │
        ├── utils/                    # Shared tools
        │   ├── data_loader.py
        │   ├── logger.py
        │   └── visualizer.py
        │
        ├── pipeline/                 # Event-to-Defense pipeline
        │   ├── __init__.py
        │   ├── processor.py          # Event handler
        │   └── responder.py          # Executes defense policies
        │
        └── tests/                    # Unit & integration tests
            ├── test_trust_fabric.py
            ├── test_threat_classifier.py
            ├── test_meta_trainer.py
            └── test_policy_reflex.py



--------------------------------------------------------------------------------


Core Submodules :

📈 TrustFabric
Function: Maintains a dynamic self vs non-self identity scoring layer.

Techniques:
Embedding space mapping of all agents/processes.
Graph neural nets for relationship scoring.
Identity decay + reinforcement via Bayesian updates.
Output: Trust scores that feed downstream modules.

🧪 ThreatClassifier
Function: Detects zero-day and adversarial anomalies.

Techniques:
Contrastive learning (positive = benign baseline, negative = adversarial injections).
Siamese networks for similarity/difference checks.
Adversarial training against synthetic “hostile” samples.
Output: Threat likelihood + contextual metadata.

📚 MetaTrainer
Function: Orchestrates federated + continual learning across swarm nodes.

Techniques:
Meta-learning for rapid adaptation.
Federated averaging (FedAvg) with trust-weighted updates.
Knowledge distillation for pruning + efficient transfer.
Output: Continually evolving global model, adapted locally.

🧠 PolicyReflex
Function: Builds instant reactive policies based on micro-incidents.

Techniques:
Few-shot policy learning (quick decisions with sparse data).
Memory-augmented networks for pattern recall.
Reinforcement signal injection from past incident outcomes.
Output: Autonomous, low-latency reflex actions.



--------------------------------------------------------------------------------
---

## Running the Engine

### 1. Quick Demo
Run the entry point with sample events:
```bash
python main.py --demo
```
This runs a simulation of entity processing including:
- Self/non-self scoring
- Threat assessment
- Policy proposal
- Policy execution
- Feedback loop updates

### 2. Custom Runs
Without demo mode, modules can be invoked programmatically via `main.py` or imported into scripts:
```bash
python main.py --seed 123
```

---
--------------------------------------------------------------------------
---

## Running Tests

Run all unit and integration tests with `pytest`:
```bash
pytest tests/
```
Run a specific module test:
```bash
pytest tests/test_trust_fabric.py
```

---

## Extending Neo Thymus

- Add new agents or entities by extending `core/trust_fabric.py`.
- Add new threat models in `core/threat_classifier.py`.
- Integrate new meta-learning strategies via `core/meta_trainer.py`.
- Customize policy rules in `core/policy_reflex.py`.

---

## Logs & Outputs
- Default logs appear in the console via `utils/logger.py`.
- Visual outputs available through `utils/visualizer.py`.
- Models and learned parameters stored in the `models/` directory.

---

## Roadmap
- Integration with real-world telemetry for autonomous defense.
- Graph-based GNN extension for TrustFabric.
- Advanced few-shot and zero-shot meta-learning strategies.
- Containerized deployment with CI/CD pipelines.

---

**Neo Thymus** aims to combine biological inspiration with modern ML/AI techniques to create a highly adaptive, autonomous, and resilient decision engine.


-----------------------------------------------------------------------------

This Project in under construction.

