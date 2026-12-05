### AI and ML FW Based Fault Handling Agent realization and design for 5G/6G

* **1.** ML Architecture design document
* **2.** RAN Fault handling design document
* **3.** Detailed code will be added soon...

* This added implementation models the three Universe Model (Resource, Logical, External),
  the 7 Functional Stereotypes of the Fault Handling Agent (FHA),
  * Hierarchical System-of-Systems propagation,
  * Dynamic Binding Suppression, and
  * the AI/ML Framework (Ontology-backed Knowledge Base, Data Mining, and ML Learning for dynamic parameterization). 

### Architecture Mapping for now with python files

  * __models.py__: Implements the core entities (ObservationPoint, AbnormalCondition, Error, SystemFailure, Alarm, ExternalState with ITU-T X.731 attributes, and FaultThread).
  * __stereotypes.py__: Implements the 7 functional stereotypes (ConditionDetection, Filter [Time, Leaky Bucket, Frequency, Counting], ErrorManifestation, Suppression via dynamic bindings, Correlation, Recovery [Atomic & Assisted], and Reporting).
  * __timeseries_detector.py__: The PyTorch LSTM Autoencoder ConditionDetection.
  * __ai_framework.py__: Implements the KnowledgeBase with an extensible Ontology, DataMiner (Selection, Normalization, Analysis, Rule Generation), and MLLearner (using Random Forest / Isolation Forest / Association Mining to dynamically parameterize guard criteria, suppression rules, and correlation patterns).
  * __agent.py__ & __system.py__: Implements the recursive System hierarchy (System-of-Systems) where lower-level SystemFailures become ObservationPoints for higher-level FaultHandlingAgents ("Super Fault Threads").
  * __train_and_test.py__: End-to-end simulation of the Base Station (BTS) Transport Alarm Storm scenario (Appendix B) and Data Center Power Cascade (Section 5.8.1), including synthetic telemetry generation, AI model training, and runtime verification.
  * __run_tests.py__: Full verification suite (BTS, Online RL, LSTM).

---

### Repository structure

fault-handling-agent-system

```text
.
├── .gitignore
├── LICENSE
├── 6G_RAN_Fault_Handling_Design_Specification.md
├── Alarm Raise-Cease and Reporting.pdf
├── ML_Architecture_Design.md
├── docker-compose.yml
├── Dockerfile
├── requirements.txt
├── README.md
└── src/
    ├── __init__.py
    ├── models.py                 # Three Universe entities & ITU-T X.731 States
    ├── stereotypes.py            # 7 Functional Stereotypes (Detection -> Reporting)
    ├── timeseries_detector.py    # PyTorch LSTM Autoencoder ConditionDetection
    ├── ai_framework.py           # Ontology KB, Online SGDClassifier & RL Bandit
    ├── agent_system.py           # FaultHandlingAgent & Recursive SystemNode
    ├── service_node.py           # FastAPI + Redis Pub/Sub distributed node runner
    ├── train_and_test.py         # AI model training, and runtime E2E verification
    └── run_tests.py              # Full verification suite (BTS, Online RL, LSTM)

```

### Disclaimer
_The final code delivery inside gitHub repo could be changed and this md file will be updated accordingly._
