# Enactive Inference Model — Core Component

This directory contains the central 3-layer hierarchical active inference model implementing the Thoughtseeds Framework.

## Structure

- `l1_generative_process.py`: Layer 1 MVOU brain network dynamics.
- `l2_recognition.py`: Layer 2 VAE encoder/decoder + forward model + policy inference.
- `l3_metacognition.py`: Layer 3 monitor computing meta-awareness from weighted thoughtseeds.
- `markov_blankets.py`: Sensory/active state interfaces (`MarkovBlanketL1L2`, `MarkovBlanketL2L3`).
- `training_loop.py`: BPTT orchestrator (`MeditationTrainer`).
