# Utils Configuration & Mathematical Primitives

This directory maintains the central configuration states and shared mathematical utility functions necessary for active inference equations.

## Structure

- `config.py`: Central store for model constants. Includes defining STATES, NETWORKS, THOUGHTSEEDS, transition probabilities, default weights, and learning rates.
- `math_utils.py`: Contains stable implementations for divergence mappings, entropy formulations, precision modulation, and utility transformations (e.g. `bernoulli_kl`, `fuse_precision_logit`, `networks_to_tensor`).
