# Utils

## Contents

- **`config.py`** — Single source of truth: `STATES`, `NETWORKS`, `THOUGHTSEEDS`, coupling (`THETA_BASE`), profiles, dwell times, transition matrices, priors, BPTT and phase lengths (`TRAIN_STEPS`, `PLOT_STEPS`, …), and helpers `get_policy_candidate_order`, `get_exit_transition_probs`.
- **`math_utils.py`** — Lean numerics: `softmax`, `policy_posterior`, `normalize_scores`, `belief_entropy`, `policy_entropy`, `networks_to_tensor`, `mse_error`, `ou_step_scalar`, etc. (no Bernoulli KL / fuse_precision in this build).
- **`extract_stats.py`** — CLI helpers for summarizing saved JSON (if present in repo).
