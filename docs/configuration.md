# Configuration Reference

> All configurable parameters with defaults, locations, and effects.

**Source**: [`utils/config.py`](../utils/config.py) (single source of truth; tables below match that file).

---

## Core Lists

These ordered lists determine tensor dimensions and iteration order. **Order matters**.

```python
STATES = ['breath_focus', 'mind_wandering', 'meta_awareness', 'redirect_attention']
NETWORKS = ['DMN', 'VAN', 'DAN', 'FPN']
THOUGHTSEEDS = ['attend_breath', 'pain_discomfort', 'pending_tasks', 'aha_moment', 'equanimity']
```

---

## Scalars

| Name | Value | Description |
|------|-------|-------------|
| `CLIP_MIN` | 0.05 | Lower clamp for probabilities / activations |
| `CLIP_MAX` | 0.9 | Upper clamp for probabilities / activations |
| `DEFAULT_DT` | 0.2 | Layer 1 Euler integration timestep (seconds) |
| `EPS` | 1e-6 | Numerical floor for logs and divisions |
| `NOISE_LEVEL` | 0.002 | MVOU diffusion scale (used in latent OU updates) |
| `BPTT_STEPS` | 25 | M-step window length (variational EM) |
| `TRAIN_STEPS` | 8000 | Learning steps before frozen eval/plot phases |
| `EVAL_STEPS` | 2000 | Frozen eval segment length |
| `PLOT_STEPS` | 2000 | Final tail used for comparative figures |
| `TOTAL_STEPS` | 12000 | `TRAIN_STEPS + EVAL_STEPS + PLOT_STEPS` |
| `VI_STEPS` | 2 | Fixed-step VI refinement in Layer 2 |
| `VI_LR` | 0.2 | VI gradient step size |
| `GRAD_CLIP` | 5.0 | Clamp on VI gradients |
| `STATE_BELIEF_VAR` | 0.1 | Softmax temperature for `q(s\|z)` |
| `THETA_MW_DIAG` | 0.50 | Self-inhibition diagonal for `mind_wandering` |
| `THETA_DEFAULT_DIAG` | 0.15 | Default self-inhibition diagonal for other states |
| `THETA_BOOST_BF` | 0.4 | Expert breath-focus diagonal boost (when `theta_boost`) |

`PRECISION_TAU = BPTT_STEPS * DEFAULT_DT` sets OU-style time constants for latent/meta dynamics.

---

## Learning Rates

```python
LEARNING_RATES = {'expert': 0.02, 'novice': 0.01}
```

Recognition loss scaling in training is **adaptive** (mean VFE / mean encoder MSE), not a fixed novice multiplier.

---

## Network Profiles (`NETWORK_PROFILES`)

State-conditioned network attractor means `μ_x(s)` by experience level:

### Expert

| State | DMN | VAN | DAN | FPN |
|-------|:---:|:---:|:---:|:---:|
| breath_focus | 0.35 | 0.45 | 0.65 | 0.70 |
| mind_wandering | 0.70 | 0.40 | 0.28 | 0.38 |
| meta_awareness | 0.38 | 0.85 | 0.42 | 0.60 |
| redirect_attention | 0.30 | 0.40 | 0.82 | 0.72 |

### Novice

| State | DMN | VAN | DAN | FPN |
|-------|:---:|:---:|:---:|:---:|
| breath_focus | 0.50 | 0.45 | 0.58 | 0.60 |
| mind_wandering | 0.82 | 0.35 | 0.30 | 0.33 |
| meta_awareness | 0.45 | 0.85 | 0.42 | 0.56 |
| redirect_attention | 0.40 | 0.45 | 0.78 | 0.72 |

---

## Coupling Matrices (`THETA_BASE`)

Off-diagonal entries (symmetric pairs). **Positive = inhibition, negative = synergy.**

### breath_focus

| Pair | Value |
|------|:-----:|
| (DMN, DAN) / (DAN, DMN) | 0.40 / 0.60 |
| (DAN, FPN) / (FPN, DAN) | 0.15 / 0.15 |

### mind_wandering

| Pair | Value |
|------|:-----:|
| (DMN, VAN) / (VAN, DMN) | −0.30 / −0.30 |
| (DMN, FPN) / (FPN, DMN) | −0.15 / −0.15 |

### meta_awareness

| Pair | Value |
|------|:-----:|
| (VAN, FPN) / (FPN, VAN) | 0.50 / 0.50 |
| (DMN, DAN) / (DAN, DMN) | −0.25 / −0.25 |
| (DMN, FPN) / (FPN, DMN) | −0.25 / −0.25 |

### redirect_attention

| Pair | Value |
|------|:-----:|
| (DMN, DAN) / (DAN, DMN) | −0.40 / −0.40 |
| (DMN, FPN) / (FPN, DMN) | −0.20 / −0.40 |
| (DAN, FPN) / (FPN, DAN) | 0.40 / 0.40 |

---

## Dwell Times (`DWELL_TIMES`)

Seconds range per state and level (uniform draw on state entry; converted to steps via `DEFAULT_DT`):

### Expert

| State | Min (s) | Max (s) |
|-------|:---:|:---:|
| breath_focus | 15 | 25 |
| mind_wandering | 10 | 18 |
| meta_awareness | 3 | 6 |
| redirect_attention | 3 | 6 |

### Novice

| State | Min (s) | Max (s) |
|-------|:---:|:---:|
| breath_focus | 10 | 18 |
| mind_wandering | 15 | 25 |
| meta_awareness | 5 | 10 |
| redirect_attention | 5 | 10 |

---

## State Transition Probabilities (`STATE_TRANSITION_PROBS`)

Rows sum to 1; self-transitions excluded.

### Expert

| From \ To | BF | MW | MA | RA |
|-----------|:---:|:---:|:---:|:---:|
| breath_focus | — | 0.60 | 0.20 | 0.20 |
| mind_wandering | 0.10 | — | 0.75 | 0.15 |
| meta_awareness | 0.10 | 0.05 | — | 0.85 |
| redirect_attention | 0.80 | 0.05 | 0.15 | — |

### Novice

| From \ To | BF | MW | MA | RA |
|-----------|:---:|:---:|:---:|:---:|
| breath_focus | — | 0.80 | 0.10 | 0.10 |
| mind_wandering | 0.20 | — | 0.60 | 0.20 |
| meta_awareness | 0.10 | 0.30 | — | 0.60 |
| redirect_attention | 0.40 | 0.40 | 0.20 | — |

---

## Thoughtseed State Priors (`THOUGHTSEED_STATE_PRIORS`)

| State | attend_breath | pain_discomfort | pending_tasks | aha_moment | equanimity |
|-------|:---:|:---:|:---:|:---:|:---:|
| breath_focus | 0.85 | 0.2 | 0.05 | 0.15 | 0.45 |
| mind_wandering | 0.15 | 0.65 | 0.6 | 0.15 | 0.1 |
| meta_awareness | 0.25 | 0.2 | 0.2 | 0.85 | 0.35 |
| redirect_attention | 0.7 | 0.15 | 0.15 | 0.25 | 0.85 |

---

## Meta-awareness in code

Layer 3 meta-awareness is **not** a weighted sum of thoughtseeds from config. It is computed in [`model/l3_metacognition.py`](../model/l3_metacognition.py) as policy–habit conflict (see [`docs/layer3_metacognition.md`](layer3_metacognition.md)).

---

## Utility Functions

| Function | Description |
|----------|-------------|
| `get_policy_candidate_order(current_state)` | Candidate policies: stay first, then other `STATES` in order |
| `get_exit_transition_probs(experience_level, current_state)` | Normalized exit distribution for the discrete transition sampler |
