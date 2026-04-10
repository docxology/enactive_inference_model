# Configuration Reference

> All configurable parameters with defaults, locations, and effects.

**Source**: `utils/config.py`

---

## Core Lists

These ordered lists determine tensor dimensions and iteration order. **Order matters**.

```python
STATES = ['breath_focus', 'mind_wandering', 'meta_awareness', 'redirect_attention']
NETWORKS = ['DMN', 'VAN', 'DAN', 'FPN']
THOUGHTSEEDS = ['attend_breath', 'pain_discomfort', 'pending_tasks', 'aha_moment', 'equanimity']
```

---

## Default Constants (`DEFAULTS`)

| Key | Value | Description |
|-----|-------|-------------|
| `CLIP_MIN` | 0.05 | Lower clamp for probabilities |
| `CLIP_MAX` | 0.9 | Upper clamp for probabilities |
| `DEFAULT_DT` | 0.2 | Integration timestep |

---

## Process Noise

| Parameter | Value | Description |
|-----------|-------|-------------|
| `NOISE_LEVEL` | 0.002 | MVOU process noise σ² |
| `EPS` | 1e-6 | Numerical stability epsilon |

---

## Learning Rates

```python
LEARNING_RATES = {'expert': 0.02, 'novice': 0.01}
```

---

## Network Profiles (`NETWORK_PROFILES`)

State-conditioned network attractor means `μ_x(s)` by experience level:

### Expert

| State | DMN | VAN | DAN | FPN |
|-------|:---:|:---:|:---:|:---:|
| breath_focus | 0.40 | 0.45 | 0.60 | 0.65 |
| mind_wandering | 0.65 | 0.50 | 0.40 | 0.50 |
| meta_awareness | 0.40 | 0.80 | 0.42 | 0.55 |
| redirect_attention | 0.35 | 0.50 | 0.78 | 0.70 |

### Novice

| State | DMN | VAN | DAN | FPN |
|-------|:---:|:---:|:---:|:---:|
| breath_focus | 0.50 | 0.45 | 0.58 | 0.60 |
| mind_wandering | 0.82 | 0.35 | 0.30 | 0.33 |
| meta_awareness | 0.45 | 0.85 | 0.42 | 0.56 |
| redirect_attention | 0.40 | 0.50 | 0.78 | 0.74 |

---

## Coupling Matrices (`THETA_BASE`)

Off-diagonal entries of the MVOU coupling matrix per state (symmetric pairs):

### breath_focus

| Pair | Value | Meaning |
|------|:---:|---------|
| (DMN, DAN) | +0.50 | Strong DMN-DAN inhibition |
| (DAN, FPN) | +0.15 | Moderate DAN-FPN inhibition |

### mind_wandering

| Pair | Value | Meaning |
|------|:---:|---------|
| (DMN, VAN) | −0.30 | DMN-VAN synergy |
| (DMN, FPN) | −0.15 | DMN-FPN synergy |

### meta_awareness

| Pair | Value | Meaning |
|------|:---:|---------|
| (VAN, FPN) | −0.75 | Strong VAN-FPN synergy |
| (DMN, DAN) | −0.25 | DMN-DAN synergy |
| (DMN, FPN) | −0.25 | DMN-FPN synergy |

### redirect_attention

| Pair | Value | Meaning |
|------|:---:|---------|
| (DMN, DAN) | −0.40 | DMN-DAN synergy |
| (DMN, FPN) | −0.30 | DMN-FPN synergy |
| (DAN, FPN) | +0.40 | DAN-FPN inhibition |

**Sign convention**: Positive = inhibition, Negative = synergy. All entries are symmetric (pair and reverse pair have same value).

---

## Dwell Times (`DWELL_TIMES`)

Seconds range per state and level (sampled uniformly at each state entry):

### Expert

| State | Min (s) | Max (s) |
|-------|:---:|:---:|
| breath_focus | 15 | 30 |
| mind_wandering | 10 | 20 |
| meta_awareness | 3 | 6 |
| redirect_attention | 3 | 6 |

### Novice

| State | Min (s) | Max (s) |
|-------|:---:|:---:|
| breath_focus | 8 | 15 |
| mind_wandering | 18 | 35 |
| meta_awareness | 5 | 10 |
| redirect_attention | 5 | 10 |

---

## State Transition Probabilities (`STATE_TRANSITION_PROBS`)

Exit transition distribution (from state → to states, excluding self):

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
| meta_awareness | 0.15 | 0.25 | — | 0.60 |
| redirect_attention | 0.60 | 0.35 | 0.05 | — |

---

## Thoughtseed State Priors (`THOUGHTSEED_STATE_PRIORS`)

Baseline thoughtseed activations per state:

| State | attend_breath | pain_discomfort | pending_tasks | aha_moment | equanimity |
|-------|:---:|:---:|:---:|:---:|:---:|
| breath_focus | 0.85 | 0.20 | 0.05 | 0.15 | 0.45 |
| mind_wandering | 0.15 | 0.65 | 0.60 | 0.15 | 0.10 |
| meta_awareness | 0.25 | 0.20 | 0.20 | 0.85 | 0.35 |
| redirect_attention | 0.70 | 0.15 | 0.15 | 0.25 | 0.85 |

---

## Meta-Awareness Weights (`META_THOUGHTSEED_WEIGHTS`)

State-dependent thoughtseed weights for meta-awareness computation:

| State | attend_breath | aha_moment | equanimity |
|-------|:---:|:---:|:---:|
| breath_focus | 0.25 | 0.25 | 0.35 |
| mind_wandering | 0.15 | 0.20 | 0.25 |
| meta_awareness | 0.15 | 0.60 | 0.35 |
| redirect_attention | 0.30 | 0.25 | 0.40 |

Only `attend_breath`, `aha_moment`, and `equanimity` contribute to meta-awareness. `pain_discomfort` and `pending_tasks` have zero weight in all states.

---

## Utility Functions

| Function | Description |
|----------|-------------|
| `get_params(experience_level)` | Returns `{'learning_rate': lr}` for the given level |
| `get_thoughtseed_priors(state)` | Returns copy of `THOUGHTSEED_STATE_PRIORS[state]` |
| `compute_meta_awareness(state, z_dict)` | Weighted sum of thoughtseeds using `META_THOUGHTSEED_WEIGHTS` |
| `get_exit_transition_probs(level, state)` | Returns normalized exit probabilities |
