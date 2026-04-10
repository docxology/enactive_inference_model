# Layer 1: Generative Process

> MVOU dynamics for four brain networks and a dwell-based state machine.

**Source**: [`model/l1_generative_process.py`](../model/l1_generative_process.py)  
**Class**: `Layer1Process(nn.Module)`

---

## Networks

Order matches [`utils/config.py`](../utils/config.py) `NETWORKS`: DMN, VAN, DAN, FPN.

---

## MVOU update

Euler integration with `N_SUBSTEPS = 2` substeps per model step (`dt = DEFAULT_DT`):

```
dX = -Θ(s) · (X - μ) · dt_sub + σ · dW,   σ = √(NOISE_LEVEL)
```

- `μ` is the state attractor from `NETWORK_PROFILES[state][level]`, **unless** `active_states['mu_x']` is set — then `μ ← mu_x` (tensor length 4). The blend between profile attractor and policy `mu_x` is applied in [`model/training_loop.py`](../model/training_loop.py) before calling `update`, not inside `Layer1Process`.
- `Θ(s)` is built in `_get_coupling`: diagonal uses `THETA_MW_DIAG` for `mind_wandering`, else `THETA_DEFAULT_DIAG`; off-diagonals from `THETA_BASE[state]` (tuple keys); experts with `phenotype.theta_boost` add `THETA_BOOST_BF` on the diagonal in `breath_focus`; global `phenotype.theta_scale` multiplies the matrix.
- `_clamp_theta` limits off-diagonal row energy and enforces diagonal dominance (`MAX_STIFFNESS = 2.5`).
- Activations are clamped to `[CLIP_MIN, CLIP_MAX]`.

---

## State machine

| Attribute | Role |
|-----------|------|
| `current_state` | One of `STATES` |
| `current_dwell` | Steps already spent in this state (incremented inside `_check_transition`) |
| `current_max_dwell` | Steps to remain before a transition is allowed (from dwell time in seconds ÷ `dt`) |

`_sample_next_dwell()` draws `Uniform(DWELL_TIMES[level][state])` in **seconds**, then converts to step count.

**Dwell progress** (for L2, not stored on L1): `min(1, current_dwell / max(1, current_max_dwell))` — computed in the training loop when writing the blanket.

### Transitions (`_check_transition`)

1. If `current_dwell < current_max_dwell`: no transition; return same state.
2. If minimum dwell has elapsed: transition probability uses optional `policy_state_probs` from L2 (`MarkovBlanketL1L2` active). If provided, `p_stay` is the mass on the current state; transition probability is `max(1 - p_stay, floor)` with `floor = 1 / current_max_dwell`. If a transition fires, the next state is sampled — using **policy weights over exit candidates** when they sum positively, otherwise `STATE_TRANSITION_PROBS[level][current_state]`.

There is **no** `policy_drive` field on the blanket. Control is `mu_x` and `policy_state_probs`.

---

## Constructor

`Layer1Process(phenotype=None, seed=None, experience_level=None)` — if `experience_level` is `"expert"` or `"novice"` and `phenotype` is omitted, the corresponding [`PhenotypeConfig`](../model/phenotype.py) is used.

---

## Key methods

| Method | Role |
|--------|------|
| `update(active_states)` | `_check_transition`, then MVOU step; returns `(network_acts dict, state)` |
| `_check_transition(policy_state_probs)` | Dwell-gated transition sampling |
| `_get_attractor` / `_get_coupling` | Profile vector and Θ matrix |
| `_clamp_theta` | Numerical stability |
| `reset(state='breath_focus')` | Reset networks and resample dwell |
