# Layer 1: Generative Process

> MVOU dynamics simulating brain network activity during Vipassana meditation.

**Source**: `model/l1_generative_process.py`
**Class**: `Layer1Process(nn.Module)`

---

## Overview

Layer 1 is the **generative process** — the "world" that produces observations for Layer 2. It simulates 4 brain networks evolving under state-dependent Multivariate Ornstein-Uhlenbeck dynamics.

## Networks

| Index | Name | Abbreviation | Functional Role |
|:---:|------|:---:|------|
| 0 | Default Mode Network | DMN | Self-referential processing, active during mind-wandering |
| 1 | Ventral Attention Network | VAN | Bottom-up salience detection, orienting to salient stimuli |
| 2 | Dorsal Attention Network | DAN | Top-down goal-directed attention, sustained focus |
| 3 | Frontoparietal Network | FPN | Cognitive control, task switching, executive function |

## MVOU Dynamics

Each network's activation follows:

```
dX = -Θ(s) · (X - μ(s)) · dt + σ · dW
```

- `μ(s)` — state-dependent attractor (from `NETWORK_PROFILES`)
- `Θ(s)` — state-dependent coupling matrix (from `THETA_BASE` + expert mods)
- `σ` — process noise (NOISE_LEVEL = 0.002)
- Integration: Euler method with `N_SUBSTEPS = 2`

Networks are attracted toward `μ(s)` at a rate governed by `Θ(s)`. The coupling matrix encodes inter-network interactions: positive = inhibition, negative = synergy.

## Coupling Matrix (Theta)

### Base diagonal

- `breath_focus`: 0.15
- `mind_wandering`: 0.50 (stronger self-stabilization in MW)
- `meta_awareness`: 0.15
- `redirect_attention`: 0.15

### Expert modifications (`_expert_modifications()`)

1. **BF diagonal boost**: +0.4 to all diagonal entries (stronger attractor)
2. **RA inhibition amplification**: DMN-DAN off-diagonal × 1.5
3. **MA synergy amplification**: VAN-FPN off-diagonal × 1.4

### Safety: `_clamp_theta()`

- Off-diagonal row sum ≤ `MAX_STIFFNESS - 0.1` (MAX_STIFFNESS = 2.5)
- Diagonal ≥ |sum of off-diagonal| (diagonal dominance)

## State Machine

| Parameter | Description |
|-----------|-------------|
| `dwell_counter` | Time spent in current state (incremented each step) |
| `_dwell_duration` | Sampled from `Uniform(min, max)` per `DWELL_TIMES[level][state]` |
| `dwell_progress` | `dwell_counter / _dwell_duration` ∈ [0, ∞) |

### Transition logic

```
p_transition = min(1, dwell_progress + drive_boost)
drive_boost = 0.01 * policy_drive      # from L2 active states
```

If `p_transition > random()`:

1. Compute transition candidates from `STATE_TRANSITION_PROBS[level][s]`
2. If dwell in MW state and `np.random.random() < 0.6`: force dominant thoughtseed selection
   - This creates a "mind-wandering momentum" effect
3. Otherwise: sample next state from transition distribution

### Policy drive effect

L2 can accelerate transitions via `policy_drive` (from policy inference). Higher policy drive → higher transition probability. This creates the action channel: L2 "pushes" L1 toward preferred states.

## L2 Attractor Modulation

When L2 provides `mu_x` (target network activations):

```
effective_mu = (1 - precision_gain) · μ_x(s) + precision_gain · mu_x
```

This blends the intrinsic attractor with L2's preferred network configuration.

## Key Methods

| Method | Description |
|--------|-------------|
| `update(active_states)` | Advance one timestep: check transition, apply MVOU dynamics |
| `_check_transition(drive)` | Decide whether to transition states |
| `_get_attractor(state)` | Get μ_x for current state and experience level |
| `_get_coupling(state)` | Build Θ matrix with expert modifications |
| `_clamp_theta(theta)` | Enforce numerical stability constraints |
| `_expert_modifications(theta, state)` | Apply expert-specific Θ modifications |
| `reset()` | Reset to initial state (breath_focus) with fresh dwell |
