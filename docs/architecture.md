# Architecture

> Three-layer hierarchical active inference model with Markov blanket interfaces.

---

## Overview

The Enactive Inference Model implements a **Russian Doll** architecture where each layer operates at a different level of abstraction:

```
┌─────────────────────────────────────────────────────┐
│  Layer 3: Metacognitive Monitor                     │
│  ┌───────────────────────────────────────────────┐  │
│  │  Layer 2: Attentional Agent (Thoughtseeds)    │  │
│  │  ┌─────────────────────────────────────────┐  │  │
│  │  │  Layer 1: Generative Process (MVOU)     │  │  │
│  │  │  4 brain networks × 4 states            │  │  │
│  │  └─────────────────────────────────────────┘  │  │
│  │  5 thoughtseeds (autoencoder bottleneck)      │  │
│  └───────────────────────────────────────────────┘  │
│  Meta-awareness tracking                            │
└─────────────────────────────────────────────────────┘
```

## Layer 1: Generative Process

**Module**: `model/l1_generative_process.py`
**Class**: `Layer1Process(nn.Module)`

The bottom layer simulates brain network dynamics using a **Multivariate Ornstein-Uhlenbeck (MVOU)** process. It maintains:

- **4 network activations** `x = [DMN, VAN, DAN, FPN]` ∈ [0, 1]
- **4 meditation states** with state-dependent attractors `μ_x(s)` and coupling `Θ(s)`
- **Dwell-based state machine** with hazard-driven transitions

### Data produced

- Network activation tensor (4-dim)
- Current meditation state label

### Data consumed (from L2 via blanket)

- `mu_x`: Optional descending target in network space (replaces attractor `μ` inside `update` when present)
- `policy_state_probs`: Optional map `state → probability` for dwell-elapsed transitions

## Layer 2: Attentional Agent

**Module**: `model/l2_recognition.py`
**Classes**: `ThoughtseedModel(nn.Module)` (`MeditationVAE` alias), `Layer2Agent(nn.Module)`

The middle layer implements an **autoencoder with fixed-step variational inference** that compresses 4 network activations into 5 interpretable thoughtseeds, plus a forward dynamics model.

### Perception Loop

1. **Encode**: `q(z|x)` maps networks → thoughtseeds
2. **VI Refinement**: 2-step fixed-step variational inference
3. **VFE Computation**: precision-weighted reconstruction MSE + prior MSE

### Action Loop

1. **Forward prediction**: Predict next-step networks from `(x_t, z_t)`
2. **Policy evaluation**: Expected free energy for stay/switch candidates
3. **Policy posterior**: Softmax over log-prior − γ·G(π)
4. **Action target**: Posterior-weighted thoughtseed target → decoded to networks

### Data produced

- Thoughtseed activations (5-dim), policy evaluation buffers for L3

### Data consumed

- From L1 (via blanket): Network activations, dwell progress
- From L3 (via blanket active): `precision_sensory` (forward surprisal–based, written by trainer)

## Layer 3: Metacognitive Monitor

**Module**: `model/l3_metacognition.py`
**Class**: `Layer3Monitor(nn.Module)`

The top layer computes **meta-awareness** from policy–habit conflict (see [`docs/layer3_metacognition.md`](layer3_metacognition.md)) and performs **policy selection** with learned habit priors.

### Data produced

- Meta-awareness scalar (OU-smoothed, clipped to [0, 1])

### Data consumed

- Policy costs and priors (via L2→L3 blanket), thoughtseed list for the ignition gate, state belief

## Markov Blanket Interfaces

**Module**: `model/markov_blankets.py`

Each blanket provides a clean boundary between layers using two channels:

### L1 ↔ L2 Blanket (`MarkovBlanketL1L2`)

| Direction | Channel | Contents |
|-----------|---------|----------|
| L1 → L2 | Sensory | `DMN`, `VAN`, `DAN`, `FPN` activations, `dwell_progress` |
| L2 → L1 | Active | `mu_x` (blended target networks), `policy_state_probs` |

### L2 ↔ L3 Blanket (`MarkovBlanketL2L3`)

| Direction | Channel | Contents |
|-----------|---------|----------|
| L2 → L3 | Sensory | `state_belief`, `policy_candidates`, `policy_priors`, `policy_costs`, `thoughtseed_activations` |
| L3 → L2 | Active | `precision_sensory` (default 0.5 after reset) |

The trainer sets `precision_sensory` from forward prediction error (surprisal). Layer 3 writes no separate `meta_awareness` key on the blanket; meta-awareness is used inside `select_policy` and for the L1 `mu_x` blend in the trainer.

## Data flow (condensed)

```mermaid
flowchart LR
  L1[L1_MVOU] -->|sensory_nets| L2[L2_Agent]
  L2 -->|policy_eval| L3[L3_Monitor]
  L3 -->|meta_awareness| TL[Training_loop]
  TL -->|precision_sensory| L2
  TL -->|mu_x_policy| L1
```

## Timestep execution order (training loop E-step)

Approximate order in [`model/training_loop.py`](../model/training_loop.py):

1. `L1.update` with `mu_x` / `policy_state_probs` from prior step  
2. L1→L2 sensory: networks + `dwell_progress`  
3. Forward error → baseline `precision_sensory` on blanket  
4. `infer_z_step` → VI-refined `z`  
5. `compute_vfe` (scalar metric)  
6. `evaluate_policies` + L2→L3 sensory fill  
7. `update_meta_awareness_from_conflict` → `meta_awareness`  
8. `select_policy` → `q(π)`  
9. `action_from_policy` + blend `mu_x` for L1  
10. M-step accumulates window loss when inside train phase
