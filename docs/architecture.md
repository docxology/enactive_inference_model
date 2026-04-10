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
│  │  5 thoughtseeds (VAE bottleneck)              │  │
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

- `mu_x`: Target network activations
- `precision_gain`: How much L2's target biases the attractor
- `noise_reduction`: Modulates process noise
- `policy_drive`: Increases transition hazard

## Layer 2: Attentional Agent

**Module**: `model/l2_recognition.py`
**Classes**: `MeditationVAE(nn.Module)`, `Layer2Agent(nn.Module)`

The middle layer implements a **Variational Autoencoder** that compresses 4 network activations into 5 interpretable thoughtseeds, plus a forward dynamics model.

### Perception Loop

1. **Encode**: `q(z|x)` maps networks → thoughtseeds
2. **VI Refinement**: 2-step fixed-step variational inference
3. **VFE Computation**: Reconstruction + KL complexity

### Action Loop

1. **Forward prediction**: Predict next-step networks from `(x_t, z_t)`
2. **Policy evaluation**: Expected free energy for stay/switch candidates
3. **Policy posterior**: Softmax over log-prior − γ·G(π)
4. **Action target**: Posterior-weighted thoughtseed target → decoded to networks

### Data produced

- Thoughtseed activations (5-dim)
- Policy prescription (mu_x, policy_drive, precision_gain, etc.)
- Forward prediction error

### Data consumed

- From L1 (via blanket): Network activations, dwell progress
- From L3 (via blanket): Sensory precision, policy precision

## Layer 3: Metacognitive Monitor

**Module**: `model/l3_metacognition.py`
**Class**: `Layer3Monitor(nn.Module)`

The top layer computes **meta-awareness** as a state-dependent weighted combination of thoughtseed activations.

### Data produced

- Meta-awareness scalar (EMA-smoothed, clipped to [0, 1])

### Data consumed

- Thoughtseed activations from L2 (passed as function argument by training loop)

## Markov Blanket Interfaces

**Module**: `model/markov_blankets.py`

Each blanket provides a clean boundary between layers using two channels:

### L1 ↔ L2 Blanket (`MarkovBlanketL1L2`)

| Direction | Channel | Contents |
|-----------|---------|----------|
| L1 → L2 | Sensory | `DMN`, `VAN`, `DAN`, `FPN` activations, `dwell_progress` |
| L2 → L1 | Active | `mu_x`, `policy_drive`, `policy_confidence`, `precision_gain`, `noise_reduction` |

### L2 ↔ L3 Blanket (`MarkovBlanketL2L3`)

| Direction | Channel | Contents |
|-----------|---------|----------|
| L3 → blanket | Sensory | `meta_awareness` |
| Trainer → blanket | Active | `precision_sensory` (default: 0.5), `policy_precision` (default: 1.0) |

**Note**: The training loop orchestrates precision updates: it computes `precision_sensory` by fusing forward-prediction-based precision with L3's meta-awareness via logit-space fusion, then writes the result to the blanket's active states. L2 reads `precision_sensory` from the blanket during VI inference.

## Data Flow Diagram

```
                    ┌─────────┐
                    │  L3     │
                    │ Monitor │
                    └────┬────┘
                         │ meta_awareness
                         ▼
              ┌──────────────────────┐
              │  Training Loop       │
              │  (Orchestrator)      │
              │                      │
              │  fuse(forward_prec,  │
              │       meta_aware)    │
              │  → precision_sensory │
              └──────┬───────────────┘
                     │ precision_sensory
                     ▼
              ┌──────────────┐     network_acts     ┌──────────┐
              │  L2 Agent    │ ◄──────────────────── │  L1      │
              │  (VAE+EFE)   │ ────────────────────► │  (MVOU)  │
              └──────────────┘     mu_x, drive       └──────────┘
```

## Timestep Execution Order

```
 1. L1.update(active_states)         → network_acts, state
 2. Blanket L1→L2 sensory update     → network_acts + dwell_progress
 3. Forward prediction error          → precision_base = exp(-S_forward)
 4. L2.infer_z_step()                → z_posterior (VI-refined thoughtseeds)
 5. L2.compute_vfe()                 → free_energy (VFE)
 6. L3.update_meta_awareness()       → meta_awareness
 7. fuse_precision_logit()           → precision_sensory (meta-modulated)
 8. L2.infer_pi()                    → policy prescription
 9. Blanket L2→L1 active update      → mu_x, policy_drive, etc.
10. Accumulate step_loss (F + w_fwd·S + α_rec·L_rec)
```
