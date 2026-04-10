# Layer 2: Recognition Agent

> VAE-based perception, variational inference, forward prediction, and policy selection.

**Source**: `model/l2_recognition.py`
**Classes**: `MeditationVAE(nn.Module)`, `Layer2Agent(nn.Module)`

---

## Overview

Layer 2 is the **attentional agent** performing perception-action loops:

1. **Perceive**: Encode 4 network activations → 5 thoughtseeds (VAE)
2. **Refine**: Update beliefs via fixed-step variational inference
3. **Evaluate**: Score candidate policies via expected free energy
4. **Act**: Prescribe target activations and policy drive for Layer 1

## VAE Architecture (`MeditationVAE`)

### Encoder (recognition model)

```
Linear(4 → 32) → ReLU
Linear(32 → 32) → ReLU
Linear(32 → 5) → Sigmoid
```

Maps network activations to thoughtseed activations.

### Decoder (generative model)

```
Linear(5 → 32) → ReLU
Linear(32 → 32) → ReLU
Linear(32 → 4) → Sigmoid
```

Reconstructs network activations from thoughtseeds.

### Forward dynamics model

```
Linear(9 → 32) → ReLU     # Input: cat(x[4], z[5]) = 9
Linear(32 → 32) → ReLU
Linear(32 → 4) → Sigmoid
```

Predicts next-step network activations from current `(x, z)`. This model is used for:

- Computing forward surprisal (precision calibration)
- Evaluating expected free energy of candidate policies

## State-specific decoding

`Layer2Agent` maintains `mu_params`: a `ParameterDict` mapping each state to its thoughtseed prior `μ_z(s)` (learnable). When decoding for a specific state:

```python
def decode_with_state(self, z_prime):
    z_blended = 0.1 * z_prime + 0.9 * self.vae.decode(self.vae.encode(z_prime))
    return self.vae.decode(z_blended)
```

This blends the raw input with a "round-trip" VAE reconstruction for stability.

## Perception: `infer_z_step()`

Combines bottom-up encoding with fixed-step VI refinement:

```python
# 1. Bottom-up encoding
z_recognition = self.infer_z_from_x(observed_networks)

# 2. VI refinement
z_posterior = self.update_posterior_z(
    current_state, activations, observed_networks, z_recognition
)
```

Returns both the refined posterior and the raw recognition output (for recognition loss).

## Variational Inference: `update_posterior_z()`

Two-step fixed-point iteration:

### Initialization

```
z_init = 0.5 · z_prev + 0.5 · z_rec              # Blend previous + recognition
z_init = π_w · z_init + (1 - π_w) · μ_z(s)        # Precision-weighted prior blend
```

where `π_w = precision_sensory` from the L2↔L3 blanket.

### VI loss (per step)

```
L = NLL(decode(z), x) + KL(z ‖ μ_z(s)) + π_w · MSE(z, z_rec) + (1 - π_w) · MSE(z, z_prev)
```

### Gradient step

```
z ← clamp(z - 0.2 · clip(∇L, -5, 5), CLIP_MIN, CLIP_MAX)
```

VI runs 2 steps. Result is detached from computation graph (not part of BPTT).

## VFE Computation: `compute_vfe()`

```
F = NLL_Bernoulli(decode(z), x) + KL_Bernoulli(z ‖ μ_z(s))
```

Returns scalar free energy for the current timestep.

## Policy Inference: `infer_pi()`

### Candidate generation

```
candidates = [current_state] + [other_state_1, ..., other_state_3]
```

### Step 1: Dwell hazard

```
dwell_progress = blanket_l1l2.sensory_states.get('dwell_progress', 0)
hazard = clamp(dwell_progress², 0, 1)
```

### Step 2: Policy prior

```
log_prior[stay] = log(max(ε, 1 - hazard))
log_prior[s'] = log(max(ε, hazard · P(s' | s)))
```

### Step 3: Expected free energy (G)

For each candidate state `s_c`:

```
mu_z_c = μ_z(s_c)                           # Target thoughtseeds
C_s = decode(mu_z_c)                         # Preferred observation
x_pred = forward_model(x_current, mu_z_c)    # Predicted observation
G(s_c) = KL(x_pred ‖ C_s) + H(x_pred)       # Risk + ambiguity
```

G values are Z-score normalized across candidates.

### Step 4: Policy posterior

```
q(π) = softmax(log_prior - γ · G)
```

### Step 5: Policy precision

```
γ_new = 1 - H(q(π)) / log(N_π)
```

Two-pass: compute q(π) → update γ → recompute q(π).

### Step 6: Action target

```
μ_action = Σ_π q(π) · μ_z(s_π)                     # Weighted thoughtseed target
μ_action = (1 - hazard) · μ_current + hazard · μ_action  # Hazard blend
mu_x = decode_with_state(μ_action)                  # Back to network space
```

### Output prescription

Returns dict with:

- `mu_x`: Target network activations for L1
- `policy_drive`: Max off-diagonal posterior value
- `policy_confidence`: `1 - H(q(π)) / log(N_π)`
- `precision_gain`: `fuse_precision_logit(confidence, sensory_precision)`
- `noise_reduction`: Same as `precision_gain`

## Key Methods

| Method | Returns | Description |
|--------|---------|-------------|
| `infer_z_from_x(nets)` | z tensor | Bottom-up VAE encoding |
| `update_posterior_z(...)` | z tensor | Fixed-step VI refinement |
| `infer_z_step(...)` | z, z_rec | Combined perception + VI |
| `compute_vfe(...)` | F scalar | Variational free energy |
| `infer_pi(z, state)` | dict | Full policy inference → prescription |
| `decode_with_state(z)` | x tensor | Stabilized decoding |
