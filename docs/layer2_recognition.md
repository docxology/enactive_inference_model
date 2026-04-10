# Layer 2: Recognition Agent

> VAE-based perception, variational inference, forward prediction, and policy selection.

**Source**: [`model/l2_recognition.py`](../model/l2_recognition.py)  
**Classes**: `ThoughtseedModel(nn.Module)`, `MeditationVAE` (alias), `Layer2Agent(nn.Module)`

---

## Overview

Layer 2 is the **attentional agent** performing perception-action loops:

1. **Perceive**: Encode 4 network activations → 5 thoughtseeds (VAE)
2. **Refine**: Update beliefs via fixed-step variational inference
3. **Evaluate**: Score candidate policies via expected free energy
4. **Act**: Prescribe `mu_x` (target network activations) and `policy_state_probs` for Layer 1; the trainer may blend `mu_x` with state attractors using meta-awareness

## Recognition model (`ThoughtseedModel` / `MeditationVAE`)

### Encoder (recognition model)

```
Linear(4 → 32) → ReLU
Linear(32 → 32) → ReLU
Linear(32 → 5) → LayerNorm(5)
Sigmoid
```

Maps network activations to independent thoughtseed strengths in `[0,1]`.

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

## State-conditioned priors

`Layer2Agent` holds frozen `mu_params[state]` tensors from `THOUGHTSEED_STATE_PRIORS` for VI and state-belief distance scoring.

## Perception: `infer_z_step(current_state, activations)`

Combines OU prior dynamics, bottom-up encoding, and fixed-step VI:

- Returns `(z_posterior, z_recognition, z_prior)` tensors.

Use `infer_z_from_x()` when only the encoder output is needed (reads `blanket_l1l2.sensory_states`).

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

### `action_from_policy` output

Used by the trainer after `select_policy`:

- `selected_action_mu`, `mu_x`, `policy_state_probs`

The compatibility helper `infer_pi(z, state)` adds `precision_gain` and `policy_confidence` for tests/legacy callers; the main pipeline uses `evaluate_policies` + `action_from_policy`.

## Key methods

| Method | Returns | Description |
|--------|---------|-------------|
| `infer_z_from_x()` | z tensor | Encode current blanket sensory networks |
| `update_posterior_z(...)` | z tensor | Fixed-step VI |
| `infer_z_step(state, activations)` | 3 tensors | Posterior, recognition, OU prior |
| `compute_vfe(...)` | scalar | VFE for VI / M-step |
| `evaluate_policies` | dict | Candidates, priors, `g_vals`, EFE stats |
| `action_from_policy` | dict | Decoded `mu_x` and policy masses |
| `infer_pi(z, state)` | dict | Thin wrapper for quick policy + decode |
| `decode_with_state(z)` | x tensor | Decoder to networks |
