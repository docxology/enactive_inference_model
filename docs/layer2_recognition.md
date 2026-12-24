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

Two-step fixed-point iteration using the state-conditioned prior:

### Initialization

```
z_init = π_w · z_recognition + (1 - π_w) · z_prior
```

where `z_recognition = clamp(encode(x))`, `z_prior` is a single OU step from the previous thoughtseeds toward `μ_z(s)`, and `π_w = precision_sensory` from the L2↔L3 blanket.

### VI loss (per step)

```
L = π_w · MSE(decode(z), x) + MSE(z, μ_z(s))
```

The state-conditioned prior is clamped to `[CLIP_MIN, CLIP_MAX]`.

### Gradient step

```
z ← clamp(z - VI_LR · clip(∇_z L, -GRAD_CLIP, GRAD_CLIP), CLIP_MIN, CLIP_MAX)
```

`VI_STEPS = 2`, `VI_LR = 0.2`, `GRAD_CLIP = 5.0`. The result is detached from the computation graph (not part of BPTT).

## VFE Computation: `compute_vfe()`

```
F = π_w · MSE(decode(z), x) + MSE(z, μ_z(s))
```

Returns a scalar free energy for the current timestep (`recon_error` and `prior_error`, both MSE).

## Policy Inference: `evaluate_policies()` / `select_policy()`

`evaluate_policies(current_state, state_belief)` returns candidate states, dwell priors, EFE costs `g_vals`, and candidate prior vectors. Policy selection itself happens in Layer 3 (`select_policy`), so meta-awareness enters as the policy precision.

### Candidate generation

```
candidates = [current_state] + [other states in STATES order]
```

`get_policy_candidate_order()` and `get_exit_transition_probs()` provide the ordering and exit probabilities.

### Step 1: Dwell hazard

```
dwell_progress = blanket_l1l2.sensory_states.get('dwell_progress', 0)
hazard = clip_probability(dwell_progress ** 2)
```

### Step 2: Policy prior

```
prior[stay] = max(EPS, 1 - hazard)
prior[s']   = max(EPS, hazard * P(s' | current_state))
```

### Step 3: Expected free energy (G)

For each candidate state `s_c`:

```
x_pred = forward_model(x_current, μ_z(s_c))
x_pref = decode(μ_z(s_c))

G_prag(s_c) = mean((x_pred - x_pref) ** 2)
I_epi(s_c)  = H(q(s | z_current)) - H(q(s | encode(x_pred)))
```

Both term vectors are z-score normalized across candidates (`normalize_scores`):

```
G(s_c) = normalize_scores(G_prag) - normalize_scores(I_epi)
```

### Step 4: Policy posterior (Layer 3)

```
log_prior = log(dwell_prior) + (1 - m_t) · log_habit_prior
γ_t = clip_probability(m_t)
q(π) ∝ exp(log_prior - γ_t · normalize_scores(G))
```

`m_t` is meta-awareness from L3 (`update_meta_awareness_from_conflict`).

### Step 5: Action target

```
μ_action = Σ_π q(π) · μ_z(s_π)      # posterior-weighted thoughtseed target
mu_x = decode(μ_action)              # back to network space
```

The trainer then blends the state attractor and policy target using meta-awareness before sending `mu_x` to L1:

```
mu_x_for_l1 = (1 - m_t) · μ_x(s_t) + m_t · mu_x
```

### `action_from_policy` output

Used by the trainer after `select_policy`:

- `selected_action_mu`, `mu_x`, `policy_state_probs`

The compatibility helper `infer_pi(z, state)` scores policies with `softmax(-G)` and adds `precision_gain` and `policy_confidence` for tests/legacy callers; the main pipeline uses `evaluate_policies` + `select_policy` + `action_from_policy`.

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
