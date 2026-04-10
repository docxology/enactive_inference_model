# Mathematical Reference

> Complete equation reference for the Enactive Inference Model.

All equations reference the active inference literature and map directly to code implementations in `model/` and `utils/math_utils.py`.

---

## Notation

| Symbol | Domain | Code Location | Description |
|--------|--------|---------------|-------------|
| `x` | ℝ⁴, clipped [0.05, 0.9] | `Layer1Process.x` | Network activations [DMN, VAN, DAN, FPN] |
| `z` | [0, 1]⁵, clipped [0.05, 0.9] | `activations` in training loop | Thoughtseed activations |
| `s` | {BF, MW, MA, RA} | `current_state` | Meditation state |
| `μ_x(s)` | ℝ⁴ | `NETWORK_PROFILES[s][level]` | State-conditioned network attractor |
| `μ_z(s)` | [0, 1]⁵ | `THOUGHTSEED_STATE_PRIORS[s]` | State-conditioned thoughtseed prior |
| `Θ(s)` | ℝ⁴ˣ⁴ | `THETA_BASE[s]` + modifications | State-conditioned coupling matrix |
| `σ²` | scalar | `NOISE_LEVEL = 0.002` | MVOU process noise variance |
| `ε` | scalar | `EPS = 1e-6` | Numerical stability epsilon |
| `dt` | scalar | `DEFAULT_DT = 0.2` (`utils/config.py`) | Integration timestep |

---

## Layer 1: MVOU Dynamics (Eq. 1)

### Continuous-time dynamics

```
dX = -Θ(s) · (X - μ_x(s)) · dt + σ · dW
```

### Euler integration (2 substeps)

```python
# Code: l1_generative_process.py, Layer1Process.update()
dt_sub = dt / N_SUBSTEPS        # N_SUBSTEPS = 2
for _ in range(N_SUBSTEPS):
    drift = -Θ(s) · (x - μ) · dt_sub
    diffusion = N(0,1) · σ · √(dt_sub)
    x = clamp(x + drift + diffusion, CLIP_MIN, CLIP_MAX)
```

### Coupling matrix construction

```
Θ(s) = diag(base_diag) + off_diagonal(THETA_BASE[s])
```

- `base_diag = 0.50` for mind_wandering, `0.15` for all other states
- Expert modifications:
  - BF: `Θ += 0.4 · I` (stronger self-stabilization)
  - RA: DMN-DAN entries × 1.5 (amplified inhibition)
  - MA: VAN-FPN entries × 1.4 (amplified synergy)
- Clamped via `_clamp_theta()`: off-diagonal sum ≤ MAX_STIFFNESS − 0.1, diagonal dominance enforced

### Theta semantics

- **Positive** off-diagonal: inhibition (one network suppresses another)
- **Negative** off-diagonal: synergy (networks co-activate)

---

## Layer 2: Variational Free Energy (Eq. 2)

### VFE per timestep

```
F(z) = NLL_Bernoulli(decode(z), x) + KL_Bernoulli(z ‖ μ_z(s))
```

### Bernoulli NLL

```python
# Code: math_utils.py, bernoulli_nll()
NLL = -mean(x · log(x̂) + (1-x) · log(1-x̂))
```

where `x̂ = clamp(decode(z), ε, 1-ε)`.

### Bernoulli KL

```python
# Code: math_utils.py, bernoulli_kl()
KL = mean(q · log(q/p) + (1-q) · log((1-q)/(1-p)))
```

where `q = clamp(z, ε, 1-ε)`, `p = clamp(μ_z(s), ε, 1-ε)`.

---

## Layer 2: Variational Inference (Eq. 3)

### Initialization

```
z_init = 0.5 · z_prev + 0.5 · z_rec
z_init = π_w · z_init + (1 - π_w) · μ_z(s)
```

where `π_w = clamp(precision_sensory, 0, 1)`.

### Fixed-step VI (2 steps, lr = 0.2)

```
L(z) = NLL(decode(z), x)
     + KL(z ‖ μ_z(s))
     + π_w · MSE(z, z_rec)       # sensory attraction
     + (1 - π_w) · MSE(z, z_prev)  # temporal smoothing

z ← clamp(z - 0.2 · ∇_z L, CLIP_MIN, CLIP_MAX)
```

Gradients clipped to [-5, 5]. VI is not part of the BPTT gradient flow (z is detached after VI).

---

## Layer 2: Forward Surprisal (Eq. 4)

### Forward prediction

```
x_pred = f(x_{t-1}, a_{t-1})
S_forward = NLL_Bernoulli(x_pred, x_t)
```

### Precision from surprisal

```python
# Code: math_utils.py, precision_from_surprisal()
precision_base = clamp(exp(-S_forward), 0, 1)
```

### Logit fusion with meta-awareness

```python
# Code: math_utils.py, fuse_precision_logit()
logit = log(b/(1-b)) + log(m/(1-m))
precision_sensory = sigmoid(logit) = 1 / (1 + exp(-logit))
```

Higher meta-awareness → higher sensory precision → more weight on bottom-up recognition.

---

## Layer 2: Policy Inference (Eq. 5–8)

### Candidate policies

```
candidates = [current_state] + [all other states]
N_π = |candidates| = 4
```

### Dwell hazard (Eq. 5)

```
h = clamp(dwell_progress², 0, 1)
```

### Policy prior

```
E(stay) = max(ε, 1 - h)
E(s') = max(ε, h · P(s' | s))
```

where `P(s' | s)` from `STATE_TRANSITION_PROBS[level][s]`.

### Expected free energy (Eq. 6)

```
C_s = decode(μ_z(candidate_state))       # preferred observation
x_pred = f(x_current, μ_z(candidate))    # predicted observation

G(π) = KL_Bernoulli(x_pred ‖ C_s)       # risk (divergence from preference)
     + H_Bernoulli(x_pred)               # ambiguity (uncertainty)
```

### Policy posterior (Eq. 7)

```
q(π) = softmax(log E(π) - γ · G_normalized(π))
```

where `G_normalized` is Z-score normalized across candidates.

### Policy precision (Eq. 8)

```
γ = clamp(1 - H(q(π)) / log(N_π), 0, 1)
```

Two-pass computation: first compute q(π) with previous γ, then update γ from H(q(π)), then recompute q(π).

### Action target

```
μ = Σ_π q(π) · μ_z(s_π)              # posterior-weighted target
μ = (1 - h) · μ_current + h · μ       # hazard-modulated blend
μ_x = decode(μ)                       # map to network space
```

---

## Layer 3: Meta-Awareness

Meta-awareness is a **policy–habit conflict** signal, not a config-weighted sum of thoughtseeds.

### Conflict target (schematic)

```text
q_evidence ∝ softmax(−G̃(π))          # evidence-only posterior
q_habit ∝ exp(log π_habit(π))         # belief-weighted habit prior
KL = KL(q_evidence ‖ q_habit)
raw_conflict = 1 − exp(−KL)
```

### Thoughtseed ignition gate

From `thoughtseed_activations` on the L2→L3 blanket, an ignition score combines `aha_moment`, `equanimity`, and distractors (`pain_discomfort`, `pending_tasks`). The gate scales `raw_conflict`.

### OU smoothing

```python
# Code: l3_metacognition.py — _ou_update_meta()
# Ornstein–Uhlenbeck-style relaxation of meta_awareness toward the gated conflict target.
```

See [`docs/layer3_metacognition.md`](layer3_metacognition.md) for the full call graph (`update_meta_awareness_from_conflict`, `select_policy`).

---

## Learning Objective

### Variational EM M-step (window loss)

Within each BPTT buffer, the trainer sums VFE, forward prediction error, and **adaptive** recognition loss:

```
rec_scale = (mean VFE over window) / (mean MSE(encoder(x), z*) over window)   # if rec_sum > 0
L_window = Σ_t [ VFE_t + S_fwd_t + rec_scale · L_rec_t ]
```

Gradients: `clip_grad_norm_(agent.parameters(), max_norm=1.0)`.

### BPTT windowing

`BPTT_STEPS = 25` (`utils/config.py`). Each window runs `steps_to_run` E-steps, one M-step on the buffer, then detaches recurrent state.

```
for each window of BPTT_STEPS steps:
    E-step: accumulate detached buffer entries
    M-step: window_loss.backward(); clip_grad; optimizer.step()
    detach L1/L2 recurrent tensors at boundary
```
