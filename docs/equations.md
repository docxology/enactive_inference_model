# Mathematical Reference

> Complete equation reference for the Enactive Inference Model.

All equations below describe the active implementation and map directly to code in `model/` and `utils/math_utils.py`.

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
| `σ` | scalar | `sqrt(NOISE_LEVEL)` (`NOISE_LEVEL = 0.002`) | MVOU process noise standard deviation |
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
    diffusion = N(0,1) · sqrt(NOISE_LEVEL) · √(dt_sub)
    x = clamp(x + drift + diffusion, CLIP_MIN, CLIP_MAX)
```

### Coupling matrix construction

```python
# Code: l1_generative_process.py, Layer1Process._get_coupling()
Θ(s) = diag(base_diag) + off_diagonal(THETA_BASE[s])
```

- `base_diag = THETA_MW_DIAG = 0.50` for `mind_wandering`; `THETA_DEFAULT_DIAG = 0.15` for all other states
- Expert modification (`phenotype.theta_boost`):
  - `breath_focus`: `Θ += THETA_BOOST_BF · I` (`THETA_BOOST_BF = 0.4`)
- Phenotype scaling: `Θ ← phenotype.theta_scale · Θ` (expert `1.1`, novice `1.0`)
- Clamped via `_clamp_theta()`: rows with off-diagonal absolute sum above `MAX_STIFFNESS - 0.1` are scaled down, then diagonal dominance is enforced with `final_diag = clamp(max(diag, row_off_abs_sum + 0.1), max=MAX_STIFFNESS)`

### Theta semantics

- **Positive** off-diagonal: inhibition (one network suppresses another)
- **Negative** off-diagonal: synergy (networks co-activate)

---

## Layer 2: Variational Free Energy (Eq. 2)

```
F(z) = π_w · MSE(decode(z), x) + MSE(z, μ_z(s))
```

- `π_w = precision_sensory` is clipped to `[CLIP_MIN, CLIP_MAX]` in `Layer2Agent._precision_sensory()`
- `decode(z)` is `ThoughtseedModel.decoder` followed by a `[0, 1]` clamp
- Both terms are MSE: `recon_error()` and `prior_error()` in `utils/math_utils.py`

```python
# Code: l2_recognition.py, Layer2Agent.compute_vfe()
recon_loss = precision * recon_error(recon_x, observed_x)
prior_match = prior_error(z, prior_target)
return recon_loss + prior_match
```

---

## Layer 2: Variational Inference (Eq. 3)

### Initialization

```
z_init = π_w · z_recognition + (1 - π_w) · z_prior
```

`z_recognition` is the clamped encoder output `encode(x)`; `z_prior` is a single OU step from the previous thoughtseeds toward `μ_z(s)`. The VI objective itself uses the state-conditioned prior `state_prior = clamp(μ_z(s))`.

### Fixed-step VI (2 steps, lr = 0.2)

```
L(z) = π_w · MSE(decode(z), x) + MSE(z, μ_z(s))

z ← clamp(z - VI_LR · clip(∇_z L, -GRAD_CLIP, GRAD_CLIP), CLIP_MIN, CLIP_MAX)
```

- `VI_STEPS = 2`, `VI_LR = 0.2`, `GRAD_CLIP = 5.0`
- `∇_z L` is computed with `torch.autograd.grad`
- VI is not part of the BPTT gradient flow (`z` is detached after VI)

```python
# Code: l2_recognition.py, Layer2Agent.update_posterior_z()
```

---

## Layer 2: Forward Surprisal and Precision (Eq. 4)

### Forward prediction

```
x_pred = f(x_{t-1}, a_{t-1})
S_forward = MSE(x_pred, x_t)
```

`f` is `ThoughtseedModel.predict_next`, taking current networks and the action target `a` (the policy-weighted thoughtseed vector from the previous step).

### Precision from forward surprisal

```python
# Code: training_loop.py, MeditationTrainer._e_step()
# EMA of the forward error (sigma_fwd^2)
sigma_fwd2 ← (1 - α) · sigma_fwd2 + α · S_forward
precision_base = exp(-S_forward / (sigma_fwd2 + EPS))
precision_sensory = clip(precision_base, CLIP_MIN, CLIP_MAX)
```

with `α = clip(DEFAULT_DT / PRECISION_TAU, 0, 1)` (`PRECISION_TAU = BPTT_STEPS · DEFAULT_DT`). `precision_sensory` is written to the L2→L3 blanket and consumed by VI and VFE. There is no separate meta-awareness logit fusion.

---

## Layer 2: Policy Inference

### Candidate policies

```python
# Code: utils/config.py, get_policy_candidate_order()
candidates = [current_state] + [all other states]
```

`N_π = |candidates| = len(STATES)`.

### Dwell hazard

```python
# Code: utils/config.py, _compute_dwell_prior in l2_recognition.py
h = clip_probability(dwell_progress ** 2)
```

### Policy prior

```
E(stay) = max(ε, 1 - h)
E(s')   = max(ε, h · P(s' | s))
```

where `P(s' | s)` comes from `STATE_TRANSITION_PROBS[level][s]`, with an average exit probability fallback.

### Expected free energy (Eq. 5)

```python
# Code: l2_recognition.py, Layer2Agent._evaluate_efe()
G_prag(s_c) = mean((f(x, μ_z(s_c)) - decode(μ_z(s_c))) ** 2)
```

The epistemic term is the predicted reduction in state-belief entropy:

```
I_epi(s_c) = H(q(s | z_current)) - H(q(s | encode(x_pred)))
```

Both vectors are z-score normalized across candidates (`normalize_scores`) and combined:

```
G(π) = normalize_scores(G_prag) - normalize_scores(I_epi)
```

### Policy precision and posterior

```python
# Code: l3_metacognition.py, Layer3Monitor.select_policy()
log_prior = log(dwell_prior) + (1 - m_t) · log_habit_prior
γ_t = clip_probability(m_t)
q(π) ∝ exp(log_prior - γ_t · normalize_scores(G(π)))
```

`m_t` is meta-awareness from `update_meta_awareness_from_conflict` (see Layer 3). There is no two-pass entropy-based gamma.

### Action target

```python
# Code: l2_recognition.py, _select_attractor / action_from_policy
μ_action = Σ_π q(π) · μ_z(s_π)
mu_x = decode(μ_action)
```

The trainer then blends the state attractor with the policy target using meta-awareness:

```python
# Code: training_loop.py, MeditationTrainer._e_step()
mu_x_for_l1 = (1 - m_t) · μ_x(s) + m_t · mu_x
```

---

## Layer 3: Meta-Awareness

Meta-awareness is a **policy–habit conflict** signal, not a config-weighted sum of thoughtseeds.

### Conflict target (schematic)

```text
q_evidence ∝ softmax(−G̃(π))          # evidence-only posterior
q_habit ∝ exp(log_habit)               # belief-weighted habit prior
KL = KL(q_evidence ‖ q_habit)
raw_conflict = 1 − exp(−KL)
```

### Thoughtseed ignition gate

From `thoughtseed_activations` on the L2→L3 blanket, an ignition score combines `aha_moment`, `equanimity`, and distractors (`pain_discomfort`, `pending_tasks`): `max(0, aha + equanimity - max(pain, pending))`. The clipped gate scales `raw_conflict`.

### OU smoothing

```python
# Code: l3_metacognition.py — _ou_update_meta()
# Ornstein–Uhlenbeck-style relaxation of meta_awareness toward the gated conflict target,
# with ambient floor CLIP_MIN.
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

`BPTT_STEPS = 25` (`utils/config.py`). Each window runs `steps_to_run` E-steps, one M-step on the buffer, then detaches recurrent state. With `train_steps = TRAIN_STEPS`, learning runs only for windows wholly inside the train phase (`t_start + steps_to_run <= train_steps`).

```
for each window of BPTT_STEPS steps:
    E-step: accumulate detached buffer entries
    M-step: window_loss.backward(); clip_grad; optimizer.step()
    detach L1/L2 recurrent tensors at boundary
```

---

## Code Map

| Concept | Function / constant |
|---------|---------------------|
| L1 MVOU step and clamping | `Layer1Process.update`, `_clamp_theta` |
| L1 coupling matrix | `Layer1Process._get_coupling`, `THETA_BASE`, `THETA_BOOST_BF` |
| L2 encoder/decoder/forward model | `ThoughtseedModel` (`encode`, `decode`, `predict_next`) |
| VI initialization and loop | `Layer2Agent._init_vi_state`, `update_posterior_z` |
| VFE | `Layer2Agent.compute_vfe`, `recon_error`, `prior_error` |
| Forward surprisal precision | `MeditationTrainer._e_step`, `forward_error` |
| EFE and policy priors | `Layer2Agent._evaluate_efe`, `_compute_dwell_prior` |
| Policy posterior and habit | `Layer3Monitor.select_policy`, `_habit_log_prior` |
| Meta-awareness | `Layer3Monitor.update_meta_awareness_from_conflict`, `_ou_update_meta` |
| M-step window loss | `MeditationTrainer._m_step`, `_run_m_step_window` |
