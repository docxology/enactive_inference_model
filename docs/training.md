# Training Loop

> BPTT orchestration, loss balancing, and gradient management.

**Source**: `model/training_loop.py`
**Class**: `MeditationTrainer`
**Convenience**: `train_meditation()` function

---

## Overview

The training loop coordinates all three layers, accumulates losses over BPTT windows, and manages gradients. It acts as the **orchestrator** that connects the individual layers through their Markov blankets.

## MeditationTrainer

### Constructor

```python
MeditationTrainer(experience_level='expert', seed=42)
```

Creates:

- `Layer1Process` (MVOU generative process)
- `Layer2Agent` (VAE + policy)
- `Layer3Monitor` (meta-awareness)
- `MarkovBlanketL1L2` (ema_beta=0.8)
- `MarkovBlanketL2L3` (no smoothing)
- `Adam` optimizer (only L2 parameters are learned)

### Loss balance state (`_loss_balance`)

```python
{
    'fe_ema': None,        # Running mean of free energy
    'fpe_ema': None,       # Running mean of forward prediction error
    'ratio_ema': None,     # Running mean of balance ratio
    'forward_weight': 1.0, # Current w_fwd (auto-adjusted)
    'ema_beta': 0.99,      # EMA smoothing factor
    'fw_min': 0.5,         # Min forward weight
    'fw_max': 2.0,         # Max forward weight
}
```

## Single Step: `step()`

Each timestep executes in this order:

| # | Action | Code |
|:-:|--------|------|
| 1 | L1 update (MVOU + state transition) | `l1.update(blanket_l1l2.active_states)` |
| 2 | Write sensory states to L1↔L2 blanket | `blanket_l1l2.update_sensory_states(...)` |
| 3 | Forward prediction error (if t > 0) | `vae.predict_next()` → `bernoulli_nll()` |
| 4 | Base precision from surprisal | `precision_from_surprisal(fpe)` |
| 5 | L2 perception + VI | `agent.infer_z_step()` → detach |
| 6 | L2 VFE computation | `agent.compute_vfe()` |
| 7 | L3 meta-awareness update | `monitor.update_meta_awareness()` |
| 8 | Precision fusion (base + meta) | `fuse_precision_logit()` |
| 9 | Policy inference | `agent.infer_pi()` |
| 10 | Write active states to L1↔L2 blanket | `blanket_l1l2.update_active_states(prescription)` |
| 11 | Auto-balance forward weight | EMA ratio of F / S_forward |
| 12 | Compute step loss | `F + w_fwd · S + α_rec · L_rec` |
| 13 | Log diagnostics (every 500 steps) | Print state, F, loss, meta |

## BPTT: `train()`

```python
def train(self, timesteps=10000, bptt_steps=50,
          enable_learning=True, reseed_rng=True, run_seed=42)
```

### Training loop structure

```
for each window of 50 steps:
    optimizer.zero_grad()

    window_loss = 0
    for step in window:
        step_loss += step()        # accumulate within window

    if enable_learning:
        window_loss.backward()     # backprop through 50-step graph
        clip_grad_norm_(params, max_norm=1.0)
        optimizer.step()

    detach_all_states()            # BPTT truncation boundary
```

### Gradient clipping

`torch.nn.utils.clip_grad_norm_(self.agent.parameters(), max_norm=1.0)`

Prevents gradient explosions that can occur from deep unrolling.

### State detachment

After each window, all tensor states are detached from the computation graph:

- `activations = activations.detach()`
- `x_pred_current = x_pred_current.detach()`
- L1 internal state is detached

This creates a truncated BPTT with fixed 50-step windows.

## Auto-balanced Forward Weight

The forward prediction error loss is balanced relative to free energy:

```python
beta = 0.99
fe_ema = beta * fe_ema + (1 - beta) * F_current
fpe_ema = beta * fpe_ema + (1 - beta) * S_current
ratio = fe_ema / (fpe_ema + EPS)
ratio_ema = beta * ratio_ema + (1 - beta) * ratio
w_fwd = clamp(ratio_ema, 0.5, 2.0)
```

This ensures the forward prediction loss stays on a similar scale to VFE regardless of training dynamics.

## Recognition Loss

For amortized inference convergence:

```
L_rec = MSE(Encoder(x_observed), z_VI_optimized)
```

This trains the encoder to output the VI-optimized posterior directly, avoiding the need for iterative VI at test time.

### Weight by phenotype

- **Expert**: `α_rec = 1.0` (full recognition training)
- **Novice**: `α_rec = lr_novice / lr_expert = 0.5` (weak recognition)

This reflects that expert meditators develop strong "amortized" recognition patterns, while novices rely more on iterative inference.

## Result Packaging

`_package_results()` serializes:

- Full trajectory histories (state, networks, thoughtseeds, meta-awareness, free energy, loss)
- Summary statistics (avg_dwell_times, transition_matrix, avg_action_errors)
- Threshold-based transitions list (timestamped state changes)
- Final free energy value

Saved as JSON to `data/training_results_{level}_seed{seed}.json`.

## Convenience Function

```python
def train_meditation(experience_level='expert', timesteps=10000,
                     seed=42, save_results=True, output_dir='data/')
```

Creates a `MeditationTrainer`, runs training, optionally saves results, and returns the results dict.
