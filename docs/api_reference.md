# API Reference

> Public classes, functions, and their parameters.

---

## Entry Points

### CLI: `run_enactive_inference.py`

```bash
python run_enactive_inference.py run     # Train + plot
python run_enactive_inference.py plot    # Plot from saved data
```

### Programmatic: `train_meditation()`

```python
from model.training_loop import train_meditation

results = train_meditation(
    experience_level='expert',  # 'expert' or 'novice'
    timesteps=10000,            # number of simulation steps
    seed=42,                    # random seed
    save_results=True,          # save JSON to output_dir
    output_dir='data/'          # output directory
)
```

**Returns**: `dict` — Full training results (see [data_format.md](data_format.md))

---

## Model Classes

### `Layer1Process(experience_level, seed=42)`

**Module**: `model/l1_generative_process.py`

| Method | Signature | Returns |
|--------|-----------|---------|
| `update` | `(active_states: Dict) → Tuple[Dict[str, Tensor], str]` | (network_acts, current_state) |
| `reset` | `()` | None |

| Property | Type | Description |
|----------|------|-------------|
| `x` | Tensor (4,) | Current network activations |
| `current_state` | str | Current meditation state |
| `dwell_counter` | int | Steps in current state |

---

### `MeditationVAE(input_dim, latent_dim, hidden_dim=32)`

**Module**: `model/l2_recognition.py`

| Method | Signature | Returns |
|--------|-----------|---------|
| `encode` | `(x: Tensor) → Tensor` | Thoughtseed activations (latent_dim) |
| `decode` | `(z: Tensor) → Tensor` | Reconstructed networks (input_dim) |
| `predict_next` | `(x: Tensor, z: Tensor) → Tensor` | Predicted next networks (input_dim) |

---

### `Layer2Agent(experience_level, blanket_l1l2, blanket_l2l3)`

**Module**: `model/l2_recognition.py`

| Method | Signature | Returns |
|--------|-----------|---------|
| `infer_z_from_x` | `(observed_networks: Dict) → Tensor` | Raw encoder output |
| `update_posterior_z` | `(state, activations, nets, z_rec) → Tensor` | VI-refined posterior |
| `infer_z_step` | `(state, activations, nets) → Tuple[Tensor, Tensor]` | (z_posterior, z_recognition) |
| `compute_vfe` | `(state, activations, nets) → Tensor` | Scalar VFE |
| `infer_pi` | `(z: Tensor, state: str) → Dict` | Policy prescription |
| `decode_with_state` | `(z: Tensor) → Tensor` | Stabilized network decode |

| Property | Type | Description |
|----------|------|-------------|
| `vae` | `MeditationVAE` | VAE model |
| `mu_params` | `ParameterDict` | Learnable state-conditioned priors |

---

### `Layer3Monitor(blanket_l2l3)`

**Module**: `model/l3_metacognition.py`

| Method | Signature | Returns |
|--------|-----------|---------|
| `update_meta_awareness` | `(state: str, z: Tensor) → float` | Meta-awareness scalar |
| `reset` | `()` | None |

---

### `MeditationTrainer(experience_level='expert', seed=42)`

**Module**: `model/training_loop.py`

| Method | Signature | Returns |
|--------|-----------|---------|
| `train` | `(timesteps, bptt_steps, enable_learning, reseed_rng, run_seed) → Dict` | Training results |
| `step` | `(t: int) → Tensor` | Step loss |
| `reset_run_state` | `()` | None |

---

### `MarkovBlanket(sensory_keys, active_keys, ema_beta=None)`

**Module**: `model/markov_blankets.py`

| Method | Signature | Returns |
|--------|-----------|---------|
| `update_sensory_states` | `(new_states: Dict)` | None |
| `update_active_states` | `(new_states: Dict)` | None |
| `get_sensory_states` | `() → Dict` | Current sensory states |
| `get_active_states` | `() → Dict` | Current active states |
| `reset` | `()` | None |

---

## Utility Functions

### `utils/config.py`

| Function | Signature | Returns |
|----------|-----------|---------|
| `get_params` | `(experience_level: str) → Dict` | `{'learning_rate': float}` |
| `compute_meta_awareness` | `(state: str, z_dict: Dict) → float` | Weighted meta-awareness |

### `utils/math_utils.py`

| Function | Signature | Returns |
|----------|-----------|---------|
| `to_float` | `(x) → float` | Extract scalar |
| `clamp_for_log` | `(x, eps) → Tensor` | Clamp to [eps, 1-eps] |
| `clamp_activation` | `(x, lo, hi) → Tensor` | Clamp to [lo, hi] |
| `clip_probability` | `(x) → float` | Clamp to [0, 1] |
| `stable_softmax` | `(logits) → Tensor` | Max-subtracted softmax |
| `bernoulli_kl` | `(q, p, eps) → Tensor` | Mean Bernoulli KL |
| `bernoulli_nll` | `(x_hat, x, eps) → Tensor` | Mean Bernoulli NLL |
| `bernoulli_entropy` | `(p, eps) → Tensor` | Mean Bernoulli entropy |
| `precision_from_surprisal` | `(s, eps) → float` | exp(-s) clamped [0,1] |
| `fuse_precision_logit` | `(base, meta, eps) → float` | Logit-space fusion |
| `policy_posterior` | `(log_prior, g, gamma) → Tensor` | softmax(prior - γ·G) |
| `policy_precision` | `(pi, eps) → float` | 1 - H(π)/log(N) |
| `policy_confidence` | `(pi, eps) → float` | Same as precision |
| `networks_to_tensor` | `(net_dict, networks, device) → Tensor` | Ordered stacked tensor |

---

## Visualization Functions

See [visualization_api.md](visualization_api.md) for full details.

| Function | Module | Description |
|----------|--------|-------------|
| `plot_convergence` | `convergence.py` | Loss convergence + state occupancy |
| `plot_comparison` | `radar_plot.py` | Radar network profiles |
| `plot_fe_and_dwell` | `diagnostics.py` | Dwell time bars + significance |
| `plot_transitions` | `diagnostics.py` | Transition heatmaps |
| `plot_hierarchy` | `hierarchy.py` | 3-layer dynamics |
| `plot_attractor_pca` | `attractors.py` | PCA trajectories |
| `compute_metrics` | `analysis.py` | Summary metric computation |
| `print_summary` | `analysis.py` | Console summary output |
