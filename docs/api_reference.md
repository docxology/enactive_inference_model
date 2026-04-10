# API Reference

> Public classes, functions, and their parameters.

---

## Entry Points

### CLI: `run_enactive_inference.py`

```bash
python run_enactive_inference.py         # Train + plot (default command: run)
python run_enactive_inference.py run     # same as above
python run_enactive_inference.py plot    # Plot from saved data
```

### Programmatic training

```python
from model.training_loop import train_meditation, train_meditation_model
from model.phenotype import EXPERT_PHENOTYPE

# Results dict only (maps experience_level → phenotype)
results = train_meditation(
    experience_level="expert",
    timesteps=12000,
    train_steps=8000,
    seed=42,
    save_results=True,
    output_dir="data",
)

# Full control: phenotype + trainer handle
trainer, results = train_meditation_model(
    phenotype=EXPERT_PHENOTYPE,
    timesteps=12000,
    train_steps=8000,
    seed=42,
)
```

**Returns**: `dict` — see [data_format.md](data_format.md)

---

## Model Classes

### `Layer1Process(phenotype=None, seed=None, experience_level=None)`

**Module**: `model/l1_generative_process.py`

| Method | Summary |
|--------|---------|
| `update` | Step MVOU + state machine; consumes blanket active states |

Optional `experience_level` (`"expert"` / `"novice"`) selects `EXPERT_PHENOTYPE` / `NOVICE_PHENOTYPE` when `phenotype` is omitted.

---

### `ThoughtseedModel` / `MeditationVAE(input_dim, latent_dim, hidden_dim=32)`

**Module**: `model/l2_recognition.py` — `MeditationVAE` is an alias for `ThoughtseedModel`.

| Method | Summary |
|--------|---------|
| `encode` | Networks → thoughtseed strengths (sigmoid) |
| `decode` | Thoughtseeds → networks |
| `predict_next` | Concat(x, z) → next networks |

Encoder ends with `LayerNorm` on logits before sigmoid.

---

### `Layer2Agent(phenotype=None, blanket_l1l2=None, blanket_l2l3=None, experience_level=None)`

| Method | Summary |
|--------|---------|
| `infer_z_from_x` | Encode current L1→L2 sensory dict → `z` |
| `infer_z_step` | `(state, activations) → (z_post, z_rec, z_prior)` |
| `update_posterior_z` | VI refinement `(state, z_recognition, z_prior, observed_x)` |
| `compute_vfe` | `(state, z, observed_x_tensor, ...)` scalar loss |
| `evaluate_policies` | EFE costs + dwell priors + candidates |
| `action_from_policy` | Map `q(π)` to `mu_x`, `selected_action_mu`, `policy_state_probs` |
| `infer_pi` | Compatibility wrapper returning dict with `mu_x`, `precision_gain`, `policy_confidence` |
| `decode_with_state` | Decode thoughtseeds to networks |

| Property | Description |
|----------|-------------|
| `thoughtseed_model` | `ThoughtseedModel` module |
| `vae` | Same as `thoughtseed_model` |

---

### `Layer3Monitor(blanket_l2l3=None, bptt_steps=25)`

**Module**: `model/l3_metacognition.py`

| Method | Summary |
|--------|---------|
| `update_meta_awareness_from_conflict` | `(g_vals, state_belief, gate_belief=None) → float` |
| `select_policy` | `(g_vals, priors, state_belief, meta_precision) → q(π)` |
| `update_policy_state` | Habit prior EMA from E-step posteriors |
| `reset` | Clear monitor / optional preserve habit |

---

### `MeditationTrainer(phenotype=None, seed=42, experience_level=None)`

**Module**: `model/training_loop.py`

| Method | Summary |
|--------|---------|
| `train` | Run full trajectory (`train_steps` optional learning cutoff) |
| `save_results` | Write JSON under `output_dir` |
| `_reset_run_state` | Internal reset between runs |

There is no public per-step `step()` API in the lean trainer (variational EM is window-based).

---

### Markov blankets

**Module**: `model/markov_blankets.py`

Subclass constructors take no key lists — allowed keys are fixed per class. `MarkovBlanketL1L2`: sensory `DMN`…`FPN`, `dwell_progress`; active `mu_x`, `policy_state_probs`. `MarkovBlanketL2L3`: sensory `state_belief`, `policy_candidates`, `policy_priors`, `policy_costs`, `thoughtseed_activations`; active `precision_sensory`.

---

## Utility Functions

### `utils/config.py`

| Function | Returns |
|----------|---------|
| `get_policy_candidate_order(state)` | `[state, ...]` |
| `get_exit_transition_probs(level, state)` | Exit distribution dict |

### `utils/math_utils.py` (non-exhaustive)

`to_float`, `clip_probability`, `softmax`, `policy_posterior`, `normalize_scores`, `normalize_belief`, `belief_entropy`, `policy_entropy`, `clamp_activation`, `mse_error`, `networks_to_tensor`, `ou_step_scalar`, …

---

## Visualization

| Function | Module |
|----------|--------|
| `plot_convergence` | `viz/convergence.py` |
| `plot_comparison` | `viz/radar_plot.py` |
| `plot_fe_and_dwell`, `plot_transitions`, `compute_metrics`, `print_summary` | `viz/analysis_utils.py` (also `viz/analysis.py` for metrics) |
| `plot_hierarchy_continuous` | `viz/hierarchy.py` |
| `plot_attractor_pca` | `viz/attractors.py` |
