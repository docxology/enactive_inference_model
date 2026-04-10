# AGENTS.md — Enactive Inference Model

> Development guidelines for AI agents and human contributors working on this codebase.

---

## Project Identity

**Repository**: `enactive_inference_model`
**Domain**: Computational neuroscience / Active Inference / Vipassana meditation modeling
**Language**: Python 3.9+
**Framework**: PyTorch (neural network components), NumPy (numerical), Matplotlib/Seaborn (visualization)
**Version**: 1.0.0 (see `__init__.py`)

---

## Architecture Overview

This is a **3-layer hierarchical active inference model** implementing the Thoughtseeds Framework:

```
Layer 3 (Metacognition)  ←→  Markov Blanket L2↔L3  ←→  Layer 2 (Recognition)  ←→  Markov Blanket L1↔L2  ←→  Layer 1 (Generative Process)
```

| Layer | Module | Class | Role |
|:---:|--------|-------|------|
| L1 | `model/l1_generative_process.py` | `Layer1Process` | MVOU brain network dynamics with state-dependent coupling |
| L2 | `model/l2_recognition.py` | `Layer2Agent`, `MeditationVAE` | VAE encoder/decoder + forward model + policy inference |
| L3 | `model/l3_metacognition.py` | `Layer3Monitor` | Meta-awareness from weighted thoughtseeds |
| — | `model/markov_blankets.py` | `MarkovBlanket`, `MarkovBlanketL1L2`, `MarkovBlanketL2L3` | Sensory/active state interfaces |
| — | `model/training_loop.py` | `MeditationTrainer` | BPTT orchestrator with loss balancing |

---

## Package Structure

```
enactive_inference_model/
├── model/              # Core hierarchical model (5 files, ~1130 lines)
├── utils/              # Configuration + math utilities (2 files, ~356 lines)
├── viz/                # Visualization modules (8 files, ~970 lines)
├── data/               # Training outputs (JSON)
├── figures/            # Generated figures (PDF/JPG)
├── run_enactive_inference.py   # CLI entry point
├── __init__.py         # Package-level exports
└── requirements.txt    # Dependencies
```

---

## Critical Invariants

### Never Mock or Fake

All methods must use **real implementations**. No mock objects, stub functions, or fake data generators. Every function must be fully functional and produce real outputs.

### Numerical Stability

- All probability values are clamped to `[CLIP_MIN, CLIP_MAX]` (default: `[0.05, 0.9]`)
- Log-probability inputs use `clamp_for_log(x, EPS)` to avoid `log(0)`
- `EPS = 1e-6` is the global epsilon (defined in `utils/config.py`)
- Softmax uses max-subtraction for numerical stability
- Forward weight `w_fwd` is clamped to `[0.5, 2.0]`
- Gradient clipping at `max_norm=1.0` in BPTT

### Tensor Conventions

- Network activations `x ∈ ℝ⁴` ordered as `[DMN, VAN, DAN, FPN]`
- Thoughtseed activations `z ∈ [0,1]⁵` ordered as `[attend_breath, pain_discomfort, pending_tasks, aha_moment, equanimity]`
- Use `networks_to_tensor()` from `utils/math_utils.py` to convert dict → tensor
- Use `to_float()` for any scalar extraction from tensors

### State Names

Always use full internal names, never abbreviations in code:

- `'breath_focus'`, `'mind_wandering'`, `'meta_awareness'`, `'redirect_attention'`
- Abbreviations (BF, MW, MA, RA) are for display only (see `viz/plotting_utils.py`)

---

## Module Details

### `utils/config.py` — Central Configuration

All model constants live here. Key sections:

- `STATES`, `NETWORKS`, `THOUGHTSEEDS` — ordered lists (order matters for tensor alignment)
- `THETA_BASE` — off-diagonal entries of MVOU coupling matrix per state
- `NETWORK_PROFILES` — state × experience-level attractor means
- `DWELL_TIMES` — min/max dwell ranges (seconds) per state and level
- `STATE_TRANSITION_PROBS` — exit transition priors (exclude self-transitions)
- `THOUGHTSEED_STATE_PRIORS` — thoughtseed activation baselines per state
- `META_THOUGHTSEED_WEIGHTS` — state-dependent weighting for meta-awareness computation
- `LEARNING_RATES` — expert: 0.02, novice: 0.01

**Important**: Theta coupling: positive = inhibition, negative = synergy.

### `utils/math_utils.py` — Mathematical Primitives

Core functions for the active inference math:

- `bernoulli_kl(q, p, eps)` — elementwise Bernoulli KL divergence (mean over dims)
- `bernoulli_nll(x_hat, x, eps)` — Bernoulli negative log-likelihood
- `bernoulli_entropy(p, eps)` — Bernoulli entropy
- `precision_from_surprisal(s, eps)` — `exp(-s)` clamped to [0,1]
- `fuse_precision_logit(base, meta, eps)` — logit-space fusion of two precision signals
- `policy_posterior(log_prior, g_vals, gamma)` — `softmax(log_prior - gamma * G)`
- `policy_precision(pi, eps)` — `1 - H(q(π)) / log(N_π)`
- `networks_to_tensor(dict, networks, device)` — ordered dict → stacked tensor

### `model/l1_generative_process.py` — Layer 1

`Layer1Process(nn.Module)`:

- MVOU dynamics with Euler integration (2 substeps)
- State machine with dwell-based transitions
- Responds to L2 active states: `mu_x`, `precision_gain`, `noise_reduction`, `policy_drive`
- Expert-specific Theta modifications (BF diagonal boost, RA inhibition, MA synergy)
- `MAX_STIFFNESS = 2.5` prevents numerical blowup

### `model/l2_recognition.py` — Layer 2

`MeditationVAE(nn.Module)`:

- 3-layer encoder/decoder (4↔32↔32↔5) with Sigmoid output
- Forward dynamics model (9→32→32→4) with Sigmoid output

`Layer2Agent(nn.Module)`:

- `infer_z_from_x()` — bottom-up encoding
- `update_posterior_z()` — fixed-step VI (2 steps, lr=0.2)
- `infer_z_step()` — combined recognition + VI
- `compute_vfe()` — variational free energy
- `infer_pi()` — EFE-based policy inference with hazard-modulated action targeting

### `model/l3_metacognition.py` — Layer 3

`Layer3Monitor(nn.Module)`:

- Computes meta-awareness as weighted sum of thoughtseeds
- EMA smoothing (α=0.1) on meta-awareness
- Writes `meta_awareness` to L2↔L3 blanket sensory states

### `model/markov_blankets.py` — Interfaces

`MarkovBlanket` (base): dict-based sensory/active states with optional EMA smoothing.

- `MarkovBlanketL1L2`: Networks → L2 (sensory), policy → L1 (active)
- `MarkovBlanketL2L3`: Meta-awareness from L3 (sensory), precision → L2 (active)
  - Defaults: `precision_sensory=0.5`, `policy_precision=1.0`

### `model/training_loop.py` — BPTT Orchestrator

`MeditationTrainer`:

- 50-step BPTT windows with gradient accumulation
- Auto-balanced forward weight via EMA ratio (`fw_min=0.5`, `fw_max=2.0`)
- Recognition loss: full weight for expert, weak weight for novice (`lr_novice / lr_expert`)
- Diagnostic logging every 500 steps
- JSON serialization of full trajectory
- `train_meditation()` convenience wrapper

### `viz/` — Visualization Package

| Module | Function | Figure |
|--------|----------|--------|
| `convergence.py` | `plot_convergence()` | FigS1: rolling loss + state occupancy |
| `radar_plot.py` | `plot_comparison()` | Fig2a: radar network profiles |
| `diagnostics.py` | `plot_fe_and_dwell()` | Fig2b: dwell bars + Welch's t-test |
| `diagnostics.py` | `plot_transitions()` | Fig2c: transition heatmaps |
| `hierarchy.py` | `plot_hierarchy()` | Fig3a/b: 3-layer dynamics |
| `attractors.py` | `plot_attractor_pca()` | Fig4: PCA trajectories |
| `analysis.py` | `compute_metrics()`, `print_summary()` | Summary statistics |
| `analysis_utils.py` | `get_tail_window()`, etc. | Tail-window data extraction |
| `plotting_utils.py` | `set_plot_style()`, `save_figure()` | Shared constants, colors, style |

**Tail window**: Last 2000 steps (`TAIL_STEPS`) for converged-behavior analysis.

---

## Development Guidelines

### Adding a New State

1. Add to `STATES` list in `config.py` (order matters)
2. Add entries in `NETWORK_PROFILES`, `DWELL_TIMES`, `STATE_TRANSITION_PROBS`, `THOUGHTSEED_STATE_PRIORS`, `META_THOUGHTSEED_WEIGHTS`, `THETA_BASE`
3. Add display name in `viz/plotting_utils.py` (`STATE_DISPLAY_NAMES`, `STATE_SHORT_NAMES`, `STATE_COLORS`)

### Adding a New Network

1. Add to `NETWORKS` list in `config.py` (extends tensor dimension)
2. Update all `NETWORK_PROFILES` entries
3. Update all `THETA_BASE` coupling entries
4. Update `NETWORK_COLORS` in `viz/plotting_utils.py`
5. VAE input_dim will auto-adjust via `len(NETWORKS)`

### Adding a New Thoughtseed

1. Add to `THOUGHTSEEDS` list in `config.py` (extends latent dimension)
2. Update all `THOUGHTSEED_STATE_PRIORS` entries
3. Update `META_THOUGHTSEED_WEIGHTS` if relevant to meta-awareness
4. Update `THOUGHTSEED_COLORS` in `viz/plotting_utils.py`
5. VAE latent_dim will auto-adjust via `len(THOUGHTSEEDS)`

### Modifying Loss Functions

- VFE terms are in `Layer2Agent.compute_vfe()` (`l2_recognition.py`)
- Forward prediction error computed in `MeditationTrainer.step()` (`training_loop.py`)
- Recognition loss computed in `MeditationTrainer.step()` (`training_loop.py`)
- Auto-balanced forward weight ratio in `_loss_balance` dict

### Visualization

- All plots must use `set_plot_style()` and `save_figure()` from `plotting_utils.py`
- Publication quality: 300 DPI, tight bounding box, DejaVu Sans font
- State colors are standardized in `STATE_COLORS` dict

---

## Data Flow (Single Timestep)

```
1. L1.update(active_states)         → network_acts, state
2. Blanket L1→L2 sensory update     → network_acts + dwell_progress
3. Forward prediction error          → precision_base = exp(-S_forward)
4. L2.infer_z_step()                → z_posterior, z_recognition
5. L2.compute_vfe()                 → free_energy
6. L3.update_meta_awareness()       → meta_awareness
7. fuse_precision_logit()           → precision_sensory (L3→L2)
8. L2.infer_pi()                    → policy prescription
9. Blanket L2→L1 active update      → mu_x, policy_drive, etc.
10. Accumulate step_loss (F + w_fwd·S + α_rec·L_rec)
```

---

## Reproducibility

- Seed both `torch.manual_seed(seed)` and `np.random.seed(seed)`
- L1 uses its own `np.random.RandomState(seed)` for dwell/transition sampling
- The `reseed_rng` flag in `MeditationTrainer.train()` enables isolated re-seeding

---

## Entry Points

| Path | Purpose |
|------|---------|
| `python run_enactive_inference.py run` | Train both phenotypes + generate all plots |
| `python run_enactive_inference.py plot` | Regenerate plots from saved JSON |
| `from model.training_loop import train_meditation` | Programmatic training API |
| `from viz.analysis import compute_metrics` | Compute summary metrics from results |
