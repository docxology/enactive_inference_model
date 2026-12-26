# AGENTS.md — Enactive Inference Model

> Development guidelines for AI agents and human contributors working on this codebase.

---

## Project Identity

**Repository**: `enactive_inference_model`  
**Domain**: Computational neuroscience / Active Inference / Vipassana meditation modeling  
**Language**: Python 3.9+  
**Framework**: PyTorch (neural network components), NumPy (numerical), Matplotlib/Seaborn (visualization)  
**Version**: 1.0.0 (see [`__init__.py`](__init__.py))

---

## Architecture Overview

This is a **3-layer hierarchical active inference model** implementing the Thoughtseeds Framework:

```
Layer 3 (Metacognition)  ←→  Markov Blanket L2↔L3  ←→  Layer 2 (Recognition)  ←→  Markov Blanket L1↔L2  ←→  Layer 1 (Generative Process)
```

| Layer | Module | Class | Role |
|:---:|--------|-------|------|
| L1 | `model/l1_generative_process.py` | `Layer1Process` | MVOU brain network dynamics with state-dependent coupling |
| L2 | `model/l2_recognition.py` | `Layer2Agent`, `ThoughtseedModel` (`MeditationVAE` alias) | Encoder/decoder + forward model + EFE policy evaluation |
| L3 | `model/l3_metacognition.py` | `Layer3Monitor` | Policy–habit conflict meta-awareness; `select_policy` |
| — | `model/markov_blankets.py` | `MarkovBlanket`, `MarkovBlanketL1L2`, `MarkovBlanketL2L3` | Sensory/active state interfaces |
| — | `model/phenotype.py` | `PhenotypeConfig`, `EXPERT_PHENOTYPE`, `NOVICE_PHENOTYPE` | Per-phenotype learning and L1 scaling |
| — | `model/training_loop.py` | `MeditationTrainer`, `train_meditation_model`, `train_meditation` | Variational EM / BPTT orchestrator |

---

## Package Structure

```
enactive_inference_model/
├── model/                 # l1, l2, l3, markov_blankets, phenotype, training_loop
├── utils/                 # config.py, math_utils.py, extract_stats.py, __init__.py
├── viz/                   # analysis_utils, analysis, convergence, hierarchy, radar_plot, attractors, animations, plotting_utils
├── data/                  # Saved JSON trajectories
├── figures/               # Generated PDF figures
├── tests/                 # Pytest modules
├── run_enactive_inference.py
├── __init__.py
└── requirements.txt
```

---

## Critical Invariants

### Never Mock or Fake

All methods must use **real implementations**. No mock objects, stub functions, or fake data generators. Every function must be fully functional and produce real outputs.

### Numerical Stability

- Activations and probabilities use `CLIP_MIN` / `CLIP_MAX` from `utils/config.py` (default `[0.05, 0.9]` where applied)
- `EPS = 1e-6` is the global epsilon (`utils/config.py`)
- BPTT: `clip_grad_norm_(agent.parameters(), max_norm=1.0)` after each M-step

### Tensor Conventions

- Network activations `x ∈ ℝ⁴` ordered as `[DMN, VAN, DAN, FPN]`
- Thoughtseed activations `z ∈ [0,1]⁵` ordered as `[attend_breath, pain_discomfort, pending_tasks, aha_moment, equanimity]`
- Use `networks_to_tensor()` from `utils/math_utils.py` for dict → tensor
- Use `to_float()` for scalar extraction from tensors

### State Names

Always use full internal names in code:

- `'breath_focus'`, `'mind_wandering'`, `'meta_awareness'`, `'redirect_attention'`
- Abbreviations (BF, MW, MA, RA) are for display only (`viz/plotting_utils.py`)

---

## Module Details

### `utils/config.py`

- `STATES`, `NETWORKS`, `THOUGHTSEEDS`, `THETA_BASE`, `NETWORK_PROFILES`, `DWELL_TIMES`, `STATE_TRANSITION_PROBS`, `THOUGHTSEED_STATE_PRIORS`, `LEARNING_RATES`, `BPTT_STEPS`, `TRAIN_STEPS`, `EVAL_STEPS`, `PLOT_STEPS`, `TOTAL_STEPS`
- Helpers: `get_policy_candidate_order`, `get_exit_transition_probs`
- Theta: positive = inhibition, negative = synergy

### `utils/math_utils.py`

Lean set: `to_float`, `clip_probability`, `softmax`, `policy_posterior`, `normalize_scores`, `normalize_belief`, `belief_entropy`, `policy_entropy`, `clamp_activation`, `ou_step_scalar`, `mse_error`, `recon_error`, `prior_error`, `forward_error`, `networks_to_tensor`

### `model/l1_generative_process.py`

- MVOU dynamics, Euler integration (`N_SUBSTEPS = 2`)
- `MarkovBlanketL1L2` active: `mu_x`, `policy_state_probs`
- Constructor: `phenotype=` or `experience_level=` (`"expert"` / `"novice"`)

### `model/l2_recognition.py`

- `ThoughtseedModel`: encoder (with `LayerNorm` on logits), decoder, forward net
- `Layer2Agent`: `infer_z_step`, `compute_vfe`, `evaluate_policies`, `action_from_policy`; compatibility `infer_z_from_x`, `infer_pi`
- `MeditationVAE = ThoughtseedModel`

### `model/l3_metacognition.py`

- `update_meta_awareness_from_conflict`, `select_policy`, `update_policy_state`
- No `META_THOUGHTSEED_WEIGHTS` in config

### `model/markov_blankets.py`

- Strict key sets; `MarkovBlanketL2L3` default `precision_sensory=0.5` on reset

### `model/training_loop.py`

- `BPTT_STEPS` from config (25): E-step buffer then M-step
- `train_meditation_model(phenotype, ...)` returns `(trainer, results)`; `train_meditation(experience_level, ...)` returns `results` dict only

### `viz/`

| Module | Primary functions | Figures / role |
|--------|-------------------|----------------|
| `convergence.py` | `plot_convergence` | FigS1 |
| `radar_plot.py` | `plot_comparison` | `fig3a.pdf` |
| `analysis_utils.py` | `plot_fe_and_dwell`, `plot_transitions`, `prepare_tail_data`, `compute_metrics` | `fig3b.pdf`, `fig3c.pdf` |
| `hierarchy.py` | `plot_hierarchy_continuous` | `fig4a.pdf`, `fig4b.pdf` |
| `attractors.py` | `plot_attractor_pca` | `fig5.pdf` |
| `analysis.py` | re-exports `compute_metrics`, `print_summary` | summaries |
| `plotting_utils.py` | `set_plot_style`, `save_figure` | shared style |

Tail analysis length: `PLOT_STEPS` (2000); `viz/analysis_utils.TAIL_STEPS` aliases it.

---

## Development Guidelines

### Adding a New State

1. Add to `STATES` in `config.py` (order matters)
2. Extend `NETWORK_PROFILES`, `DWELL_TIMES`, `STATE_TRANSITION_PROBS`, `THOUGHTSEED_STATE_PRIORS`, `THETA_BASE`
3. Update display names / colors in `viz/plotting_utils.py`
4. Update `STATES`-length logic in L3 / policies if needed

### Adding a New Network or Thoughtseed

Extend ordered lists and **all** dependent tables; adjust `viz` colors. Layer 2 dimensions follow `len(NETWORKS)` and `len(THOUGHTSEEDS)`.

### Modifying Losses

- VFE: `Layer2Agent.compute_vfe`
- Window loss: `MeditationTrainer._m_step` (VFE + forward + adaptive recognition scale)

### Visualization

Use `set_plot_style()` and `save_figure()` from `plotting_utils.py` for publication outputs.

---

## Data Flow (training loop E-step, condensed)

1. L1 `update` with blanket active states → networks, state  
2. L1→L2 sensory: networks + `dwell_progress`  
3. L2 `infer_z_step` → VI-refined `z`  
4. L2 `compute_vfe` (metric)  
5. L2 `evaluate_policies` / EFE  
6. L3 `update_meta_awareness_from_conflict` → meta-awareness  
7. L3 `select_policy` → `q(π)`  
8. L2 `action_from_policy` → `mu_x` blend for L1  
9. M-step periodically on buffered VI-fixed `z*`

---

## Reproducibility

- `torch.manual_seed`, `np.random.seed` in trainer; L1 uses `RandomState(seed)`
- `MeditationTrainer.train(..., reseed_rng=True, run_seed=...)` for isolated runs

---

## Entry Points

| Path | Purpose |
|------|---------|
| `uv sync` then `uv run python run_enactive_inference.py` (repo root; default cmd `run`) | Install deps + train both phenotypes + write JSON + figures |
| `uv run python run_enactive_inference.py plot` | Figures from saved JSON (`data/`; full run first) |
| `from model.training_loop import train_meditation, train_meditation_model` | Programmatic training |
| `from viz.analysis import compute_metrics` | Summary dict + `print_summary` |

---

## Manuscript Companion and Citation

- `docs/manuscript/` is the source-grounded companion to the subject paper (fork documentation, not the paper); rules are in [`docs/manuscript/AGENTS.md`](docs/manuscript/AGENTS.md).
- `CITATION.cff` carries verified arXiv metadata only. Do not invent DOIs or identifiers.
- The upstream repository has no LICENSE file, so rights to upstream code remain
  with the upstream authors. The fork's original documentation, compliance
  scripts, and repository-standard tests are licensed Apache-2.0 (root
  `LICENSE`, `CITATION.cff`); do not describe that as relicensing upstream code.
