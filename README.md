# Enactive Inference Model

> **Hierarchical Active Inference for Vipassana Meditation Dynamics**
>
> A three-layer computational model of attentional regulation during Vipassana meditation, implementing the Thoughtseeds Framework via hierarchical Markov blankets, variational autoencoders, and enactive inference.

---

## Architecture

![Thoughtseeds Framework](figures/fig1.jpg)

```
+--------------------------------------------------------------+
| Layer 3: Metacognitive Monitor                               |
| - Tracks meta-awareness from L2 thoughtseeds                 |
| - Sends meta-awareness to L2 (sensory) to modulate precision |
+------------------------------+-------------------------------+
               | Markov Blanket L2<->L3
               | Sensory: meta_awareness
               | Active:  precision_sensory, policy_precision
+------------------------------v-------------------------------+
| Layer 2: Attentional Agent (Thoughtseeds)                    |
| - Compresses neural dynamics into 5 thoughtseeds             |
| - VAE encoder/decoder + forward dynamics model               |
| - Policy posterior q(pi) via softmax of G(pi)                |
| - Policy precision from entropy(q_pi)                        |
| - Sensory precision from forward prediction error + meta     |
+------------------------------+-------------------------------+
               | Markov Blanket L1<->L2
               | Sensory: DMN, VAN, DAN, FPN activations
               | Active:  mu_x, policy_drive, precision_gain, noise_reduction
+------------------------------v-------------------------------+
| Layer 1: Neural Generative Process (MVOU)                    |
| - 4 brain networks (DMN, VAN, DAN, FPN)                      |
| - 4 meditation states (BF, MW, MA, RA)                       |
| - Multivariate Ornstein-Uhlenbeck dynamics                   |
| - State-dependent coupling (Theta matrices)                  |
+--------------------------------------------------------------+
```

---

## Core Components

### Meditation States (4)

| State | Abbreviation | Description |
|-------|:---:|-------------|
| Breath Focus | BF | Stable sustained attention on breath sensations |
| Mind Wandering | MW | Spontaneous thought proliferation and rumination |
| Meta-Awareness | MA | Recognition that mind has wandered from the object |
| Redirect Attention | RA | Volitional return of attention to the breath |

### Brain Networks (4)

| Network | Abbreviation | Role |
|---------|:---:|------|
| Default Mode | DMN | Self-referential processing, mind-wandering substrate |
| Ventral Attention | VAN | Stimulus-driven salience detection |
| Dorsal Attention | DAN | Goal-directed attentional control |
| Frontoparietal | FPN | Cognitive flexibility and executive coordination |

### Thoughtseeds (5)

Compress high-dimensional neural state (4 networks) into interpretable mental content:

| Thoughtseed | Role | High in State |
|-------------|------|:---:|
| `attend_breath` | Breath sensation focus | BF |
| `pain_discomfort` | Physical discomfort awareness | MW |
| `pending_tasks` | Task-related rumination | MW |
| `aha_moment` | Insight / creative recognition | MA |
| `equanimity` | Acceptance / non-reactivity | RA |

---

## Installation

```bash
pip install -r requirements.txt
```

**Requirements:**

- Python ≥ 3.9
- PyTorch ≥ 1.13
- NumPy ≥ 1.25, Matplotlib ≥ 3.8, Seaborn ≥ 0.13
- scikit-learn ≥ 1.4, pandas ≥ 2.2

---

## Usage

### Train Both Phenotypes (Expert & Novice)

```bash
python run_enactive_inference.py run
```

Trains both expert and novice models for 10,000 timesteps (default), saves results to `data/`, and generates all plots in `figures/`.

### Generate Plots from Existing Data

```bash
python run_enactive_inference.py plot
```

Generates 8 publication-quality figures from saved training results without retraining.

### Programmatic API

```python
from model.training_loop import train_meditation

# Train a single phenotype
results = train_meditation(
    experience_level="expert",   # or "novice"
    timesteps=10000,
    seed=42,
    save_results=True,
    output_dir="data/"
)

# Access results
print(results['final_free_energy'])
print(results['avg_dwell_times'])
print(results['transition_matrix'])
```

---

## Output

### Training Results (`data/`)

| File | Description |
|------|-------------|
| `training_results_expert_seed42.json` | Full expert run trajectory (~4.3 MB) |
| `training_results_novice_seed42.json` | Full novice run trajectory (~4.3 MB) |

Each JSON contains:

- **Trajectories**: `state_history`, `network_activations_history`, `thoughtseed_activations_history`, `dominant_ts_history`
- **Free Energy**: `free_energy_history`, `loss_history`, `final_free_energy`
- **Meta-Cognition**: `meta_awareness_history`
- **Transitions**: `transitions` (timestamped list), `transition_matrix` (normalized probabilities)
- **Dwell Statistics**: `avg_dwell_times` per state
- **Forward Dynamics**: `action_errors_history`, `avg_action_errors` per state

### Figures (`figures/`)

| Figure | File | Description |
|--------|------|-------------|
| FigS1 | `FigS1_Convergence_{Expert,Novice}.pdf` | Loss/free-energy convergence + cumulative state occupancy |
| Fig2a | `fig2a.pdf` | Radar plots: learned network activation profiles per state |
| Fig2b | `fig2b.pdf` | Bar chart: dwell times per state with Welch's t-test significance |
| Fig2c | `fig2c.pdf` | Heatmaps: state transition probability matrices |
| Fig3a/b | `fig3a.pdf`, `fig3b.pdf` | 3-layer hierarchical dynamics over time (Novice / Expert) |
| Fig4 | `fig4.pdf` | PCA trajectories across hierarchy (L2 thoughtseeds + L1 networks) |

---

## Model Features

### 1. Hierarchical Markov Blankets

Each layer interfaces through Markov blankets (`markov_blankets.py`) defining:

- **Sensory states**: Bottom-up observations (e.g., network activations → L2)
- **Active states**: Top-down control signals (e.g., policy drive → L1)
- Optional EMA smoothing on sensory channels

### 2. Thoughtseeds as Tractable Bottleneck

Layer 2 compresses 4 network activations → 5 thoughtseeds via a VAE (`l2_recognition.py`), making the high-dimensional neural state "tractable" for conscious access and metacognitive monitoring.

### 3. Forward Dynamics Model

Layer 2 predicts next-step network activations from `(x_t, z_t)`. This provides:

- A prospective signal for policy scoring (stay / switch)
- Forward surprisal for sensory precision calibration

### 4. BPTT Learning

Backpropagation Through Time (`training_loop.py`) optimizes over 50-step windows:

- **VAE loss**: `F(z) = Surprisal_NLL + KL_Bernoulli`
- **Forward model loss**: `S_forward = NLL(x_pred, x_actual)` weighted by auto-balanced `w_fwd`
- **Recognition loss**: `MSE(Encoder(x), z_VI)` scaled by `alpha_rec`
- **Total**: `L = F + w_fwd * S_forward + alpha_rec * L_rec`
- Gradient clipping at `max_norm=1.0`

### 5. Expert vs Novice Phenotypes

| Feature | Expert | Novice |
|---------|--------|--------|
| Learning rate | 0.02 | 0.01 |
| Recognition loss weight | 1.0 (full amortized inference) | `lr_novice / lr_expert` (weak) |
| BF dwell time range | 15–30s | 8–15s |
| MW dwell time range | 10–20s | 18–35s |
| MW→MA transition | 0.75 | 0.60 |
| RA→BF transition | 0.80 | 0.60 |
| Theta(BF) | +0.4 diagonal boost | Base |
| DMN profile (MW) | 0.65 | 0.82 |
| FPN profile (BF) | 0.65 | 0.60 |

---

## Key Results

**Behavioral Signatures (run-dependent):**

- Expert typically shows lower free energy and a more stable breath-focus basin
- Novice shows broader excursions, DMN-dominant wandering, and shallower basins
- See `data/` and `figures/` for the current run's quantitative summaries

---

## File Structure

```
.
├── run_enactive_inference.py      # CLI entry point (run | plot)
├── __init__.py                    # Package exports and version
├── requirements.txt               # Python dependencies
├── model/                         # Core hierarchical model
│   ├── l1_generative_process.py   # Layer1Process: MVOU brain network dynamics
│   ├── l2_recognition.py          # Layer2Agent: VAE + forward model + policy inference
│   ├── l3_metacognition.py        # Layer3Monitor: meta-awareness tracking
│   ├── markov_blankets.py         # MarkovBlanketL1L2, MarkovBlanketL2L3
│   └── training_loop.py           # MeditationTrainer: BPTT orchestrator
├── utils/                         # Configuration & math
│   ├── config.py                  # Constants, priors, coupling matrices, utility fns
│   └── math_utils.py              # Bernoulli KL/NLL, precision fusion, softmax, etc.
├── viz/                           # Visualization (8 modules)
│   ├── __init__.py                # Package exports
│   ├── analysis.py                # compute_metrics(), print_summary()
│   ├── analysis_utils.py          # Tail-window slicing, network/thoughtseed profiles
│   ├── plotting_utils.py          # Shared style, colors, save_figure()
│   ├── convergence.py             # FigS1: loss convergence + state occupancy
│   ├── radar_plot.py              # Fig2a: radar network profiles
│   ├── diagnostics.py             # Fig2b: dwell times; Fig2c: transition heatmaps
│   ├── hierarchy.py               # Fig3a/b: 3-layer dynamics over time
│   └── attractors.py              # Fig4: PCA trajectories
├── data/                          # Training outputs (JSON)
└── figures/                       # Generated figures (PDF + JPG)
```

---

## Technical Details

### Notation

| Symbol | Domain | Meaning |
|--------|--------|---------|
| `x ∈ ℝ⁴` | `[0, 1]` | L1 network activations {DMN, VAN, DAN, FPN} |
| `z ∈ [0,1]⁵` | `[0.05, 0.9]` | L2 thoughtseed activations |
| `s` | {BF, MW, MA, RA} | Meditation state |
| `μ_x(s)` | `ℝ⁴` | State-conditioned network attractor |
| `μ_z(s)` | `[0,1]⁵` | State-conditioned thoughtseed prior |
| `Θ(s)` | `ℝ^{4×4}` | State-conditioned coupling matrix |
| `σ²` | scalar | NOISE_LEVEL = 0.002 |

### Layer 1: Generative Process (MVOU)

Continuous-time dynamics (Eq. 1) with Euler integration:

```
dX = -Θ(s) · (X - μ_x(s)) · dt + σ · dW
```

- `N_SUBSTEPS = 2` for integration stability
- `MAX_STIFFNESS = 2.5` diagonal-dominance clamping
- State transitions via dwell-hazard model with policy-drive boost
- Expert-specific Θ modifications: BF diagonal boost (+0.4), RA inhibition amplification (×1.5), MA synergy amplification (×1.4)

### Layer 2: Recognition + Variational Inference

**VAE architecture** (`MeditationVAE`):

- Encoder: `Linear(4→32)→ReLU→Linear(32→32)→ReLU→Linear(32→5)→Sigmoid`
- Decoder: `Linear(5→32)→ReLU→Linear(32→32)→ReLU→Linear(32→4)→Sigmoid`
- Forward model: `Linear(9→32)→ReLU→Linear(32→32)→ReLU→Linear(32→4)→Sigmoid`

**Per-step VFE** (Eq. 2):

```
F(z) = NLL_Bernoulli(decode(z), x) + KL_Bernoulli(z ‖ μ_z(s))
```

**Fixed-step VI** (Eq. 3): 2 steps at lr=0.2:

```
z_init = 0.5·z_prev + 0.5·z_rec
z_init = π_w·z_init + (1-π_w)·μ_z(s)

L(z) = NLL + KL + π_w·MSE(z, z_rec) + (1-π_w)·MSE(z, z_prev)
```

where `π_w = clip(precision_sensory)` ∈ [0, 1].

### Sensory Precision (Eq. 4)

```
x_pred = f(x_{t-1}, a_{t-1})
S_forward = NLL_Bernoulli(x_pred, x_t)
precision_base = exp(-S_forward)
precision_sensory = fuse_logit(precision_base, meta_awareness)
```

Logit fusion: `logit(b) + logit(m)` → sigmoid → ∈ (0, 1).

### Layer 3: Meta-Awareness

Weighted sum of thoughtseeds with state-dependent weights:

```
meta = Σ_i w_i·z_i / Σ_i w_i
```

EMA smoothing: `meta_ema = 0.9·meta_ema + 0.1·meta_raw`. Clipped to [0, 1].

### Policy Inference (L2, Eq. 5–8)

**Candidate policies**: Stay in current state, or transition to each other state.

**Hazard from dwell**:

```
h = clip(dwell_progress²)
```

**Policy prior**:

```
E(stay) = 1 - h
E(s') = h · P(s' | s)
```

**Expected free energy** (Eq. 6):

```
C_s = decode(μ_z(s))
G(π) = KL_Bernoulli(x_pred ‖ C_s) + H_Bernoulli(x_pred)
```

**Policy posterior** (Eq. 7):

```
q(π) = softmax(log E(π) - γ · G(π))
```

**Policy precision** (Eq. 8):

```
γ = 1 - H(q(π)) / log(N_π)
```

**Action target**:

```
μ = Σ_π q(π)·μ_z(s_π)
μ = (1-h)·μ_current + h·μ
μ_x = decode(μ)
```

### Learning Objective

Auto-balanced forward weight (EMA ratio):

```
w_fwd = EMA(F_t) / (EMA(S_forward) + ε)    ∈ [0.5, 2.0]
```

Total loss:

```
L_total = F + w_fwd · S_forward + α_rec · L_rec
```

where `L_rec = MSE(Encoder(x), z*)`. Experts: `α_rec = 1`. Novices: `α_rec = lr_novice / lr_expert`.

### Training Loop

- BPTT windows of 50 steps; gradients accumulated per window
- Adam optimizer with gradient clipping (`max_norm=1.0`)
- History tracking: state, free energy, loss, meta-awareness, action errors, network/thoughtseed activations, dominant thoughtseed

---

## Configuration

Edit `utils/config.py` to modify:

| Parameter | Location | Default |
|-----------|----------|---------|
| Network profiles `μ_x(s)` | `NETWORK_PROFILES` | State × level dict |
| Coupling matrices | `THETA_BASE` | Off-diagonal entries per state |
| Thoughtseed priors `μ_z(s)` | `THOUGHTSEED_STATE_PRIORS` | 5 × 4 activation baselines |
| Meta-awareness weights | `META_THOUGHTSEED_WEIGHTS` | State-dependent weighting |
| Dwell time ranges | `DWELL_TIMES` | Expert/Novice (seconds) |
| Transition probabilities | `STATE_TRANSITION_PROBS` | Expert/Novice exit priors |
| Learning rates | `LEARNING_RATES` | Expert: 0.02, Novice: 0.01 |
| Process noise | `NOISE_LEVEL` | 0.002 |
| Clip bounds | `DEFAULTS` | CLIP_MIN=0.05, CLIP_MAX=0.9 |
| Timestep | `DEFAULTS['DEFAULT_DT']` | 0.2 |

---

## Reproducibility

Fixed random seed (42) ensures identical results across runs. Both NumPy and PyTorch generators are seeded. Training is stochastic (e.g., MW dominance sampling), but fully seed-controlled.

The `MeditationTrainer` supports `reseed_rng=True` and `run_seed=N` for isolated multi-run experiments.

---

## Citation

If you use this model in your research:

```bibtex
@article{enactive_inference_mental_action_via_vipassana_simulation_2026,
  author = {Author, A. and Author, B. and Author, C.},
  title = {Attentional Agents and Enactive Inference: Computational Phenomenology of Mental Action},
  journal = {},
  year = {2026}
}
```

This repository builds upon the foundational work of the Thoughtseeds Framework:

- <https://github.com/prakash-kavi/thoughtseeds_vipassana>
- <https://github.com/prakash-kavi/viapssana_ts2>
- <https://github.com/prakash-kavi/aif_iwai2025_thoughtseeds>

---

## License

See repository root for license details.
