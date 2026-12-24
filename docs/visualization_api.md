# Visualization API

> Plotting functions, style system, and customization.

**Source**: `viz/` package (`analysis_utils`, `analysis`, `convergence`, `hierarchy`, `radar_plot`, `attractors`, `animations`, `plotting_utils`)

---

## Plot Style System

### Setting style

```python
from viz.plotting_utils import set_plot_style
set_plot_style()
```

Configures:

- Seaborn theme: `whitegrid`, context `paper`
- Font: `DejaVu Sans`
- Axes/grid linewidth: 0.5
- Grid alpha: 0.3
- Figure DPI: 300
- Save bbox: tight

### Saving figures

```python
from viz.plotting_utils import save_figure
save_figure(fig, path, label="My Plot")
```

- Creates parent directories automatically
- Saves at 300 DPI with tight bounding box
- Logs relative path via `logging.info`

---

## Color Constants

### State colors

```python
STATE_COLORS = {
    'breath_focus': '#2ca02c',        # Green
    'mind_wandering': '#1f77b4',      # Blue
    'meta_awareness': '#d62728',      # Red
    'redirect_attention': '#ff7f0e',  # Orange
}
```

### Network colors

```python
NETWORK_COLORS = {
    'DMN': '#CA3542',   # Red
    'VAN': '#B77FB4',   # Purple
    'DAN': '#2C8B4B',   # Green
    'FPN': '#E58429',   # Orange
}
```

### Thoughtseed colors

```python
THOUGHTSEED_COLORS = {
    'attend_breath': '#f58231',     # Orange
    'equanimity': '#3cb44b',        # Green
    'aha_moment': '#4363d8',        # Blue
    'pain_discomfort': '#e6194B',   # Red
    'pending_tasks': '#911eb4',     # Purple
}
```

### Display names

```python
STATE_DISPLAY_NAMES = {
    'breath_focus': 'Breath Focus',
    'mind_wandering': 'Mind Wandering',
    'meta_awareness': 'Meta Awareness',
    'redirect_attention': 'Redirect Attention'
}
STATE_SHORT_NAMES = {
    'breath_focus': 'BF', 'mind_wandering': 'MW',
    'meta_awareness': 'MA', 'redirect_attention': 'RA'
}
```

---

## Plotting Functions

### `plot_convergence(results, save_path, window=25)`

**Module**: `viz/convergence.py`

Generates convergence diagnostics with loss trend and cumulative state occupancy.

**Parameters**:

- `results`: Full training results dict
- `save_path`: Output file path
- `window`: Rolling mean window size (default: 25)

**Helper functions**:

- `rolling_mean(arr, window)` — Pandas rolling mean
- `rolling_std(arr, window)` — Pandas rolling std (ddof=0)
- `cumulative_state_fraction(states)` — Cumulative state proportions

---

### `plot_comparison(novice_data, expert_data, save_path)`

**Module**: `viz/radar_plot.py`

Radar plots comparing network activation profiles.

**Parameters**:

- `novice_data`: Dict with `network_profiles_mean` key
- `expert_data`: Dict with `network_profiles_mean` key
- `save_path`: Output file path

**Note**: Input data must contain pre-computed mean network profiles per state (from `analysis_utils.compute_network_profiles()`).

---

### `plot_fe_and_dwell(novice_data, expert_data, save_path)`

**Module**: `viz/analysis_utils.py`

Dwell time bar chart with two-sided Welch's t-test significance brackets (Student t distribution, Welch–Satterthwaite degrees of freedom).

**Parameters**:

- `novice_data`: Full training results dict
- `expert_data`: Full training results dict
- `save_path`: Output file path

**Save log**: `save_figure` uses the label `fig3b_dwell`; the bundled CLI writes `figures/fig3b.pdf` (see [figures.md](figures.md)).

---

### `plot_transitions(novice_data, expert_data, save_path)`

**Module**: `viz/analysis_utils.py`

Side-by-side state transition probability heatmaps.

**Parameters**:

- `novice_data`: Dict with `transition_matrix` key
- `expert_data`: Dict with `transition_matrix` key
- `save_path`: Output file path

---

### `plot_hierarchy_continuous(data, save_path, level_name)`

**Module**: `viz/hierarchy.py`

Three-panel hierarchical dynamics plot (L3 meta-awareness → L2 thoughtseed traces → L1 networks).

**Parameters**:

- `data`: Results dict with `state_history`, `meta_awareness_history`, `network_activations_history`, `thoughtseed_activations_history` (and optionally `thoughtseed_prior_activations_history`)
- `save_path`: Output file path
- `level_name`: Display label (e.g., "Expert", "Novice")

---

### `plot_attractor_pca(novice_data, expert_data, save_path, show=False)`

**Module**: `viz/attractors.py`

PCA trajectory visualizations for L2 thoughtseeds and L1 networks.

**Parameters**:

- `novice_data`: Tail-window training results dict
- `expert_data`: Tail-window training results dict
- `save_path`: Output file path
- `show`: If True, display interactively instead of closing

---

## Analysis Utilities

### `compute_metrics(results)` → dict

**Module**: `viz/analysis_utils.py` (also importable from `viz/analysis`)

Returns summary metrics including: `timesteps`, `experience_level`, `analyzed_steps`, `num_transitions`, `initial_fe`, `final_fe`, `fe_reduction`, `avg_dwell_*`, `mw_to_ma_rate`.

### `print_summary(results)`

**Module**: `viz/analysis_utils.py` (also `viz/analysis`)

Prints formatted summary to console.

### `get_tail_window(results, tail_steps=2000)` → dict

**Module**: `viz/analysis_utils.py`

Extracts the last `tail_steps` from all trajectory histories.

### `compute_network_profiles(results, states, networks, tail_steps=2000)` → dict

**Module**: `viz/analysis_utils.py`

State-conditioned mean network activations from tail window. Returns `{state: {network: mean_activation}}`.

### `compute_thoughtseed_means(results, states, thoughtseeds, tail_steps=2000)` → dict

**Module**: `viz/analysis_utils.py`

State-conditioned mean thoughtseed activations from tail window. Returns `{state: [mean_ts1, ..., mean_ts5]}`.

### `compute_tail_statistics(results, states, tail_steps=2000)` → dict

**Module**: `viz/analysis_utils.py`

Computes dwell times and transition matrix from tail window. Returns `{'dwell_times': {...}, 'transition_matrix': {...}}`.
