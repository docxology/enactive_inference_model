# Data Format

> JSON output schema for training results produced by [`MeditationTrainer.save_results`](../model/training_loop.py).

---

## Where files are written

The JSON **schema** is the same everywhere; only the **directory** differs:

| Entry point | Default directory | Example filenames |
|-------------|-------------------|-------------------|
| [`run_enactive_inference.py`](../run_enactive_inference.py) (default `run`) | `data/` (repo `data/`) | `training_results_expert_seed{seed}.json`, `training_results_novice_seed{seed}.json` |
| [`train_meditation`](../model/training_loop.py) / [`MeditationTrainer.save_results`](../model/training_loop.py) | `data/lean_results/` unless you pass `output_dir` | Same `training_results_*` prefix by default |

Use `output_dir` when calling `train_meditation(..., output_dir="data")` to match the CLI layout.

The bundled pipeline run uses `TOTAL_STEPS` = 12 000 timesteps (`TRAIN_STEPS` + `EVAL_STEPS` + `PLOT_STEPS`).

---

## Top-level fields (actual schema)

These keys are exactly what [`_package_results`](../model/training_loop.py) writes:

| Field | Type | Description |
|-------|------|-------------|
| `experience_level` | string | `"expert"` or `"novice"` |
| `seed` | int | RNG seed |
| `timesteps` | int | Length of history lists (= number of simulated steps) |
| `free_energy_history` | array[float] | VFE metric per step |
| `loss_history` | array[float] | Per-step loss proxy (see training loop metrics) |
| `meta_awareness_history` | array[float] | L3 meta-awareness \(m_t\) |
| `state_history` | array[string] | State label per step |
| `transitions` | array[object] | State-change events (see below) |
| `network_activations_history` | array[object] | Per-step `{DMN, VAN, DAN, FPN}` floats |
| `thoughtseed_activations_history` | array[array] | Length-5 vectors, order of `THOUGHTSEEDS` |
| `thoughtseed_prior_activations_history` | array[array] | Prior / auxiliary trajectory aligned with VI |

**Not present** in the lean JSON (do not assume): `action_errors_history`, `dominant_ts_history`, `final_free_energy`, `avg_dwell_times`, `avg_action_errors`, `transition_matrix`. Derive dwells and transition statistics in analysis code (e.g. [`viz/analysis_utils.py`](../viz/analysis_utils.py)).

---

## `transitions` entries

Each event has the form:

```json
{
  "timestamp": 121,
  "from": "breath_focus",
  "to": "mind_wandering",
  "free_energy": 0.1298
}
```

`timestamp` is the simulation step index when the transition occurred.

---

## Example trajectory snippets

### Network activations (one step)

```json
{ "DMN": 0.342, "VAN": 0.567, "DAN": 0.789, "FPN": 0.456 }
```

### Thoughtseeds (one step)

Order: `attend_breath`, `pain_discomfort`, `pending_tasks`, `aha_moment`, `equanimity`.

```json
[0.8, 0.1, 0.1, 0.05, 0.7]
```

---

## Loading and analysis

```python
import json

with open("data/training_results_expert_seed42.json") as f:
    results = json.load(f)

# Exact top-level keys (see table above; enforced in tests/results_schema.py)
assert set(results) == {
    "experience_level",
    "seed",
    "timesteps",
    "free_energy_history",
    "loss_history",
    "meta_awareness_history",
    "state_history",
    "transitions",
    "network_activations_history",
    "thoughtseed_activations_history",
    "thoughtseed_prior_activations_history",
}
```

Tail window and derived stats:

```python
from viz.analysis_utils import get_tail_window, compute_network_profiles
from utils.config import STATES, NETWORKS

tail = get_tail_window(results, tail_steps=2000)
profiles = compute_network_profiles(results, STATES, NETWORKS, tail_steps=2000)
```

Summary metrics:

```python
from viz.analysis import compute_metrics

m = compute_metrics(results, use_tail=True)
```

---

## Numerical ranges

- Network activations: clamped in L1 to `[CLIP_MIN, CLIP_MAX]` (typically 0.05–0.9).
- Thoughtseeds: typically in the same range after VI/clamping.
- Meta-awareness: in \([0, 1]\) after L3 update.
