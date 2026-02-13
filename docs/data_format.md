# Data Format

> JSON output schema and field descriptions for training results.

---

## Output Files

| File | Size | Description |
|------|------|-------------|
| `data/training_results_expert_seed42.json` | ~4.3 MB | Expert phenotype full trajectory |
| `data/training_results_novice_seed42.json` | ~4.3 MB | Novice phenotype full trajectory |

---

## JSON Schema

### Top-level fields

| Field | Type | Length | Description |
|-------|------|:---:|-------------|
| `experience_level` | string | — | `"expert"` or `"novice"` |
| `seed` | int | — | Random seed used (e.g., 42) |
| `timesteps` | int | — | Total simulation steps (e.g., 10000) |

### Trajectory histories

All trajectory arrays have length = `timesteps`.

| Field | Type | Element Type | Description |
|-------|------|-------------|-------------|
| `state_history` | array | string | State label at each timestep |
| `free_energy_history` | array | float | VFE at each timestep |
| `loss_history` | array | float | Total loss at each timestep |
| `meta_awareness_history` | array | float | Meta-awareness [0, 1] at each timestep |
| `action_errors_history` | array | float | Forward prediction error at each timestep |
| `dominant_ts_history` | array | string | Most active thoughtseed at each timestep |

### Network activations history

| Field | Type | Element Type | Description |
|-------|------|-------------|-------------|
| `network_activations_history` | array | object | Network dict at each timestep |

Each element is:

```json
{
    "DMN": 0.342,
    "VAN": 0.567,
    "DAN": 0.789,
    "FPN": 0.456
}
```

### Thoughtseed activations history

| Field | Type | Element Type | Description |
|-------|------|-------------|-------------|
| `thoughtseed_activations_history` | array | array[5] | Ordered thoughtseed values at each timestep |

Each element is a 5-element array, ordered as `THOUGHTSEEDS`:

```json
[0.8, 0.1, 0.1, 0.05, 0.7]   // [attend_breath, pain_discomfort, pending_tasks, aha_moment, equanimity]
```

### Summary statistics

| Field | Type | Description |
|-------|------|-------------|
| `final_free_energy` | float | VFE at last timestep |
| `avg_dwell_times` | object | Mean dwell time per state |
| `avg_action_errors` | object | Mean forward error per state |
| `transition_matrix` | object | Nested dict: `{from_state: {to_state: probability}}` |
| `transitions` | array | List of transition events |

### `avg_dwell_times` example

```json
{
    "breath_focus": 22.5,
    "mind_wandering": 15.3,
    "meta_awareness": 6.1,
    "redirect_attention": 4.7
}
```

### `transition_matrix` example

```json
{
    "breath_focus": {
        "mind_wandering": 0.72,
        "meta_awareness": 0.18,
        "redirect_attention": 0.10
    },
    "mind_wandering": {
        "breath_focus": 0.08,
        "meta_awareness": 0.77,
        "redirect_attention": 0.15
    },
    ...
}
```

### `transitions` example

```json
[
    {"step": 0, "from": null, "to": "breath_focus"},
    {"step": 47, "from": "breath_focus", "to": "mind_wandering"},
    {"step": 82, "from": "mind_wandering", "to": "meta_awareness"},
    ...
]
```

---

## Accessing Data Programmatically

### Load results

```python
import json

with open('data/training_results_expert_seed42.json', 'r') as f:
    results = json.load(f)

# Access specific fields
states = results['state_history']
free_energy = results['free_energy_history']
networks = results['network_activations_history']
thoughtseeds = results['thoughtseed_activations_history']
```

### Tail window analysis

```python
from viz.analysis_utils import get_tail_window, compute_network_profiles
from utils.config import STATES, NETWORKS

tail = get_tail_window(results, tail_steps=2000)
profiles = compute_network_profiles(results, STATES, NETWORKS)
# profiles['breath_focus'] = {'DMN': 0.40, 'VAN': 0.45, ...}
```

### Summary metrics

```python
from viz.analysis import compute_metrics

metrics = compute_metrics(results)
print(metrics['fe_reduction'])         # Free energy reduction
print(metrics['avg_dwell_breath_focus'])  # Mean dwell for BF
print(metrics['num_transitions'])      # Total state transitions
```

---

## Numerical Notes

- All float values are Python floats (not tensors)
- Network activations are in [0.05, 0.9] (clamped)
- Thoughtseed activations are in [0.05, 0.9] (clamped)
- Meta-awareness is in [0, 1]
- Free energy and loss can be any positive float
- Transition matrix rows sum to 1 (excluding self-transitions)
