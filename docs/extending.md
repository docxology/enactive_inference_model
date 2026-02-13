# Extending the Model

> Step-by-step guides for adding new states, networks, thoughtseeds, and loss terms.

---

## Adding a New Meditation State

Example: Adding a `"body_scan"` state.

### 1. `utils/config.py`

```python
# Add to STATES list (order determines tensor position)
STATES = ['breath_focus', 'mind_wandering', 'meta_awareness', 'redirect_attention', 'body_scan']

# Add network profiles for both levels
NETWORK_PROFILES['body_scan'] = {
    'expert': {'DMN': 0.30, 'VAN': 0.60, 'DAN': 0.50, 'FPN': 0.55},
    'novice': {'DMN': 0.35, 'VAN': 0.55, 'DAN': 0.45, 'FPN': 0.50},
}

# Add dwell times
DWELL_TIMES['body_scan'] = {
    'expert': {'min': 10, 'max': 25},
    'novice': {'min': 8, 'max': 18},
}

# Add transition probabilities (from body_scan → other states)
STATE_TRANSITION_PROBS['expert']['body_scan'] = {
    'breath_focus': 0.40, 'mind_wandering': 0.30,
    'meta_awareness': 0.20, 'redirect_attention': 0.10,
}
# Also update all existing states' transitions to include 'body_scan'

# Add thoughtseed priors
THOUGHTSEED_STATE_PRIORS['body_scan'] = {
    'attend_breath': 0.30, 'pain_discomfort': 0.40,
    'pending_tasks': 0.10, 'aha_moment': 0.20, 'equanimity': 0.50,
}

# Add meta-awareness weights
META_THOUGHTSEED_WEIGHTS['body_scan'] = {
    'attend_breath': 0.3, 'aha_moment': 0.2, 'equanimity': 0.5,
}

# Add Theta coupling entries
THETA_BASE['body_scan'] = {
    'DMN_VAN': 0.05, 'DMN_DAN': 0.08, 'DMN_FPN': 0.03,
    'VAN_DAN': -0.05, 'VAN_FPN': -0.08, 'DAN_FPN': -0.05,
}
```

### 2. `viz/plotting_utils.py`

```python
STATE_DISPLAY_NAMES['body_scan'] = 'Body Scan'
STATE_SHORT_NAMES['body_scan'] = 'BS'
STATE_COLORS['body_scan'] = '#9467bd'  # Purple
```

### 3. Expert modifications (optional)

In `model/l1_generative_process.py`, add to `_expert_modifications()` if needed.

### Automatic adjustments

- Policy inference (`infer_pi()`) automatically iterates over all states
- All visualization functions iterate over `STATES` list
- Transition matrix computation handles new state automatically

---

## Adding a New Brain Network

Example: Adding a `"SN"` (Salience Network).

### 1. `utils/config.py`

```python
NETWORKS = ['DMN', 'VAN', 'DAN', 'FPN', 'SN']

# Update ALL network profiles to include SN
NETWORK_PROFILES['breath_focus']['expert']['SN'] = 0.45
# ... (repeat for all states × levels)

# Update ALL Theta entries to include SN couplings
THETA_BASE['breath_focus']['DMN_SN'] = 0.05
# ... (repeat for all states × network pairs)
```

### 2. `viz/plotting_utils.py`

```python
NETWORK_COLORS['SN'] = '#17becf'
```

### Automatic adjustments

- VAE `input_dim = len(NETWORKS)` (auto-adjusts)
- Forward model input = `len(NETWORKS) + len(THOUGHTSEEDS)` (auto-adjusts)
- `networks_to_tensor()` uses `NETWORKS` list order
- Radar plots and hierarchy plots iterate over `NETWORKS`

---

## Adding a New Thoughtseed

Example: Adding a `"curiosity"` thoughtseed.

### 1. `utils/config.py`

```python
THOUGHTSEEDS = ['attend_breath', 'pain_discomfort', 'pending_tasks',
                'aha_moment', 'equanimity', 'curiosity']

# Update ALL prior entries
THOUGHTSEED_STATE_PRIORS['breath_focus']['curiosity'] = 0.15
# ... (repeat for all states)

# Update meta-awareness weights if relevant
META_THOUGHTSEED_WEIGHTS['meta_awareness']['curiosity'] = 0.3
```

### 2. `viz/plotting_utils.py`

```python
THOUGHTSEED_COLORS['curiosity'] = '#e6beff'
```

### Automatic adjustments

- VAE `latent_dim = len(THOUGHTSEEDS)` (auto-adjusts)
- `mu_params` ParameterDict entries auto-size from priors
- Meta-awareness weights default to 0 if not specified
- Hierarchy plots iterate over `THOUGHTSEEDS`

---

## Adding a New Loss Term

### 1. Compute the loss in `training_loop.py`

```python
# In MeditationTrainer.step()
my_loss = compute_my_loss(activations, x_current)
```

### 2. Add to step loss

```python
step_loss = step_loss + my_weight * my_loss
```

### 3. Track in history

```python
self._history['my_loss_history'].append(my_loss.item())
```

### 4. Include in result packaging

```python
# In _package_results()
results['my_loss_history'] = self._history['my_loss_history']
```

---

## Modifying the VAE Architecture

In `model/l2_recognition.py`, modify `MeditationVAE.__init__()`:

```python
# Example: Add a third hidden layer
self.encoder = nn.Sequential(
    nn.Linear(input_dim, 64),
    nn.ReLU(),
    nn.Linear(64, 32),
    nn.ReLU(),
    nn.Linear(32, 32),
    nn.ReLU(),
    nn.Linear(32, latent_dim),
    nn.Sigmoid(),
)
```

The forward model should also be updated to match:

- Input dim: `input_dim + latent_dim`
- Output dim: `input_dim`

---

## Adding a New Figure

### 1. Create module in `viz/`

```python
# viz/my_plot.py
from viz.plotting_utils import set_plot_style, save_figure

def plot_my_figure(data, save_path):
    set_plot_style()
    fig, ax = plt.subplots(...)
    # ... plotting code ...
    save_figure(fig, Path(save_path), "My Figure")
    plt.close(fig)
```

### 2. Add to `viz/__init__.py`

```python
from viz.my_plot import plot_my_figure
```

### 3. Call from `run_enactive_inference.py`

```python
from viz.my_plot import plot_my_figure
plot_my_figure(expert_results, os.path.join(fig_dir, 'my_figure.pdf'))
```
