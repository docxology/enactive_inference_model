# Markov Blankets

> Layer-to-layer interfaces for sensory and active state channels.

**Source**: `model/markov_blankets.py`
**Classes**: `MarkovBlanket`, `MarkovBlanketL1L2`, `MarkovBlanketL2L3`

---

## Concept

A Markov blanket mediates all communication between two layers:

- **Sensory states**: Bottom-up observations flowing from lower to higher layer
- **Active states**: Top-down control signals flowing from higher to lower layer

Layers never directly reference each other — they only read/write through their shared blanket. This enforces information-theoretic separation and enables modular layer development.

## Base Class: `MarkovBlanket`

```python
class MarkovBlanket:
    def __init__(self, sensory_keys, active_keys, ema_beta=None)
```

| Property | Type | Description |
|----------|------|-------------|
| `sensory_states` | dict | Bottom-up observation channel |
| `active_states` | dict | Top-down control channel |
| `ema_beta` | float or None | Optional EMA smoothing on sensory updates |

### Methods

| Method | Description |
|--------|-------------|
| `update_sensory_states(new_states)` | Write bottom-up observations (with optional EMA) |
| `update_active_states(new_states)` | Write top-down control signals (no smoothing) |
| `get_sensory_states()` | Read bottom-up observations |
| `get_active_states()` | Read top-down control signals |
| `reset()` | Reset all states to 0.0 |

### EMA Smoothing

When `ema_beta` is set, sensory updates are smoothed:

```
sensory[k] = β · sensory[k]_prev + (1 - β) · new_value
```

This prevents abrupt sensory jumps between timesteps.

---

## L1 ↔ L2: `MarkovBlanketL1L2`

Connects the generative process (L1) with the attentional agent (L2).

**Constructor**: `ema_beta = 0.8`

### Sensory states (L1 → L2)

| Key | Type | Written by | Read by | Description |
|-----|------|-----------|---------|-------------|
| `DMN` | float | Training loop | L2 Agent | Default Mode Network activation |
| `VAN` | float | Training loop | L2 Agent | Ventral Attention Network activation |
| `DAN` | float | Training loop | L2 Agent | Dorsal Attention Network activation |
| `FPN` | float | Training loop | L2 Agent | Frontoparietal Network activation |
| `dwell_progress` | float | Training loop | L2 Agent | Fraction of dwell time elapsed |

### Active states (L2 → L1)

| Key | Type | Written by | Read by | Description |
|-----|------|-----------|---------|-------------|
| `mu_x` | tensor | L2 Agent (policy) | L1 Process | Target network activations |
| `policy_drive` | float | L2 Agent (policy) | L1 Process | Strength of transition pressure |
| `policy_confidence` | float | L2 Agent (policy) | L1 Process | Confidence in policy selection |
| `precision_gain` | float | L2 Agent (policy) | L1 Process | Attractor blend weight |
| `noise_reduction` | float | L2 Agent (policy) | L1 Process | Process noise modulation |

---

## L2 ↔ L3: `MarkovBlanketL2L3`

Connects the attentional agent (L2) with the metacognitive monitor (L3).

**Constructor**: `ema_beta = None` (no smoothing)

### Sensory states (L2/L3 → monitor)

| Key | Type | Written by | Read by | Description |
|-----|------|-----------|---------|-------------|
| `meta_awareness` | float | L3 Monitor | Training loop | Current meta-awareness level |

### Active states (trainer → L2)

| Key | Type | Default | Written by | Read by | Description |
|-----|------|---------|-----------|---------|-------------|
| `precision_sensory` | float | 0.5 | Training loop | L2 Agent | How much to trust bottom-up encoding |
| `policy_precision` | float | 1.0 | L2 Agent | L2 Agent | Policy selection confidence |

### How precision flows

```
1. Training loop computes forward surprisal → base_precision
2. L3 computes meta_awareness from thoughtseeds
3. Training loop fuses: precision_sensory = fuse_logit(base, meta)
4. Training loop writes precision_sensory to blanket active states
5. L2 reads precision_sensory during VI step
```

---

## Initialization Defaults

All blanket states are initialized to 0.0, except:

- `precision_sensory`: 0.5 (neutral)
- `policy_precision`: 1.0 (fully confident)
