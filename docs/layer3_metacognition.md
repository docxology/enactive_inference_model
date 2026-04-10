# Layer 3: Metacognitive Monitor

> Meta-awareness computation and sensory precision modulation.

**Source**: `model/l3_metacognition.py`
**Class**: `Layer3Monitor(nn.Module)`

---

## Overview

Layer 3 is the simplest layer — a **metacognitive monitor** that tracks the overall quality of attention by computing a scalar meta-awareness value from thoughtseed activations. This value feeds back to modulate Layer 2's sensory precision.

## Algorithm

### Input

- `current_state` (string): Current meditation state
- `z` (tensor, 5-dim): Thoughtseed activations from Layer 2

### Step 1: Raw meta-awareness

```python
# Uses compute_meta_awareness() from config.py
z_dict = {ts: z[i].item() for i, ts in enumerate(THOUGHTSEEDS)}
raw = compute_meta_awareness(current_state, z_dict)
```

This computes a **weighted sum** of thoughtseed activations using state-specific weights:

```
meta_raw = (Σ_i w_i · z_i) / (Σ_i w_i)
```

### Meta-awareness weights (`META_THOUGHTSEED_WEIGHTS`)

| State | attend_breath | aha_moment | equanimity | Others |
|-------|:---:|:---:|:---:|:---:|
| breath_focus | 0.25 | 0.25 | 0.35 | 0.0 |
| mind_wandering | 0.15 | 0.20 | 0.25 | 0.0 |
| meta_awareness | 0.15 | 0.60 | 0.35 | 0.0 |
| redirect_attention | 0.30 | 0.25 | 0.40 | 0.0 |

- **BF**: Balanced weights across all three contributing thoughtseeds
- **MW**: Lower overall weights; aha_moment and equanimity contribute modestly
- **MA**: Strong aha_moment weight (0.60) — insight recognition drives meta-awareness
- **RA**: Equanimity dominant (0.40) with moderate breath attention (0.30)

### Step 2: EMA smoothing

```python
if meta_ema is None:
    meta_ema = raw
else:
    meta_ema = 0.9 * meta_ema + 0.1 * raw
```

Smoothing factor α = 0.1 (90% retention of previous value).

### Step 3: Clip and publish

```python
meta = clip_probability(meta_ema)   # Clamp to [0, 1]
blanket_l2l3.update_sensory_states({'meta_awareness': meta})
```

### Output

Returns the clipped meta-awareness scalar.

## How Meta-Awareness Modulates L2

The training loop uses meta-awareness to adjust **sensory precision** via logit-space fusion:

```python
# In training_loop.py step()
precision_sensory = fuse_precision_logit(base_precision, meta_awareness, EPS)
blanket_l2l3.update_active_states({'precision_sensory': precision_sensory})
```

This means:

- **High meta-awareness** → Higher sensory precision → L2 trusts bottom-up encoding more
- **Low meta-awareness** → Lower sensory precision → L2 relies more on prior beliefs

This creates a feedback loop: when the metacognitive monitor detects clear attention (high `attend_breath` or `aha_moment`), it boosts the recognition signal, reinforcing accurate perception.

## Reset

```python
def reset(self):
    self.meta_awareness_ema = None
```

Called by `MeditationTrainer` before each training run.

## Key Properties

| Property | Value |
|----------|-------|
| Parameters | 0 (no learnable parameters) |
| EMA decay | 0.9 (α = 0.1) |
| Output range | [0, 1] |
| State-dependent | Yes (via `META_THOUGHTSEED_WEIGHTS`) |
| Bidirectional feedback | Yes (via precision modulation) |
