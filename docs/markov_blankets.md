# Markov Blankets

> Strict sensory/active dictionaries between adjacent layers.

**Source**: [`model/markov_blankets.py`](../model/markov_blankets.py)

---

## Base class

`MarkovBlanket(strict=True)` owns `sensory_states` and `active_states` dicts. Subclasses define `allowed_sensory` and `allowed_active` **sets**; unknown keys raise `KeyError` when `strict` is true. There is **no** EMA smoothing in the lean implementation (updates overwrite).

---

## L1 ↔ L2: `MarkovBlanketL1L2`

### Sensory (L1 → L2)

| Key | Description |
|-----|-------------|
| `DMN`, `VAN`, `DAN`, `FPN` | Network activations |
| `dwell_progress` | Fraction of current dwell elapsed `[0,1]` |

### Active (L2 → L1)

| Key | Description |
|-----|-------------|
| `mu_x` | Target network vector (tensor length 4) |
| `policy_state_probs` | Optional map `state → probability` for transition sampling |

---

## L2 ↔ L3: `MarkovBlanketL2L3`

### Sensory (L2 → L3)

| Key | Description |
|-----|-------------|
| `state_belief` | Dict over `STATES` |
| `policy_candidates` | Ordered policy labels (typically `STATES`) |
| `policy_priors` | Dwell-aware priors aligned with candidates |
| `policy_costs` | EFE costs `G(π)` (aligned with candidates) |
| `thoughtseed_activations` | List / array of thoughtseed strengths |

### Active (L3 → L2)

| Key | Default | Description |
|-----|---------|-------------|
| `precision_sensory` | `0.5` after `reset()` | Forward-surprisal precision for VI / VFE weighting |

`reset()` clears sensory states and restores `precision_sensory` to `0.5`.

---

## Precision note

Forward prediction error sets the baseline precision signal in [`model/training_loop.py`](../model/training_loop.py). Meta-awareness from Layer 3 influences **policy selection** (`select_policy`) rather than a separate `fuse_precision_logit` path in the lean build.
