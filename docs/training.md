# Training Loop

> Variational EM, BPTT windows, and the M-step loss.

**Source**: [`model/training_loop.py`](../model/training_loop.py)  
**Classes**: `MeditationTrainer`, helpers `train_meditation_model`, `train_meditation`

---

## MeditationTrainer

### Constructor

```python
MeditationTrainer(phenotype=None, seed=42, experience_level=None)
```

If `experience_level` is `"expert"` or `"novice"` and `phenotype` is omitted, the matching `PhenotypeConfig` is selected.

Creates `Layer1Process`, `Layer2Agent`, `Layer3Monitor`, `MarkovBlanketL1L2`, `MarkovBlanketL2L3`, and `Adam` over L2 parameters.

### Variational EM structure

- **E-step** (each timestep, `torch.no_grad`): advance L1, forward error / precision, L2 VI + VFE metric, L3 conflict meta-awareness + `select_policy`, L2 action, buffer detached tensors for M-step.
- **M-step** (once per BPTT window, when learning enabled): re-run differentiable VFE, forward error, encoder MSE vs VI-fixed `z*`; sum window loss; backprop; `clip_grad_norm_(..., max_norm=1.0)`; optimizer step; update habit priors.

`BPTT_STEPS` comes from [`utils/config.py`](../utils/config.py) (default **25**).

### `train(...)`

```python
def train(
    self,
    timesteps: int = TOTAL_STEPS,      # 12000
    enable_learning: bool = True,
    train_steps: Optional[int] = TRAIN_STEPS,  # 8000
    reseed_rng: bool = False,
    run_seed: Optional[int] = None,
    preserve_habit_prior: bool = False,
) -> Dict
```

Defaults match the canonical protocol in [`utils/config.py`](../utils/config.py): 12,000 total steps with learning only for the first 8,000 (`TRAIN_STEPS`), followed by frozen eval + plot phases. When `train_steps` is set, optimization runs only for windows wholly inside `t < train_steps`; later steps are forward-only. Pass `train_steps=None` to learn across the entire run.

---

## Convenience wrappers

| Function | Returns |
|----------|---------|
| `train_meditation_model(...)` | `(MeditationTrainer, results_dict)` |
| `train_meditation(experience_level=..., ...)` | `results_dict` only |

Saved JSON uses the schema in [`data_format.md`](data_format.md). Default `output_dir` for `train_meditation` / `save_results` is `data/lean_results/`; [`run_enactive_inference.py`](../run_enactive_inference.py) writes to `data/` instead.

---

## Recognition scaling

Within each M-step window, recognition loss weight is

`rec_scale = (sum of VFE scalars) / (sum of encoder MSE terms)` (if denominator &gt; 0),

so encoder objectives track the VFE scale without a fixed novice multiplier.
