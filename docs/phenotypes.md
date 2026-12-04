# Expert vs Novice Phenotypes

> How the simulated expert and novice phenotypes differ in their configured
> dynamics and learning.

Phenotype-specific behavior is encapsulated in [`model/phenotype.py`](../model/phenotype.py) (`PhenotypeConfig`: `level`, `learning_rate`, `theta_boost`, `theta_scale`, `label`). Tables below reference [`utils/config.py`](../utils/config.py).

---

## Learning

| Parameter | Expert | Novice |
|-----------|:---:|:---:|
| Adam learning rate (L2) | 0.02 | 0.01 |
| `theta_boost` (extra BF stabilization in L1) | enabled | disabled |
| `theta_scale` (global Θ scaling) | 1.1 | 1.0 |

Recognition loss weight is **adaptive** in [`model/training_loop.py`](../model/training_loop.py) (`rec_scale = mean VFE / mean encoder MSE` within each M-step window), not a fixed novice multiplier.

---

## Dwell Times (seconds)

| State | Expert | Novice |
|-------|--------|--------|
| breath_focus | 15–25 | 10–18 |
| mind_wandering | 10–18 | 15–25 |
| meta_awareness | 3–6 | 5–10 |
| redirect_attention | 3–6 | 5–10 |

---

## Exit transition emphasis

When minimum dwell has elapsed, the next state is sampled from `STATE_TRANSITION_PROBS[level][state]` (optionally modulated by policy posteriors from Layer 2). See [`docs/configuration.md`](configuration.md) for full matrices.

---

## Network profiles

The configured expert profiles use stronger DAN/FPN in `breath_focus` and lower DMN in `mind_wandering` versus novice (full tables in [`docs/configuration.md`](configuration.md)).

---

## Theta coupling

Experts apply `THETA_BOOST_BF` on the breath-focus diagonal when `theta_boost` is true; all levels use `theta_scale` from the phenotype.
