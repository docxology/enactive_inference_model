# Expert vs Novice Phenotypes

> How expert and novice meditators differ in dynamics, learning, and behavior.

---

## Overview

The model implements two **phenotypes** — expert and novice — that differ in network dynamics, learning parameters, and behavioral signatures. These differences are grounded in meditation neuroscience research showing how practice shapes attentional dynamics.

## Parameter Differences

### Learning

| Parameter | Expert | Novice | Effect |
|-----------|:---:|:---:|--------|
| Learning rate | 0.02 | 0.01 | Faster convergence for experts |
| Recognition loss weight (α_rec) | 1.0 | 0.5 | Experts develop stronger amortized recognition |

### Dwell Times

| State | Expert (s) | Novice (s) | Interpretation |
|-------|:---:|:---:|--------|
| Breath Focus | 15–30 | 8–15 | Experts sustain focus longer |
| Mind Wandering | 10–20 | 18–35 | Novices wander longer before noticing |
| Meta-Awareness | 3–6 | 5–10 | Brief in both; insight is fleeting |
| Redirect Attention | 3–6 | 5–10 | Novices need more reorientation time |

### Transition Probabilities

| Transition | Expert | Novice | Interpretation |
|------------|:---:|:---:|--------|
| BF → MW | 0.60 | 0.80 | Novices lose focus more easily |
| MW → MA | 0.75 | 0.60 | Experts notice wandering faster |
| MA → RA | 0.85 | 0.60 | Experts redirect more reliably |
| RA → BF | 0.80 | 0.60 | Experts return to breath more effectively |

### Network Dynamics

| Parameter | Expert | Novice | Effect |
|-----------|--------|--------|--------|
| DMN in MW | 0.65 | 0.82 | Novices have stronger DMN activation during wandering |
| DAN in BF | 0.60 | 0.58 | Experts engage slightly more dorsal attention |
| FPN in BF | 0.65 | 0.60 | Experts engage more executive control during focus |
| Θ(BF) diagonal | +0.4 boost | Base | Experts have a stronger breath-focus attractor |
| Θ(RA) DMN-DAN | ×1.5 | Base | Expert RA state more strongly modulates DMN-DAN coupling |
| Θ(MA) VAN-FPN | ×1.4 | Base | Expert MA state has stronger VAN-FPN synergy |

## Behavioral Signatures

### Expert

- **Stable breath focus**: Longer BF episodes with stronger DAN/FPN engagement
- **Quick recovery**: Short MW → rapid MA recognition → efficient RA → back to BF
- **Lower free energy**: More efficient inference, tighter prediction-observation coupling
- **Strong amortized recognition**: Encoder accurately predicts VI-optimized posterior
- **Narrower PCA basins**: Tighter attractor landscapes in thoughtseed space

### Novice

- **DMN-dominant wandering**: High DMN activation (0.82) during prolonged MW episodes
- **Slower recognition**: Weaker amortized inference → more reliance on iterative VI
- **Broader exploration**: Wider traversal in PCA state space
- **Less efficient transitions**: Lower transition probabilities toward adaptive states
- **Higher variance**: More stochastic behavior across the Hasenkamp cycle

## Implementation

The phenotype differences are implemented across several modules:

| Module | How phenotype matters |
|--------|----------------------|
| `config.py` | `NETWORK_PROFILES`, `DWELL_TIMES`, `STATE_TRANSITION_PROBS`, `LEARNING_RATES` |
| `l1_generative_process.py` | `_expert_modifications()` applies Θ modifications |
| `training_loop.py` | `rec_scale` computed from learning rate ratio |
| `run_enactive_inference.py` | Both phenotypes trained sequentially with same seed |
