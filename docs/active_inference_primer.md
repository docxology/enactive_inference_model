# Active Inference Primer

> Key concepts from the Active Inference framework used in this model.

---

## Free Energy Principle

The **Free Energy Principle (FEP)** proposes that biological systems minimize **variational free energy** — an upper bound on surprise (negative model evidence). This model implements FEP through:

- **Generative model** (Layer 1): Produces sensory data (network activations)
- **Recognition model** (Layer 2): Infers hidden causes (thoughtseeds) from observations
- **Metacognition** (Layer 3): Monitors inference quality

## Variational Free Energy

For this model, the VFE is a precision-weighted reconstruction term plus a prior-matching term, both using mean squared error:

```
F = π_w · MSE(decode(z), x) + MSE(z, μ_z(s))
```

Minimizing F simultaneously:

1. Improves **accuracy** (better reconstruction, weighted by sensory precision π_w)
2. Maintains **consistency with the state-conditioned prior** μ_z(s)

See [`docs/equations.md`](equations.md) for the exact implementation mapping.

## Active Inference

Classical inference is passive (updating beliefs given observations). **Active inference** adds action: the agent selects policies that minimize **expected free energy** — the anticipated VFE under a candidate action.

In this model, Layer 2 performs active inference:

- **Perception**: Encode observations → update beliefs about thoughtseeds
- **Action**: Select policies (stay in state or transition) that minimize expected surprise

## Expected Free Energy (EFE)

For each candidate policy π:

```
G(π) = normalize_scores(G_prag(π)) − normalize_scores(I_epi(π))
```

- **Pragmatic term**: MSE between the forward-predicted next networks and the decoded candidate attractor
- **Epistemic term**: predicted reduction in state-belief entropy

Scores are z-scored across candidates before combining. Lower G → more attractive policy.

## Markov Blankets

A **Markov blanket** separates internal from external states through:

- **Sensory states**: Bottom-up observations
- **Active states**: Top-down actions

In this model, blankets separate Layer 1 from Layer 2, and Layer 2 from Layer 3. Each layer only communicates through its blanket interfaces.

## Precision

**Precision** is informal confidence weighting. In this codebase:

- **Sensory / forward precision**: `precision_sensory` on the L2↔L3 blanket is driven mainly by **forward prediction error** (surprisal) in the training loop; Layer 2 uses it inside VI and `compute_vfe` as a scalar weight.
- **Policy precision γ**: In [`Layer3Monitor.select_policy`](../model/l3_metacognition.py), `gamma_eff` is set from **meta-awareness** \(m_t\) (clipped), scaling how strongly EFE costs \(G(\pi)\) reshape the policy posterior: `q(π) ∝ exp(log π_prior − γ · G̃)`.

The primer’s π_w / γ story matches the *roles* of these signals; exact fusion rules are implementation-specific (see [`docs/layer3_metacognition.md`](layer3_metacognition.md) and [`model/training_loop.py`](../model/training_loop.py)).

## Thoughtseeds

**Thoughtseeds** are a theoretical construct from the Vipassana meditation literature, representing discrete units of mental content. In this model, they serve as the latent space of the Layer 2 autoencoder — a low-dimensional representation of high-dimensional neural dynamics. Layer 2's encoder is paired with fixed-step variational inference (no stochastic sampling or ELBO objective).

| Thoughtseed | Meditation Interpretation |
|-------------|--------------------------|
| `attend_breath` | Sustained attention on breath object |
| `pain_discomfort` | Somatic discomfort awareness |
| `pending_tasks` | Planning / worry rumination |
| `aha_moment` | Moment of meta-cognitive recognition |
| `equanimity` | Non-reactive equanimous observation |

## Meditation States

The model cycles through 4 meditation states following the **Hasenkamp cycle**:

```
Breath Focus → Mind Wandering → Meta-Awareness → Redirect Attention → Breath Focus → ...
```

This cycle represents the attentional regulation loop observed in Vipassana meditation practice. Expert meditators traverse this cycle more efficiently (faster return to BF, shorter MW episodes).

## References

- Friston, K. (2010). The free-energy principle: a unified brain theory? *Nature Reviews Neuroscience*, 11(2), 127-138.
- Parr, T., Pezzulo, G., & Friston, K. J. (2022). *Active Inference: The Free Energy Principle in Mind, Brain, and Behavior*. MIT Press.
- Hasenkamp, W. et al. (2012). Mind wandering and attention during focused meditation. *NeuroImage*, 59(1), 750-760.
