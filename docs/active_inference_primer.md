# Active Inference Primer

> Key concepts from the Active Inference framework used in this model.

---

## Free Energy Principle

The **Free Energy Principle (FEP)** proposes that biological systems minimize **variational free energy** — an upper bound on surprise (negative model evidence). This model implements FEP through:

- **Generative model** (Layer 1): Produces sensory data (network activations)
- **Recognition model** (Layer 2): Infers hidden causes (thoughtseeds) from observations
- **Metacognition** (Layer 3): Monitors inference quality

## Variational Free Energy

For this model, the VFE decomposes as:

```
F = Surprise (reconstruction error) + Complexity (KL divergence from prior)
```

Minimizing F simultaneously:

1. Improves **accuracy** (better reconstruction)
2. Maintains **simplicity** (staying close to prior beliefs)

## Active Inference

Classical inference is passive (updating beliefs given observations). **Active inference** adds action: the agent selects policies that minimize **expected free energy** — the anticipated VFE under a candidate action.

In this model, Layer 2 performs active inference:

- **Perception**: Encode observations → update beliefs about thoughtseeds
- **Action**: Select policies (stay in state or transition) that minimize expected surprise

## Expected Free Energy (EFE)

For each candidate policy π:

```
G(π) = Risk + Ambiguity
     = KL(predicted ‖ preferred) + H(predicted)
```

- **Risk**: How far the predicted outcome diverges from preferred observations
- **Ambiguity**: How uncertain the prediction is

Lower G → more attractive policy.

## Markov Blankets

A **Markov blanket** separates internal from external states through:

- **Sensory states**: Bottom-up observations
- **Active states**: Top-down actions

In this model, blankets separate Layer 1 from Layer 2, and Layer 2 from Layer 3. Each layer only communicates through its blanket interfaces.

## Precision

**Precision** is the inverse variance (confidence) of a signal. Higher precision = stronger influence. In this model:

- **Sensory precision** (π_w): How much to trust bottom-up observations vs. prior beliefs
  - High π_w → weight recognition (encoder output)
  - Low π_w → weight prior (state-conditioned priors)
- **Policy precision** (γ): How confident the agent is in its policy selection
  - High γ → one policy dominates
  - Low γ → uniform policy distribution

## Thoughtseeds

**Thoughtseeds** are a theoretical construct from the Vipassana meditation literature, representing discrete units of mental content. In this model, they serve as the latent space of the VAE — a low-dimensional representation of high-dimensional neural dynamics.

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
