# AGENTS.md — Utils Module

> Development guidelines for AI agents and human contributors working within the `utils/` module.

---

## Invariants & Design Principles

1. **State Names Convention**: Always use full internal names (`'breath_focus'`, `'mind_wandering'`, `'meta_awareness'`, `'redirect_attention'`).
2. **Coupling Polarity**: In `THETA_BASE`, positive entries represent inhibition, negative entries represent synergy.
3. **Never Mock**: No mock objects, stubs, or placeholder mathematical shortcuts. Use verifiable probability, KL divergence, entropy, and variational mathematics functions.
4. **Consistency**: Any addition to STATES, NETWORKS, or THOUGHTSEEDS must update the respective order of arrays, priors, weights across both configuration dictionaries and plotting utilities (`viz/plotting_utils.py`).
