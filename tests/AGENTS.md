# AGENTS.md — Tests

> Development guidelines for AI agents and human contributors working within the `tests/` module.

---

## Rigor & Faux-Data Adherence

1. **Zero-Mock Policy Implementation**: Tests must utilize actual class instantiations, genuine configuration settings, and structural dimensions. Do not deploy mock objects; verify boundaries by testing actual responses.
2. **Coverage Principles**: All hierarchical stages (L1 generative processes, L2 Recognition logic, and L3 meta-awareness) must be fully validated. Functional boundaries (e.g. Markov Blankets smoothing operations) should maintain complete functional parity.
3. **Mathematical Assertions**:
   - Probabilities and precisions MUST not trigger NaN outcomes, demonstrating valid bounded ranges (`[0, 1]`).
   - Log-priors require validating correct clamping bounds, specifically verifying gradient stability.
