# AGENTS.md — Core Model Directory

> Development guidelines for AI agents and human contributors working within the `model/` module.

---

## Core Invariants

1. **Never Mock or Fake**: All methods must use real implementations. No mock objects, stub functions, or fake data generators. Every function must be fully functional and produce real outputs.
2. **Numerical Stability**: 
   - All probability values are clamped to `[CLIP_MIN, CLIP_MAX]`.
   - Log-probability inputs use `clamp_for_log(x, EPS)` to avoid `log(0)`.
   - Forward weight `w_fwd` is clamped to `[0.5, 2.0]`.
   - Gradient clipping at `max_norm=1.0` in BPTT.
3. **Tensor Conventions**:
   - Network activations `x ∈ ℝ⁴` ordered as `[DMN, VAN, DAN, FPN]`.
   - Thoughtseed activations `z ∈ [0,1]⁵` ordered as `[attend_breath, pain_discomfort, pending_tasks, aha_moment, equanimity]`.

## Architecture Responsibilities
- Layer 1 handles brain network dynamics.
- Layer 2 performs VAE/forward model recognition and policy selection.
- Layer 3 tracks meta-awareness.
- BPTT balances model gradients realistically, maintaining mathematical consistency in loss logic.
