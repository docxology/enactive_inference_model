# Layer 3: Metacognitive Monitor

> Policy–habit conflict, meta-awareness, and precision on policy evidence.

**Source**: [`model/l3_metacognition.py`](../model/l3_metacognition.py)  
**Class**: `Layer3Monitor(nn.Module)`

---

## Role

Layer 3 maintains:

1. **Habit priors** over policies — per-state smoothed pseudo-counts updated from E-step posteriors (`update_policy_state`).
2. **Meta-awareness** \(m_t\) — a scalar in \([0,1]\) from **conflict** between evidence-based and habit-based policy distributions, **gated** by thoughtseed-based “ignition”.
3. **Policy selection** — combines dwell priors, habit log-priors, and EFE costs \(G(\pi)\) with precision \(\gamma_t = m_t\) (via `select_policy`).

There is **no** `META_THOUGHTSEED_WEIGHTS` table in `utils/config.py`; meta-awareness is computed entirely in `Layer3Monitor`.

---

## Data interfaces

**Sensory (L2 → L3)** via `MarkovBlanketL2L3`:

- `state_belief`, `policy_candidates`, `policy_priors`, `policy_costs`, `thoughtseed_activations`

**Active (L3 → L2)**:

- `precision_sensory` (default 0.5 after reset)

---

## Meta-awareness: `update_meta_awareness_from_conflict`

**Inputs**

- `g_vals`: list of normalized EFE costs per candidate policy (same order as `policy_candidates` in the blanket).
- `state_belief`: discrete belief \(q(s)\) over `STATES`.
- Optional `gate_belief` (unused in the default path; gate uses thoughtseeds).

**Mechanism (summary)**

1. Build an **ignition gate** from thoughtseed activations: combine `aha_moment` + `equanimity` minus distractor mass (`max(pain_discomfort, pending_tasks)`), clipped to \([0,1]\).
2. Form **evidence** posterior \(q_{\text{evid}} \propto \exp(-\tilde G)\) with normalized scores.
3. Form **habit** distribution \(q_{\text{habit}}\) from `_habit_log_prior` (belief-weighted learned priors).
4. **Conflict**: \(1 - \exp(-\mathrm{KL}(q_{\text{evid}} \| q_{\text{habit}}))\), scaled by the gate, plus ambient floor `CLIP_MIN`.
5. **Smooth** with `_ou_update_meta` (OU dynamics toward the conflict target).

**Output**: scalar meta-awareness used as `meta_precision` in `select_policy` (raises `ValueError` if missing).

---

## Policy selection: `select_policy`

```
log π_prior = log π_dwell + (1 − m_t) · log π_habit
q(π) ∝ exp(log π_prior − γ_t · G̃(π)),   γ_t = clip(m_t)
```

`meta_precision` must be supplied (the training loop passes meta-awareness from `update_meta_awareness_from_conflict`).

---

## Habit learning

`update_policy_state(state_belief, q_pi, candidates=None)` performs a Dirichlet-like EMA toward the current policy posterior with rate \(\kappa = 1 / \text{BPTT window length}\).

**Index convention**: `_learned_alpha` is always stored in `STATES` order. E-step policy vectors (`priors`, `g_vals`, `q_pi`) arrive in candidate order (`get_policy_candidate_order(current_state)`), so `select_policy`, `update_meta_awareness_from_conflict`, and `update_policy_state` accept a `candidates` argument and reindex those vectors into `STATES` order before comparing or storing them. `select_policy` returns the posterior in the same candidate order as its inputs. When `candidates` is `None`, vectors are assumed to already be in `STATES` order.

---

## Training loop coupling

[`model/training_loop.py`](../model/training_loop.py) order (after L2 policy evaluation):

1. `update_meta_awareness_from_conflict(g_vals, state_belief, gate_belief)`
2. `select_policy(..., meta_precision=meta_awareness)`
3. `action_from_policy` on L2
4. Blend `mu_x` for L1 using meta-awareness between state attractor and policy `mu_x`

Precision for VFE/VI comes from forward surprisal on the L2→L3 blanket (`precision_sensory`), not from meta-awareness.
