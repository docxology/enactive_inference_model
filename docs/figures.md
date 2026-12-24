# Figures Reference

> Generated figures, filenames, and source modules (aligned with [`run_enactive_inference.py`](../run_enactive_inference.py)).

---

## Figure overview

| Output file(s) | Source module | Description |
|----------------|---------------|-------------|
| `FigS1_Convergence_Expert.pdf`, `FigS1_Convergence_Novice.pdf` | `viz/convergence.py` | Full-run loss + cumulative state occupancy (eval/plot spans shaded) |
| `fig3a.pdf` | `viz/radar_plot.py` | Radar network profiles (tail window) |
| `fig3b.pdf` | `viz/analysis_utils.py` | Dwell-time bars + Welch t-test brackets |
| `fig3c.pdf` | `viz/analysis_utils.py` | Transition heatmaps (tail window) |
| `fig4a.pdf`, `fig4b.pdf` | `viz/hierarchy.py` | `plot_hierarchy_continuous` — novice / expert |
| `fig5.pdf` | `viz/attractors.py` | Joint PCA of thoughtseeds and networks |

---

## `figures/` versus `output/figures/`

The current CLI writes figures to `figures/` only (`PLOT_DIR` in
`run_enactive_inference.py`, line 63) and JSON to `data/`. The `output/` tree is a
committed earlier-layout snapshot that no current script writes to. Its
`output/figures/` holds `fig2a.pdf`, `fig2b.pdf`, `fig2c.pdf`, `fig3a.pdf`,
`fig3b.pdf`, `fig4.pdf` and the two FigS1 PDFs, so the numbering differs from the table above (for
example `fig4.pdf` there versus `fig4a.pdf`/`fig4b.pdf` and `fig5.pdf` in `figures/`).
Its JSON in `output/data/` has `timesteps` = 30000, against 12000 in `data/`.
Neither folder was changed. Checked against `run_enactive_inference.py:62-63`
and the committed file listings; details in
[manuscript/figure_map.md](manuscript/figure_map.md).

---

## FigS1: Convergence

**Function**: `plot_convergence(results, save_path, ...)`

Rolling loss, cumulative state occupancy, optional highlight spans for eval (`TRAIN_STEPS` … `TRAIN_STEPS+EVAL_STEPS`) and plot (`…+PLOT_STEPS`).

---

## Fig 3a–c: Comparative diagnostics (tail window)

The CLI passes the last `PLOT_STEPS` timesteps (`prepare_tail_data` / tail slicing) into:

- `plot_comparison` → **fig3a.pdf**
- `plot_fe_and_dwell` → **fig3b.pdf**
- `plot_transitions` → **fig3c.pdf**

`plot_fe_and_dwell` passes the save label `fig3b_dwell` to `save_figure` (log line matches the `fig3b` filename stem).

---

## Fig 4a–b: Hierarchy

**Function**: `plot_hierarchy_continuous(data, save_path, level_name)`

Continuous thoughtseed traces (L2) and network traces (L1) with meta-awareness (L3).

---

## Fig 5: PCA attractors

**Function**: `plot_attractor_pca(novice_data, expert_data, save_path)`

---

## Style

All figures use `viz/plotting_utils.set_plot_style()` and `save_figure()` (300 DPI, tight layout, DejaVu Sans).
