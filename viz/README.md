# Visualization Modules

Plotting and analysis for training outputs and publication figures.

## Layout

| Module | Role |
|--------|------|
| `plotting_utils.py` | Style, colors, `set_plot_style`, `save_figure` |
| `convergence.py` | FigS1 convergence diagnostics |
| `radar_plot.py` | Radar / `fig3a` network profiles |
| `analysis_utils.py` | Tail windows, dwell + transition plots (`fig3b`, `fig3c`), `compute_metrics`, `print_summary` |
| `analysis.py` | Thin re-export of `compute_metrics` and `print_summary` from `analysis_utils` |
| `hierarchy.py` | `plot_hierarchy_continuous` (`fig4a` / `fig4b`) |
| `attractors.py` | PCA figure (`fig5`) |
| `animations.py` | Optional trajectory animations |

There is **no** `diagnostics.py`; dwell and transition plotting live in `analysis_utils.py`.
