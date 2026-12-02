# Figure to Module Map

Source of truth for generation: `run_enactive_inference.py:140-215`
(`generate_plots`). The script writes figures to `figures/` (`PLOT_DIR`,
`run_enactive_inference.py:63`) and JSON to `data/` (`OUTPUT_DIR`,
`run_enactive_inference.py:62`).

| Output file | Generating function | Module |
|-------------|--------------------|--------|
| `figures/FigS1_Convergence_{Expert,Novice}.pdf` | `plot_convergence` | `viz/convergence.py:175` |
| `figures/fig3a.pdf` | `plot_comparison` | `viz/radar_plot.py:18` |
| `figures/fig3b.pdf` | `plot_fe_and_dwell` | `viz/analysis_utils.py:394` |
| `figures/fig3c.pdf` | `plot_transitions` | `viz/analysis_utils.py:475` |
| `figures/fig4a.pdf`, `fig4b.pdf` | `plot_hierarchy_continuous` (novice, expert) | `viz/hierarchy.py:21` |
| `figures/fig5.pdf` | `plot_attractor_pca` | `viz/attractors.py:155` |
| (not part of `run`) trajectory GIF | `animate_attractor_dynamics` | `viz/animations.py:14` |

`figures/fig1.jpg` and `figures/fig2.jpg` are static images used in the root
`README.md`; no module in `viz/` writes them.

Shared helpers: `viz/plotting_utils.py:52` (`set_plot_style`), `:62`
(`save_figure`), and tail-window preparation at `viz/analysis_utils.py:37`
(`prepare_tail_data`).

## `figures/` versus `output/figures/`

The two folders hold different sets of files and come from different code
revisions.

- `figures/` matches what the current `generate_plots` writes (table above).
- `output/` is a committed earlier-layout snapshot. Nothing in the current
  scripts writes to `output/` (searched with `grep` over `*.py`). It holds
  `fig2a.pdf`, `fig2b.pdf`, `fig2c.pdf`, `fig3a.pdf`, `fig3b.pdf`, `fig4.pdf`, the
  FigS1 pair, two GIFs in `output/animations/`, and JSON in `output/data/`.
- The JSON in `output/data/` has `timesteps` = 30000 (both phenotypes) while the
  JSON in `data/` has `timesteps` = 12000. They are different runs; neither
  was deleted.

For the current protocol described by the code and README, use `data/` and
`figures/`.
