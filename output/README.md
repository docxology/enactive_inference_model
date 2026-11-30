# Model Outputs

This is the central staging directory for locally generated results deriving from `run_enactive_inference.py`. 

## Folders
- `animations/`: Contains trace visuals tracking component steps.
- `data/`: Contains raw JSON array iterations representing full L1, L2, and L3 progression states.
- `figures/`: Stores output PDFs formatting performance analysis graphs.

## Status

`output/` is a committed earlier-layout snapshot. The current `run_enactive_inference.py` writes JSON to `data/` and figures to `figures/`, and nothing in the current scripts writes here. The JSON in `output/data/` records `timesteps` = 30000, whereas `data/` records 12000 (the protocol in the root README). Nothing here was removed. See [`../docs/figures.md`](../docs/figures.md) and [`../docs/manuscript/figure_map.md`](../docs/manuscript/figure_map.md).
