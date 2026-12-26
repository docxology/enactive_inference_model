# Enactive Inference Model API

The public Python surface is organized around the three-layer model and supporting utilities:

- [`../../docs/api_reference.md`](../../docs/api_reference.md) — model configuration, layer dynamics, simulation runner, and analysis interfaces.
- [`../../docs/visualization_api.md`](../../docs/visualization_api.md) — plotting and figure helpers under `viz/`.
- [`../../docs/configuration.md`](../../docs/configuration.md) — phenotype and experiment configuration keys.
- [`../../docs/data_format.md`](../../docs/data_format.md) — saved JSON result schema consumed by analysis/figures.

Core packages: `model/` (Layer 1 neural dynamics, Layer 2 thoughtseed inference, Layer 3 metacognition), `utils/` (training/analysis helpers), `viz/` (publication figures), and `run_enactive_inference.py` (CLI entry point). See [../README.md](../README.md) for the docs index.
