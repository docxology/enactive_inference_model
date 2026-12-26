# Standalone guide

This repository is self-contained: the model, utilities, and visualization packages live under `model/`, `utils/`, and `viz/` with dependencies declared in `pyproject.toml`.

```bash
uv sync --frozen
uv run --frozen pytest -q
uv run python run_enactive_inference.py --help
```

See [docs/README.md](docs/README.md) for the API reference and manuscript/companion notes, and [CITATION.cff](CITATION.cff) for citation metadata.
