# Reproduction Recipe

Run everything from the repository root. The project is CPU only (root
`README.md`, Quick Start).

```bash
uv sync                                    # installs numpy<2, torch>=2, matplotlib, scikit-learn, pandas, seaborn, pytest
uv run python run_enactive_inference.py    # run: train both phenotypes, save JSON to data/, write figures to figures/
uv run python run_enactive_inference.py plot   # plot only, from existing data/training_results_*_seed42.json
uv run python -m utils.extract_stats        # optional: summary statistics from saved JSON
uv run pytest -q                           # test suite (pytest.ini: testpaths = tests)
```

Dependencies are declared in `pyproject.toml` and locked in `uv.lock`.

## Notes

- `run` overwrites `data/training_results_*_seed42.json` and the figures in
  `figures/`. Work in a branch or copy if you want to keep the committed
  versions.
- Reproducibility rests on seed 42 (`run_enactive_inference.py:57`) and the
  seeding sites listed in [companion.md](https://github.com/docxology/enactive_inference_model/blob/a7258556dfe152941600cabb34bd37a858086b17/docs/manuscript/companion.md). Exact bitwise equality
  across platforms and torch versions is not claimed by the repository.
- Under a vault or shared-disk policy, keep the virtual environment and the uv
  cache on the same volume as the checkout (set `UV_CACHE_DIR`,
  `UV_PROJECT_ENVIRONMENT`, `TMPDIR`, and `UV_LINK_MODE=copy` for cross-volume use).
