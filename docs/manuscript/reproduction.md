# Reproduction Recipe

Run the model commands from the repository root. The
[repository test workflow](https://github.com/docxology/enactive_inference_model/blob/f33b2917a73ae4a6af174021867e5b05901f8727/.github/workflows/tests.yml)
selects CPython 3.12 for the locked dependencies. The
[companion build guide](https://github.com/docxology/enactive_inference_model/blob/f33b2917a73ae4a6af174021867e5b05901f8727/docs/manuscript/README.md)
uses a separate Python 3.14 environment in the Template checkout.

```bash
uv sync --locked --python 3.12
uv run --no-sync python run_enactive_inference.py
uv run --no-sync python run_enactive_inference.py plot
uv run --no-sync python -m utils.extract_stats
uv run --no-sync pytest -q
```

The `plot` command reads saved runs from `data/`. The statistics command is
optional. The model runs on CPU. Dependencies are declared in `pyproject.toml` and
locked in `uv.lock`. The test suite is selected by `pytest.ini`.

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
