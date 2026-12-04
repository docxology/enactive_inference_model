# Reproduction Recipe

Run the model commands from the root of a disposable checkout to preserve the
committed records and PDFs. The
[repository test workflow](https://github.com/docxology/enactive_inference_model/blob/f33b2917a73ae4a6af174021867e5b05901f8727/.github/workflows/tests.yml)
selects CPython 3.12 for the locked dependencies. The
[companion build guide](https://github.com/docxology/enactive_inference_model/blob/f33b2917a73ae4a6af174021867e5b05901f8727/docs/manuscript/README.md)
uses a separate Python 3.14 environment in the Template checkout.

```bash
uv sync --locked --python 3.12
# Use the committed records
uv run --no-sync python run_enactive_inference.py plot
uv run --no-sync python -m utils.extract_stats
uv run --no-sync pytest -q
```

The `plot` command reads the saved expert and novice runs from `data/`. If either
JSON file is missing, the command reports the expected paths and exits with status
`1` (`run_enactive_inference.py:219-228,267-278`). Plotting writes PDFs in
`figures/`. The statistics command is optional. The model runs on CPU.
Dependencies are declared in `pyproject.toml` and locked in `uv.lock`.
`pytest.ini` selects the test suite.

## Generate new records

Use the same locked environment to train both phenotypes. This command
replaces the result JSON files in `data/` and regenerates the figures.

```bash
uv run --no-sync python run_enactive_inference.py
```

## Notes

- Reproducibility rests on seed 42 (`run_enactive_inference.py:57`) and the
  seeding sites listed in [companion.md](https://github.com/docxology/enactive_inference_model/blob/a7258556dfe152941600cabb34bd37a858086b17/docs/manuscript/companion.md). Exact bitwise equality
  across platforms and torch versions is not claimed by the repository.
- Under a vault or shared-disk policy, keep the virtual environment and the uv
  cache on the same volume as the checkout (set `UV_CACHE_DIR`,
  `UV_PROJECT_ENVIRONMENT`, `TMPDIR`, and `UV_LINK_MODE=copy` for cross-volume use).
