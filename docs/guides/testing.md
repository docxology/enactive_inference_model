# Testing — Enactive Inference Model

Tests live under `tests/` and are pure CPU (no GPU, no network, no mocks of the
behavior under test).

## Run the suite

```bash
uv sync --frozen
export MPLBACKEND=Agg
export MPLCONFIGDIR="${TMPDIR:-/tmp}/mplconfig"
mkdir -p "$MPLCONFIGDIR"
uv run --frozen pytest -q
```

`pytest.ini` selects `testpaths = tests` and `-p no:deepeval`. The suite covers
configuration, mathematical helpers, L1/L2/L3 layers, Markov blankets,
phenotypes, the training loop, diagnostics and invariants, plotting modules,
the run script, and the repository-standard contract tests added in
`tests/test_repository_standard.py`. See [tests/README.md](../../tests/README.md)
for the module overview.

## Repository-standard tests

`tests/test_repository_standard.py` checks the standard docs, the
`docs/manuscript/config.yaml` `files` list and placeholder-free sections,
BibTeX records, version `1.0.0` consistency across metadata, the Apache-2.0
license text, and README/API surfaces.

## CI

- `.github/workflows/tests.yml` runs the offline CPU pytest suite with
  `uv sync --frozen` and `uv run --frozen pytest -q`.
- `.github/workflows/compliance.yml` runs the full suite, manuscript
  validation/render/check, version consistency, and the template compliance
  audit with SHA-pinned actions.
