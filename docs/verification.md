# Verification — Enactive Inference Model

Run these commands from the repository root on the exact commit under review.
The model is CPU-only.

## 1. Full test suite (locked environment)

```bash
uv sync --frozen
export MPLBACKEND=Agg
export MPLCONFIGDIR="${TMPDIR:-/tmp}/mplconfig"
mkdir -p "$MPLCONFIGDIR"
uv run --frozen pytest -q
```

Proves: the model invariants, layer dynamics, Markov blankets, training loop,
visualization helpers, run script, and repository-standard contract tests pass
offline. Existing suites live under `tests/` (see `tests/README.md`); the
Added `tests/test_repository_standard.py` checks the standard docs, the
manuscript `files` list and placeholder-free sources, BibTeX content,
version `1.0.0` consistency across `pyproject.toml`, `__init__.py`,
`CITATION.cff`, `CHANGELOG.md`, and `docs/manuscript/config.yaml`, and the
license/README surfaces. Plotting tests need `MPLCONFIGDIR` to be writable.
Observed on adoption (Python 3.14 lockfile environment, CPU, `MPLBACKEND=Agg`):
`213 passed, 3 warnings in 81.82s`; the standard contract file alone reports
`4 passed`.

## 2. Manuscript companion validate, render, and check (offline)

```bash
python -m pip install pyyaml
python scripts/render_manuscript.py --root . --formats md,html
python scripts/render_manuscript.py --root . --check
```

Validates that the four files listed in `docs/manuscript/config.yaml`
(`companion.md`, `reproduction.md`, `figure_map.md`, `references.md`) exist,
are non-empty, and contain no `{{token}}`/`<<TOKEN>>` placeholders; renders
Markdown + HTML to the ignored `output/manuscript/` with a deterministic
`render_manifest.json`; `--check` confirms source and output SHA-256 digests
match the manifest. This is a source-grounded companion document, not the
subject paper; the pinned Template pipeline for the full combined PDF is
described in [docs/manuscript/README.md](manuscript/README.md).

## 3. Version consistency

```bash
python scripts/check_versioning.py
```

Expected: `PASS pyproject version: 1.0.0`, `PASS CITATION.cff version: 1.0.0`,
`PASS CHANGELOG newest: 1.0.0`.

## 4. Repository compliance audit

```bash
python -m pip install pyyaml
git clone --quiet https://github.com/docxology/template_docxology_public.git /tmp/template_docxology_public
python /tmp/template_docxology_public/scripts/check_compliance.py --root .
```

Expected: all required checks pass. One recommended warning is expected:
`versioning.package` reports no `src/<package>/__init__.py` because this
repository uses a root-level package layout (`__init__.py`, `model/`, `utils/`,
`viz/`), documented in `compliance_profile.yaml`.

## CI

`.github/workflows/tests.yml` runs the offline CPU pytest suite. The added
`.github/workflows/compliance.yml` runs the full pytest suite, manuscript
validation/render/check, version consistency, and the compliance audit with
SHA-pinned actions (`actions/checkout`, `astral-sh/setup-uv`,
`actions/setup-python`).
