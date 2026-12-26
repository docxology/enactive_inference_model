# Changelog

All notable changes to `enactive_inference_model` (docxology fork) are documented
here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added

- Docxology public-repository standard surfaces: `CONTRIBUTING.md`,
  `compliance_profile.yaml`, `run.sh`, `docs/documentation-index.md`,
  `docs/repository-standard.md`, `docs/verification.md`, `docs/guides/`
  (getting started, testing, manuscript rendering, versioning and releases),
  `docs/api/index.md` alongside the existing `docs/api/README.md`, and
  `docs/releases/v1.0.0.md`.
- `docs/manuscript/config.yaml` now declares `paper.version: "1.0.0"` and the
  ordered `files` list for the four existing companion sections
  (`companion.md`, `reproduction.md`, `figure_map.md`, `references.md`), plus a
  reviewed `references.bib` containing the verified arXiv records and
  repository metadata (no invented DOIs).
- `scripts/render_manuscript.py`, `scripts/check_versioning.py`, and
  `tests/test_repository_standard.py` (stdlib-only contract tests for docs,
  manuscript sections, version agreement, license, and README/API surfaces).
- `.github/workflows/compliance.yml` with SHA-pinned actions running the full
  pytest suite, manuscript validation/render/check, version consistency, and
  the template compliance audit; existing `tests.yml` preserved.
- `CITATION.cff` records `version: 1.0.0`, `date-released: 2026-12-25`, and
  `license: Apache-2.0`; `LICENSE` (Apache License 2.0), `VERSION`,
  `STANDALONE.md`, `.zenodo.json`, and `codemeta.json` complete the release
  metadata. The upstream repository carries no license file; upstream history
  and code are kept intact.

## [1.0.0] - 2026-12-25

### Added
- Three-layer enactive inference model, simulation runner, analysis utilities, visualization pipeline, and test suite.
- Project license, completed citation/release metadata, API documentation, and standalone guide.

## Historical

- Fork/derivation from the upstream enactive inference model (prakash-kavi/enactive_inference_model); see CITATION.cff for authors and preferred citation.
