# Changelog

All notable changes to `enactive_inference_model` (docxology fork) are documented
here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

## [1.0.0] - 2026-12-26

### Added

- Docxology public-repository standard surfaces: `LICENSE` (Apache-2.0 for the
  fork's original documentation, compliance scripts, and repository-standard
  tests; upstream model code remains unlicensed by upstream), `CONTRIBUTING.md`,
  `CHANGELOG.md`, `codemeta.json`, `compliance_profile.yaml`, `run.sh`.
- Documentation tree: `docs/documentation-index.md`,
  `docs/repository-standard.md`, `docs/verification.md`, `docs/guides/`
  (getting started, testing, manuscript rendering, versioning and releases),
  `docs/api/README.md` and `docs/api/index.md` index of the public API.
- `docs/manuscript/config.yaml` now records `paper.version: "1.0.0"` and the
  ordered `files` list for the existing companion sections (`companion.md`,
  `reproduction.md`, `figure_map.md`, `references.md`), plus a reviewed
  `references.bib` containing the verified arXiv records and repository
  metadata (no invented DOIs).
- `scripts/render_manuscript.py`, `scripts/check_versioning.py`, and
  `tests/test_repository_standard.py` for offline validation of manuscript
  sources, digests, version consistency, and license/docs surfaces.
- `.github/workflows/compliance.yml` with SHA-pinned actions running the full
  pytest suite, manuscript validation/render/check, version consistency, and
  the template compliance audit; existing `tests.yml` preserved.
- `CITATION.cff` now carries `version: "1.0.0"` and `license: "Apache-2.0"`.
