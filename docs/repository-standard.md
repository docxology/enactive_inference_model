# Repository standard compliance — Enactive Inference Model

This repository follows the docxology public-repository standard described in
`docxology/template_docxology_public` (`compliance_profile.yaml`, version 0.1.0).

## Status

- Required layout: `docs/`, `docs/manuscript/`, `docs/api/`, `docs/guides/`,
  `tests/`, `.github/workflows/`.
- Release metadata: `README.md`, `LICENSE`, `CITATION.cff`, `CHANGELOG.md`,
  `AGENTS.md`, `CONTRIBUTING.md`, `pyproject.toml`, `codemeta.json`,
  `compliance_profile.yaml`, `run.sh`.
- Verification: see [verification.md](verification.md).

## Root-level package layout (accepted warning)

The Python package lives at the repository root rather than `src/`:

- root `__init__.py` declares `__version__ = "1.0.0"`;
- importable packages are `model/`, `utils/`, and `viz/`, declared in
  `pyproject.toml` under `[tool.hatch.build.targets.wheel]`;
- the CLI is `run_enactive_inference.py`.

Because of this layout the compliance checker reports a non-blocking
recommended warning `versioning.package: no src/<package>/__init__.py found`.
The mapping is declared in `compliance_profile.yaml`, and
`tests/test_repository_standard.py` asserts version `1.0.0` agreement across
`pyproject.toml`, `__init__.py`, `CITATION.cff`, `CHANGELOG.md`, and
`docs/manuscript/config.yaml`.

## Manuscript companion

`docs/manuscript/config.yaml` records `paper.version: "1.0.0"` and lists the
four existing companion sections (`companion.md`, `reproduction.md`,
`figure_map.md`, `references.md`), all non-empty and free of unresolved
placeholders, with a reviewed `references.bib`. The companion is fork
documentation, not the subject paper; it adds no new scientific claims.

## License and citation

This repository is released under the Apache License 2.0 (root `LICENSE`,
`CITATION.cff` with `license: "Apache-2.0"`, `codemeta.json`, `.zenodo.json`).
The upstream `prakash-kavi/enactive_inference_model` repository carries no
license file; upstream history and code are kept intact. `CITATION.cff` keeps
the verified arXiv metadata (`arXiv:2607.14833`) and no DOI. See
[manuscript/references.md](manuscript/references.md) for provenance.

## Deviations/notes

- There is no invented DOI; `CITATION.cff` keeps the verified arXiv metadata
  (`arXiv:2607.14833`) and no DOI.
- `docs/api/index.md` is a curated index of the root-level modules, not
  machine-generated; update it with API changes.
