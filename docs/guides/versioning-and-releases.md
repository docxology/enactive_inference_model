# Versioning and releases — Enactive Inference Model

Current version: `1.0.0` (Semantic Versioning).

## Where the version appears

| File | Field |
| --- | --- |
| `pyproject.toml` | `[project].version = "1.0.0"` |
| `__init__.py` (root package) | `__version__ = "1.0.0"` |
| `CITATION.cff` | `version: "1.0.0"` |
| `CHANGELOG.md` | newest released heading `## [1.0.0] - 2026-12-26` |
| `docs/manuscript/config.yaml` | `paper.version: "1.0.0"` |
| `codemeta.json` | `"version": "1.0.0"` |

Check consistency with:

```bash
python scripts/check_versioning.py
```

The compliance checker additionally checks `CITATION.cff` `version` and
`CHANGELOG.md`; its `versioning.package` warning is expected because the
package uses a root-level layout rather than `src/<package>/__init__.py`
(see [../repository-standard.md](../repository-standard.md)).

## License and citation

`CITATION.cff` keeps the verified arXiv metadata for the subject paper
(`arXiv:2607.14833`) and carries `license: "Apache-2.0"` plus
`version: 1.0.0`; the repository is released under the Apache License 2.0
(root `LICENSE`, `codemeta.json`). The upstream repository carries no license
file; upstream history and code are kept intact. Do not invent DOIs or alter
citation claims without verified sources.

## Release checklist

1. Run all commands in [../verification.md](../verification.md).
2. Update `CHANGELOG.md`, `CITATION.cff`, `codemeta.json`, and
   `docs/releases/v<version>.md`.
3. Merge with green CI; tag only with maintainer authorization. Never move or
   delete tags or minted DOIs.
