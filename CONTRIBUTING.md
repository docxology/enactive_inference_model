# Contributing to Enactive Inference Model

1. Read [AGENTS.md](AGENTS.md), [README.md](README.md), and
   [docs/repository-standard.md](docs/repository-standard.md).
2. Create a focused branch from `main` and work in an isolated Git worktree.
3. Set up the locked environment with `uv sync --frozen` (Python 3.12 in CI)
   and create a writable Matplotlib config directory if your environment needs
   one: `export MPLCONFIGDIR="$TMPDIR/mplconfig"`.
4. Keep code, docs, `docs/manuscript/` sources, tests, and
   [CHANGELOG.md](CHANGELOG.md) in sync. `docs/manuscript/AGENTS.md` requires
   every number and `file:line` pointer to be quoted from a repository file;
   re-verify pointers with `grep -n` after source edits.
5. Run the checks in [docs/verification.md](docs/verification.md):
   - `MPLBACKEND=Agg uv run --frozen pytest -q` (CPU only, no mocks)
   - `python scripts/render_manuscript.py --root . --formats md,html` then
     `python scripts/render_manuscript.py --root . --check`
   - `python scripts/check_versioning.py`
   - the template compliance audit command recorded in `docs/verification.md`
6. Open a pull request with problem, change, and validation evidence. Required
   CI checks must pass; never bypass failing gates.

## Review expectations

- Preserve the upstream history, code, and unlicensed upstream status. The
  docxology fork's original documentation, compliance scripts, and
  repository-standard tests are Apache-2.0 (see [LICENSE](LICENSE)); do not
  claim to relicense upstream code.
- Do not invent DOIs, citations, results, or identifiers. Follow
  `docs/manuscript/AGENTS.md` for manuscript edits.
- Do not commit `.venv/`, caches, rendered `output/manuscript/` artifacts,
  secrets, or absolute local paths.
