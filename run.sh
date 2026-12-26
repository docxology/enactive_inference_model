#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

# Full CPU test suite in the locked environment (requires uv).
MPLBACKEND=Agg uv run --frozen pytest -q

# Repository-standard offline manuscript validation/render and version check.
PYTHON="${PYTHON:-python3}"
"$PYTHON" scripts/render_manuscript.py --root . --formats md,html
"$PYTHON" scripts/render_manuscript.py --root . --check
"$PYTHON" scripts/check_versioning.py
