# Getting started — Enactive Inference Model

The repository models a three-layer active-inference account of
focused-attention meditation and produces the saved JSON results and figures
described in [README.md](../../README.md).

## Requirements

- Python 3.12 (CI lockfile environment) with [uv](https://docs.astral.sh/uv/)
- CPU only; no GPU is required
- Python 3.11+ with `pyyaml` for the repository-standard render/audit scripts

## Set up and run the tests

```bash
uv sync --frozen
export MPLBACKEND=Agg
export MPLCONFIGDIR="${TMPDIR:-/tmp}/mplconfig"
mkdir -p "$MPLCONFIGDIR"
uv run --frozen pytest -q
```

## Run the model

Run commands from the repository root so `run_enactive_inference.py` resolves:

```bash
uv run --no-sync python run_enactive_inference.py plot   # figures from committed data/
uv run --no-sync python run_enactive_inference.py        # full train + save + plot
uv run --no-sync python -m utils.extract_stats           # optional summary
```

A full training run replaces the JSON files in `data/` and regenerates the
figures in `figures/`; see [reproduction.md](../manuscript/reproduction.md).
For the standard checks, see [verification.md](../verification.md).
