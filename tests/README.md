# Testing Suite

This directory contains `pytest` unit, integration, and mathematical assertions enforcing the logic and convergence properties of the Enactive Inference Model.

## Structure

- Module-specific test files ensuring accurate gradients, exact structural dimensions, precision properties and bounded outcomes (e.g., `test_l1_generative_process.py`, `test_l2_recognition.py`, `test_math_utils.py`, `test_config.py`).
- Testing configuration fixtures (`conftest.py`) mapping inputs correctly.
- Component analyses covering all logic dependencies.

## Running

From the repository root, after `uv sync`:

```bash
uv run pytest -q
```

`pytest.ini` sets `testpaths = tests` and `-p no:deepeval`. CPU only. In a read-only or sandboxed environment, point `MPLCONFIGDIR` at a writable directory, otherwise Matplotlib cannot build its font cache and the plotting tests fail with "Failed to find font DejaVu Sans". Run in the isolated environment used for the docs commits (suite result: 191 tests passed with this command on 2026-11-30).
