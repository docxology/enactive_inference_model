# Data Outputs

This directory stores JSON trajectories from [`run_enactive_inference.py`](../run_enactive_inference.py):

- `training_results_expert_seed42.json`
- `training_results_novice_seed42.json`

Each file is one full run (`TOTAL_STEPS` = 12 000 by default: train / eval / plot segments). See [`docs/data_format.md`](../docs/data_format.md) for field definitions. Do not commit hand-edited or synthetic JSON; regenerate via the CLI when possible.
