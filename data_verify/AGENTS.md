# AGENTS.md — Data Verify 

> Guidelines managing JSON logs structured in `data_verify/`.

---

## Benchmark Integrity

1. **Test Validation Data**: This directory acts as the stable baseline for expected inference model capabilities. Do not change or modify elements unless the underlying model architecture legitimately warrants resetting structural baseline values.
2. **Actual System Outputs**: Verification files must strictly map outcomes born from legitimate functional operations—do not mock internal dictionary constructs or create partial proxy log formats.
