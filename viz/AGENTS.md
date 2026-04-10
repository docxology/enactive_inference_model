# AGENTS.md — Visualization Package

> Development guidelines for AI agents and human contributors working within the `viz/` module.

---

## Output Quality & Aesthetic Guidelines

1. **Unified Plotting Approach**:
   - All plots MUST use `set_plot_style()` for standard baseline aesthetics.
   - Outputs MUST be saved via `save_figure()` to enforce correct resolutions and standardized output directories.
2. **Publication Reliability**:
   - Ensure figures output to 300 DPI, tight bounding box, using designated fonts (DejaVu Sans) directly from the utility references.
   - State colors MUST strictly follow the `STATE_COLORS` dictionary in `plotting_utils.py`.
3. **Operational Legitimacy**:
   - Focus on converged tail window calculations (`TAIL_STEPS = 2000`) for behavioral analytics.
   - Avoid creating manual test dummy variables for layout verification; always run legitimate pipelines to pull actual model data representations.
