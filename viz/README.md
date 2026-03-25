# Visualization Modules

This directory handles all plotting and figure generation for the Enactive Inference Model publications and output training logs.

## Structure

- `plotting_utils.py`: Centralized plot constants, styles (`set_plot_style()`, `save_figure()`), and figure standards.
- `convergence.py`: Rolling loss and state occupancy plots.
- `attractors.py`: PCA trajectories visualization.
- `diagnostics.py`, `hierarchy.py`, `radar_plot.py`: Handlers for dwelling dynamics, layer communication flows, and behavioral signatures.
- `analysis.py`, `analysis_utils.py`: Metrics aggregation scripts emphasizing behaviors across tail windows.
- `animations.py`: Trajectory animation and interactive tracking over model epochs.
