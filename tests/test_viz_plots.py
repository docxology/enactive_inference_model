"""Tests for remaining viz modules: radar_plot, hierarchy, attractors."""

import pytest
import os
import numpy as np

from viz.radar_plot import plot_comparison
from viz.hierarchy import plot_hierarchy
from viz.attractors import plot_attractor_pca
from viz.analysis_utils import compute_network_profiles


class TestRadarPlot:
    def test_creates_file(self, expert_results, novice_results, tmp_plot_path):
        # Radar plot expects 'network_profiles_mean' to be pre-calculated
        # (This is usually done in main script generate_plots)
        # We must manually add it here
        from utils.config import STATES, NETWORKS
        
        kp_exp = compute_network_profiles(expert_results, STATES, NETWORKS)
        kp_nov = compute_network_profiles(novice_results, STATES, NETWORKS)
        
        expert_data = expert_results.copy()
        novice_data = novice_results.copy()
        expert_data["network_profiles_mean"] = kp_exp
        novice_data["network_profiles_mean"] = kp_nov
        
        plot_comparison(novice_data, expert_data, tmp_plot_path)
        assert os.path.exists(tmp_plot_path)


class TestHierarchyPlot:
    def test_creates_file(self, expert_results, tmp_plot_path):
        plot_hierarchy(expert_results, tmp_plot_path, level_name="Expert")
        assert os.path.exists(tmp_plot_path)

    def test_missing_data_safe(self, tmp_plot_path):
        # Should catch error and return without crashing
        plot_hierarchy({}, tmp_plot_path, "Expert")
        assert not os.path.exists(tmp_plot_path)


class TestAttractorPCA:
    def test_creates_file(self, expert_results, novice_results, tmp_plot_path):
        plot_attractor_pca(
            novice_results, expert_results, tmp_plot_path, show=False
        )
        assert os.path.exists(tmp_plot_path)
