"""Tests for viz/plotting_utils.py."""

import os
import pytest
import matplotlib.pyplot as plt

from viz.plotting_utils import (
    STATE_COLORS, NETWORK_COLORS, THOUGHTSEED_COLORS, STATE_DISPLAY_NAMES,
    set_plot_style, save_figure,
)
from utils.config import STATES, NETWORKS, THOUGHTSEEDS


class TestConstants:
    def test_state_colors_complete(self):
        for s in STATES:
            assert s in STATE_COLORS

    def test_network_colors_complete(self):
        for n in NETWORKS:
            assert n in NETWORK_COLORS

    def test_thoughtseed_colors_complete(self):
        for ts in THOUGHTSEEDS:
            assert ts in THOUGHTSEED_COLORS

    def test_display_names_complete(self):
        for s in STATES:
            assert s in STATE_DISPLAY_NAMES


class TestSetPlotStyle:
    def test_sets_rc_params(self):
        set_plot_style()
        # Check a few key params
        assert plt.rcParams["figure.dpi"] >= 100
        assert plt.rcParams["axes.linewidth"] > 0


class TestSaveFigure:
    def test_saves_file(self, tmp_path):
        fig = plt.figure()
        ax = fig.add_subplot(111)
        ax.plot([1, 2, 3], [1, 2, 3])
        
        path = tmp_path / "test_fig.png"
        save_figure(fig, str(path), label="Test Plot")
        
        assert path.exists()
        assert path.stat().st_size > 0
        plt.close(fig)

    def test_handles_no_path(self):
        fig = plt.figure()
        # Should not crash
        save_figure(fig, None)
        plt.close(fig)
