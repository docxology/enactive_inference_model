"""Tests for viz/convergence.py."""

import pytest
import numpy as np
import os

from viz.convergence import (
    rolling_mean, rolling_std, cumulative_state_fraction, plot_convergence
)
from utils.config import STATES


class TestRollingMean:
    def test_known_values(self):
        arr = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        # Window 3:
        # [NaN, NaN, 2.0, 3.0, 4.0]
        res = rolling_mean(arr, window=3)
        assert np.isnan(res[0])
        assert np.isnan(res[1])
        assert res[2] == 2.0  # (1+2+3)/3
        assert res[4] == 4.0  # (3+4+5)/3

    def test_empty(self):
        res = rolling_mean(np.array([]), 5)
        assert res.size == 0

    def test_window_too_large(self):
        arr = np.array([1.0, 2.0])
        res = rolling_mean(arr, window=5)
        assert np.all(np.isnan(res))


class TestRollingStd:
    def test_constant_zero_std(self):
        arr = np.array([5.0, 5.0, 5.0, 5.0])
        res = rolling_std(arr, window=3)
        assert res[3] == 0.0

    def test_known_std(self):
        # [1, 2, 3], mean=2, var= ((1-2)^2 + (2-2)^2 + (3-2)^2)/3 = 2/3 ~= 0.66
        # std = sqrt(0.66) ~= 0.816
        arr = np.array([1.0, 2.0, 3.0])
        res = rolling_std(arr, window=3)
        assert res[2] == pytest.approx(np.std([1, 2, 3]), abs=1e-5)


class TestCumulativeStateFraction:
    def test_fractions(self):
        states = ["A", "B", "A", "B"]
        # i=0: A=1/1=1, B=0
        # i=1: A=1/2=0.5, B=1/2=0.5
        # i=2: A=2/3=0.66, B=1/3=0.33
        # i=3: A=2/4=0.5, B=2/4=0.5
        
        # We need to mock STATES in the module for this test, or just use real STATES
        # Using real states for simplicity
        history = [STATES[0], STATES[1], STATES[0], STATES[1]]
        fractions = cumulative_state_fraction(history)
        
        assert fractions[STATES[0]][0] == 1.0
        assert fractions[STATES[1]][0] == 0.0
        assert fractions[STATES[0]][3] == 0.5


class TestPlotConvergence:
    def test_creates_file(self, expert_results, tmp_plot_path):
        plot_convergence(expert_results, tmp_plot_path)
        assert os.path.exists(tmp_plot_path)
        assert os.path.getsize(tmp_plot_path) > 0
