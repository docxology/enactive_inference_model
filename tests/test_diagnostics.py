"""Tests for viz/diagnostics.py."""

import pytest
import os
import numpy as np

from viz.diagnostics import (
    get_dwell_times, _calc_significance, plot_fe_and_dwell, plot_transitions
)
from utils.config import STATES


class TestGetDwellTimes:
    def test_correct_sequences(self, sample_state_history):
        # 20 BF, 15 MW, 5 MA, 10 RA, 10 BF
        res = get_dwell_times({"state_history": sample_state_history})
        assert res["breath_focus"] == [20, 10]
        assert res["mind_wandering"] == [15]
        assert res["meta_awareness"] == [5]
        assert res["redirect_attention"] == [10]

    def test_empty_history(self):
        res = get_dwell_times({})
        for s in STATES:
            assert res[s] == []


class TestCalcSignificance:
    def test_high_significance(self):
        # mean1=10, std1=1, n1=100 vs mean2=20, std2=1, n2=100
        # Huge difference, tiny error => ***
        sig = _calc_significance(10, 1, 100, 20, 1, 100)
        assert sig == "***"

    def test_no_significance(self):
        sig = _calc_significance(10, 5, 100, 10.1, 5, 100)
        assert sig == ""

    def test_small_n_ignored(self):
        sig = _calc_significance(10, 1, 1, 20, 1, 1)
        assert sig == ""


class TestPlotFeAndDwell:
    def test_creates_file(self, expert_results, novice_results, tmp_plot_path):
        # Need "dwell_times" in data
        # The plot function expects raw stats dict? No, it expects results dict or tail stats...
        # Let's check diagnostics.py: plot_fe_and_dwell(novice_data, expert_data)
        # Inside it calls get_dwell_times(novice_data).
        # get_dwell_times expects "state_history" in data.
        
        plot_fe_and_dwell(novice_results, expert_results, tmp_plot_path)
        assert os.path.exists(tmp_plot_path)


class TestPlotTransitions:
    def test_creates_file(self, expert_results, novice_results, tmp_plot_path):
        # This one expects 'transition_matrix' in data
        # We need to compute stats first because raw results don't have transition_matrix usually,
        # unless it was computed in training (it is in our new implementation).
        
        # In test_training_loop, we verified 'transition_matrix' is in results.
        plot_transitions(novice_results, expert_results, tmp_plot_path)
        assert os.path.exists(tmp_plot_path)
