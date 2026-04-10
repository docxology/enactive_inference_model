"""Tests for viz/analysis_utils.py (dwell, significance, diagnostic plots)."""

import os
import pytest

from viz.analysis_utils import (
    get_dwell_times,
    _calc_significance,
    plot_fe_and_dwell,
    plot_transitions,
)
from utils.config import STATES


class TestGetDwellTimes:
    def test_correct_sequences(self, sample_state_history):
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
        plot_fe_and_dwell(novice_results, expert_results, tmp_plot_path)
        assert os.path.exists(tmp_plot_path)


class TestPlotTransitions:
    def test_creates_file(self, expert_results, novice_results, tmp_plot_path):
        plot_transitions(novice_results, expert_results, tmp_plot_path)
        assert os.path.exists(tmp_plot_path)
