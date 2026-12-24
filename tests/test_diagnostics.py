"""Tests for viz/analysis_utils.py (dwell, significance, diagnostic plots)."""

import os
import pytest
from scipy import stats as scipy_stats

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

    def test_small_sample_uses_t_distribution(self):
        # t = 10 with Welch df = 2 gives two-sided p ~= 0.0099 ("**"), not "***".
        sig = _calc_significance(10, 1, 2, 20, 1, 2)
        assert sig == "**"

    @pytest.mark.parametrize(
        "mean1,std1,n1,mean2,std2,n2",
        [
            (10.0, 1.0, 100, 20.0, 1.0, 100),
            (10.0, 5.0, 100, 10.1, 5.0, 100),
            (10.0, 1.0, 2, 20.0, 1.0, 2),
            (10.0, 2.0, 8, 15.0, 3.0, 12),
            (10.0, 1.0, 3, 13.0, 1.5, 3),
        ],
    )
    def test_agrees_with_scipy_welch(self, mean1, std1, n1, mean2, std2, n2):
        p_value = float(
            scipy_stats.ttest_ind_from_stats(
                mean1, std1, n1, mean2, std2, n2, equal_var=False
            ).pvalue
        )
        expected = (
            "***" if p_value < 0.001
            else "**" if p_value < 0.01
            else "*" if p_value < 0.05
            else ""
        )
        assert _calc_significance(mean1, std1, n1, mean2, std2, n2) == expected


class TestPlotFeAndDwell:
    def test_creates_file(self, expert_results, novice_results, tmp_plot_path):
        plot_fe_and_dwell(novice_results, expert_results, tmp_plot_path)
        assert os.path.exists(tmp_plot_path)


class TestPlotTransitions:
    def test_creates_file(self, expert_results, novice_results, tmp_plot_path):
        plot_transitions(novice_results, expert_results, tmp_plot_path)
        assert os.path.exists(tmp_plot_path)
