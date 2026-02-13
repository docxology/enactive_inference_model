"""Tests for viz/analysis.py — compute_metrics and print_summary."""

import pytest
from viz.analysis import compute_metrics, print_summary
from viz.analysis_utils import TAIL_STEPS
from utils.config import STATES


class TestComputeMetrics:
    def test_basic_keys(self, expert_results):
        m = compute_metrics(expert_results, use_tail=True)
        assert "experience_level" in m
        assert m["experience_level"] == "expert"
        assert "timesteps" in m
        assert m["timesteps"] == 100

    def test_analyzed_steps_tail(self, expert_results):
        # 100 steps total, tail default is 2000 => analyzed = 100
        m = compute_metrics(expert_results, use_tail=True)
        assert m["analyzed_steps"] == 100

    def test_analyzed_steps_no_tail(self, expert_results):
        m = compute_metrics(expert_results, use_tail=False)
        assert m["analyzed_steps"] == 100

    def test_metrics_content(self, expert_results):
        m = compute_metrics(expert_results)
        # Check dwell times
        for s in STATES:
            assert f"avg_dwell_{s}" in m
        # Check transitions
        assert "num_transitions" in m
        assert "mw_to_ma_rate" in m
        # Check FE
        assert "initial_fe" in m
        assert "final_fe" in m
        assert "fe_reduction" in m


class TestPrintSummary:
    def test_runs_without_error(self, expert_results, capsys):
        print_summary(expert_results)
        captured = capsys.readouterr()
        assert "MEDITATION TRAINING SUMMARY: EXPERT" in captured.out
        assert "Free Energy:" in captured.out
        assert "Average Dwell Times" in captured.out
