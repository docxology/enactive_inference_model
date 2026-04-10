"""Tests for viz/analysis_utils.py."""

import pytest
import numpy as np

from viz.analysis_utils import (
    get_tail_window,
    compute_network_profiles,
    compute_thoughtseed_means,
    compute_tail_statistics,
)
from utils.config import STATES, NETWORKS, THOUGHTSEEDS


class TestGetTailWindow:
    def test_slices_correctly(self):
        # Create dummy results with 10 steps
        results = {
            "state_history": list(range(10)),
            "free_energy_history": list(range(10)),
        }
        tail = get_tail_window(results, tail_steps=3)
        assert len(tail["state_history"]) == 3
        assert tail["state_history"] == [7, 8, 9]

    def test_short_history_ok(self):
        results = {"state_history": [1, 2]}
        tail = get_tail_window(results, tail_steps=10)
        assert len(tail["state_history"]) == 2


class TestComputeNetworkProfiles:
    def test_structure(self, expert_results):
        profiles = compute_network_profiles(expert_results, STATES, NETWORKS, tail_steps=50)
        assert len(profiles) == len(STATES)
        for s in STATES:
            assert len(profiles[s]) == len(NETWORKS)
            for net in NETWORKS:
                assert isinstance(profiles[s][net], float)

    def test_values_bounded(self, expert_results):
        profiles = compute_network_profiles(expert_results, STATES, NETWORKS)
        for s in STATES:
            for net in NETWORKS:
                val = profiles[s][net]
                assert 0.0 <= val <= 1.0


class TestComputeThoughtseedMeans:
    def test_structure(self, expert_results):
        means = compute_thoughtseed_means(expert_results, STATES, THOUGHTSEEDS, tail_steps=50)
        assert len(means) == len(STATES)
        for s in STATES:
            assert len(means[s]) == len(THOUGHTSEEDS)
            assert all(isinstance(v, float) for v in means[s])


class TestComputeTailStatistics:
    def test_dwell_times(self, sample_state_history):
        # 20 BF, 15 MW, 5 MA, 10 RA, 10 BF
        # BF periods: 20, 10 -> avg 15
        results = {"state_history": sample_state_history}
        stats = compute_tail_statistics(results, STATES, tail_steps=100)
        dwells = stats["dwell_times"]
        assert dwells["breath_focus"] == 15.0
        assert dwells["mind_wandering"] == 15.0
        assert dwells["meta_awareness"] == 5.0
        assert dwells["redirect_attention"] == 10.0

    def test_transition_matrix_sums(self, expert_results):
        stats = compute_tail_statistics(expert_results, STATES)
        tm = stats["transition_matrix"]
        for from_state in STATES:
            row_sum = sum(tm[from_state].values())
            # Either 0 (if state never visited/left) or 1.0 (normalized)
            assert row_sum == pytest.approx(1.0) or row_sum == 0.0
