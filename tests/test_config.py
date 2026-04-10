"""Tests for utils/config.py — constants and utility functions."""

import pytest
from utils.config import (
    STATES,
    NETWORKS,
    THOUGHTSEEDS,
    EPS,
    CLIP_MIN,
    CLIP_MAX,
    DEFAULT_DT,
    THETA_BASE,
    NETWORK_PROFILES,
    DWELL_TIMES,
    STATE_TRANSITION_PROBS,
    THOUGHTSEED_STATE_PRIORS,
    LEARNING_RATES,
    NOISE_LEVEL,
    BPTT_STEPS,
    get_exit_transition_probs,
    get_policy_candidate_order,
)


class TestConstants:
    def test_states_are_four_strings(self):
        assert len(STATES) == 4
        for s in STATES:
            assert isinstance(s, str)

    def test_networks_are_four_strings(self):
        assert len(NETWORKS) == 4
        assert set(NETWORKS) == {"DMN", "VAN", "DAN", "FPN"}

    def test_thoughtseeds_are_five_strings(self):
        assert len(THOUGHTSEEDS) == 5
        expected = {
            "attend_breath",
            "pain_discomfort",
            "pending_tasks",
            "aha_moment",
            "equanimity",
        }
        assert set(THOUGHTSEEDS) == expected

    def test_clip_bounds(self):
        assert CLIP_MIN < CLIP_MAX
        assert 0 < CLIP_MIN < 1
        assert 0 < CLIP_MAX <= 1

    def test_default_dt_positive(self):
        assert DEFAULT_DT > 0

    def test_eps_is_small_positive(self):
        assert 0 < EPS < 1e-3

    def test_noise_level_positive(self):
        assert NOISE_LEVEL > 0

    def test_bptt_steps_positive(self):
        assert BPTT_STEPS >= 1


class TestThetaBase:
    def test_covers_all_states(self):
        for state in STATES:
            assert state in THETA_BASE

    def test_keys_are_network_tuples(self):
        for state, couplings in THETA_BASE.items():
            for key in couplings:
                assert isinstance(key, tuple) and len(key) == 2
                assert key[0] in NETWORKS and key[1] in NETWORKS


class TestNetworkProfiles:
    def test_covers_all_states_and_levels(self):
        for state in STATES:
            assert state in NETWORK_PROFILES
            for level in ("expert", "novice"):
                assert level in NETWORK_PROFILES[state]

    def test_values_in_valid_range(self):
        for state in STATES:
            for level in ("expert", "novice"):
                for net, val in NETWORK_PROFILES[state][level].items():
                    assert 0.0 <= val <= 1.0, f"{state}/{level}/{net}={val}"


class TestDwellTimes:
    def test_min_less_than_max(self):
        for level in ("expert", "novice"):
            for state in STATES:
                lo, hi = DWELL_TIMES[level][state]
                assert lo < hi, f"{level}/{state}: {lo} >= {hi}"
                assert lo > 0


class TestTransitionProbs:
    def test_rows_sum_to_one(self):
        for level in ("expert", "novice"):
            for state in STATES:
                row = STATE_TRANSITION_PROBS[level][state]
                total = sum(row.values())
                assert abs(total - 1.0) < 1e-6, f"{level}/{state} sums to {total}"

    def test_no_self_transitions(self):
        for level in ("expert", "novice"):
            for state in STATES:
                assert state not in STATE_TRANSITION_PROBS[level][state]


class TestThoughtseedPriors:
    def test_covers_all_states(self):
        for state in STATES:
            assert state in THOUGHTSEED_STATE_PRIORS

    def test_values_in_zero_one(self):
        for state, priors in THOUGHTSEED_STATE_PRIORS.items():
            for ts, val in priors.items():
                assert 0.0 <= val <= 1.0, f"{state}/{ts}={val}"


class TestLearningRates:
    def test_both_levels(self):
        assert "expert" in LEARNING_RATES
        assert "novice" in LEARNING_RATES
        assert LEARNING_RATES["expert"] > 0
        assert LEARNING_RATES["novice"] > 0


class TestGetExitTransitionProbs:
    @pytest.mark.parametrize("level", ["expert", "novice"])
    @pytest.mark.parametrize("state", STATES)
    def test_probabilities_sum_to_one(self, level, state):
        probs = get_exit_transition_probs(level, state)
        total = sum(probs.values())
        assert abs(total - 1.0) < 1e-6

    def test_excludes_self(self):
        probs = get_exit_transition_probs("expert", "breath_focus")
        assert "breath_focus" not in probs


class TestGetPolicyCandidateOrder:
    def test_current_state_first(self):
        for s in STATES:
            order = get_policy_candidate_order(s)
            assert order[0] == s
            assert len(order) == len(STATES)
            assert set(order) == set(STATES)
