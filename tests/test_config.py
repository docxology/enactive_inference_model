"""Tests for utils/config.py — constants and utility functions."""

import pytest
from utils.config import (
    STATES, NETWORKS, THOUGHTSEEDS, DEFAULTS, EPS,
    THETA_BASE, NETWORK_PROFILES, DWELL_TIMES, STATE_TRANSITION_PROBS,
    THOUGHTSEED_STATE_PRIORS, META_THOUGHTSEED_WEIGHTS, LEARNING_RATES,
    NOISE_LEVEL,
    get_params, get_thoughtseed_priors, compute_meta_awareness,
    get_exit_transition_probs,
)


# ---- Constants existence and types ----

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
        expected = {"attend_breath", "pain_discomfort", "pending_tasks",
                    "aha_moment", "equanimity"}
        assert set(THOUGHTSEEDS) == expected

    def test_defaults_keys(self):
        assert "CLIP_MIN" in DEFAULTS
        assert "CLIP_MAX" in DEFAULTS
        assert "DEFAULT_DT" in DEFAULTS
        assert DEFAULTS["CLIP_MIN"] < DEFAULTS["CLIP_MAX"]

    def test_eps_is_small_positive(self):
        assert 0 < EPS < 1e-3

    def test_noise_level_positive(self):
        assert NOISE_LEVEL > 0


# ---- THETA_BASE ----

class TestThetaBase:
    def test_covers_all_states(self):
        for state in STATES:
            assert state in THETA_BASE

    def test_keys_are_network_tuples(self):
        for state, couplings in THETA_BASE.items():
            for key in couplings:
                assert isinstance(key, tuple) and len(key) == 2
                assert key[0] in NETWORKS and key[1] in NETWORKS


# ---- NETWORK_PROFILES ----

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


# ---- DWELL_TIMES ----

class TestDwellTimes:
    def test_min_less_than_max(self):
        for level in ("expert", "novice"):
            for state in STATES:
                lo, hi = DWELL_TIMES[level][state]
                assert lo < hi, f"{level}/{state}: {lo} >= {hi}"
                assert lo > 0


# ---- STATE_TRANSITION_PROBS ----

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


# ---- THOUGHTSEED_STATE_PRIORS ----

class TestThoughtseedPriors:
    def test_covers_all_states(self):
        for state in STATES:
            assert state in THOUGHTSEED_STATE_PRIORS

    def test_values_in_zero_one(self):
        for state, priors in THOUGHTSEED_STATE_PRIORS.items():
            for ts, val in priors.items():
                assert 0.0 <= val <= 1.0, f"{state}/{ts}={val}"


# ---- META_THOUGHTSEED_WEIGHTS ----

class TestMetaWeights:
    def test_covers_all_states(self):
        for state in STATES:
            assert state in META_THOUGHTSEED_WEIGHTS

    def test_weights_positive(self):
        for state, weights in META_THOUGHTSEED_WEIGHTS.items():
            for ts, w in weights.items():
                assert w > 0, f"{state}/{ts}={w}"


# ---- LEARNING_RATES ----

class TestLearningRates:
    def test_both_levels(self):
        assert "expert" in LEARNING_RATES
        assert "novice" in LEARNING_RATES
        assert LEARNING_RATES["expert"] > 0
        assert LEARNING_RATES["novice"] > 0


# ---- Utility functions ----

class TestGetParams:
    def test_expert(self):
        p = get_params("expert")
        assert "learning_rate" in p
        assert p["learning_rate"] == LEARNING_RATES["expert"]

    def test_novice(self):
        p = get_params("novice")
        assert p["learning_rate"] == LEARNING_RATES["novice"]

    def test_invalid_level_raises(self):
        with pytest.raises(KeyError):
            get_params("invalid")


class TestGetThoughtseedPriors:
    @pytest.mark.parametrize("state", STATES)
    def test_returns_dict_for_each_state(self, state):
        priors = get_thoughtseed_priors(state)
        assert isinstance(priors, dict)
        assert len(priors) == len(THOUGHTSEED_STATE_PRIORS[state])

    def test_returns_copy(self):
        original = get_thoughtseed_priors("breath_focus")
        original["attend_breath"] = -999
        fresh = get_thoughtseed_priors("breath_focus")
        assert fresh["attend_breath"] != -999


class TestComputeMetaAwareness:
    def test_returns_float_in_range(self):
        z_dict = {ts: 0.5 for ts in THOUGHTSEEDS}
        result = compute_meta_awareness("breath_focus", z_dict)
        assert isinstance(result, float)
        assert 0.0 <= result <= 1.0

    def test_high_activations_give_high_meta(self):
        z_high = {ts: 0.9 for ts in THOUGHTSEEDS}
        z_low = {ts: 0.1 for ts in THOUGHTSEEDS}
        high = compute_meta_awareness("breath_focus", z_high)
        low = compute_meta_awareness("breath_focus", z_low)
        assert high > low

    def test_unknown_state_returns_zero(self):
        z_dict = {ts: 0.5 for ts in THOUGHTSEEDS}
        result = compute_meta_awareness("nonexistent_state", z_dict)
        assert result == 0.0

    @pytest.mark.parametrize("state", STATES)
    def test_all_states_produce_valid_output(self, state):
        z_dict = {ts: 0.5 for ts in THOUGHTSEEDS}
        result = compute_meta_awareness(state, z_dict)
        assert 0.0 <= result <= 1.0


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
