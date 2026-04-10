"""Tests for model/markov_blankets.py — MarkovBlanket, L1L2, L2L3."""

import pytest
import torch

from model.markov_blankets import MarkovBlanket, MarkovBlanketL1L2, MarkovBlanketL2L3
from utils.config import NETWORKS, STATES


class TestMarkovBlanketStrict:
    def test_unknown_sensory_key_raises(self):
        b = MarkovBlanket(strict=True)
        b.allowed_sensory = {"a"}
        b.allowed_active = {"x"}
        with pytest.raises(KeyError):
            b.update_sensory_states({"bad": 1.0})

    def test_known_keys(self):
        b = MarkovBlanket(strict=True)
        b.allowed_sensory = {"a", "b"}
        b.allowed_active = {"x"}
        b.update_sensory_states({"a": 1.0, "b": 2.0})
        assert b.sensory_states["a"] == 1.0
        b.update_active_states({"x": 3.0})
        assert b.active_states["x"] == 3.0

    def test_reset(self):
        b = MarkovBlanket(strict=True)
        b.allowed_sensory = {"a"}
        b.allowed_active = {"x"}
        b.update_sensory_states({"a": 1.0})
        b.update_active_states({"x": 2.0})
        b.reset()
        assert b.sensory_states == {}
        assert b.active_states == {}

    def test_tensor_detached(self):
        b = MarkovBlanket(strict=True)
        b.allowed_sensory = {"t"}
        b.allowed_active = set()
        t = torch.tensor(1.0, requires_grad=True)
        b.update_sensory_states({"t": t})
        assert not b.sensory_states["t"].requires_grad


class TestMarkovBlanketL1L2:
    def test_sensory_network_keys(self):
        b = MarkovBlanketL1L2()
        payload = {n: 0.5 for n in NETWORKS}
        payload["dwell_progress"] = 0.3
        b.update_sensory_states(payload)
        assert len(b.sensory_states) == 5

    def test_active_mu_and_policy(self):
        b = MarkovBlanketL1L2()
        mu = torch.tensor([0.1, 0.2, 0.3, 0.4])
        b.update_active_states(
            {"mu_x": mu, "policy_state_probs": {"breath_focus": 1.0}}
        )
        assert b.active_states["mu_x"].shape == (4,)


class TestMarkovBlanketL2L3:
    def test_defaults(self):
        b = MarkovBlanketL2L3()
        assert b.active_states["precision_sensory"] == 0.5

    def test_reset_restores_defaults(self):
        b = MarkovBlanketL2L3()
        b.update_active_states({"precision_sensory": 0.99})
        b.update_sensory_states(
            {
                "state_belief": {"breath_focus": 1.0},
                "policy_candidates": list(STATES),
                "policy_priors": [0.25] * 4,
                "policy_costs": [1.0] * 4,
                "thoughtseed_activations": [0.2] * 5,
            }
        )
        b.reset()
        assert b.sensory_states == {}
        assert b.active_states["precision_sensory"] == 0.5
