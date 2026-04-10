"""Tests for model/markov_blankets.py — MarkovBlanket, L1L2, L2L3."""

import pytest
import torch

from model.markov_blankets import (
    MarkovBlanket,
    MarkovBlanketL1L2,
    MarkovBlanketL2L3,
)


# ---- Base MarkovBlanket ----

class TestMarkovBlanket:
    def test_init_empty(self):
        b = MarkovBlanket()
        assert b.sensory_states == {}
        assert b.active_states == {}
        assert b.smoothing == 0.0

    def test_smoothing_clamped(self):
        assert MarkovBlanket(smoothing=-0.5).smoothing == 0.0
        assert MarkovBlanket(smoothing=1.5).smoothing == 1.0

    def test_update_sensory_no_smoothing(self):
        b = MarkovBlanket(smoothing=0.0)
        b.update_sensory_states({"x": 1.0})
        assert b.sensory_states["x"] == 1.0
        b.update_sensory_states({"x": 2.0})
        # smoothing=0 → full update
        assert b.sensory_states["x"] == pytest.approx(2.0)

    def test_update_sensory_with_smoothing(self):
        b = MarkovBlanket(smoothing=0.5)
        b.update_sensory_states({"x": 1.0})
        assert b.sensory_states["x"] == 1.0  # First → direct
        b.update_sensory_states({"x": 0.0})
        # EMA: 0.5 * 1.0 + 0.5 * 0.0 = 0.5
        assert b.sensory_states["x"] == pytest.approx(0.5)

    def test_update_sensory_with_tensor(self):
        b = MarkovBlanket(smoothing=0.5)
        t1 = torch.tensor(1.0)
        b.update_sensory_states({"x": t1})
        t2 = torch.tensor(0.0)
        b.update_sensory_states({"x": t2})
        assert b.sensory_states["x"].item() == pytest.approx(0.5, abs=1e-5)

    def test_update_active(self):
        b = MarkovBlanket()
        b.update_active_states({"action": 42})
        assert b.active_states["action"] == 42
        b.update_active_states({"action": 99})
        assert b.active_states["action"] == 99

    def test_reset(self):
        b = MarkovBlanket()
        b.update_sensory_states({"x": 1.0})
        b.update_active_states({"y": 2.0})
        b.reset()
        assert b.sensory_states == {}
        assert b.active_states == {}

    def test_multiple_keys(self):
        b = MarkovBlanket()
        b.update_sensory_states({"a": 1.0, "b": 2.0})
        assert len(b.sensory_states) == 2


# ---- MarkovBlanketL1L2 ----

class TestMarkovBlanketL1L2:
    def test_inherits_base(self):
        b = MarkovBlanketL1L2()
        assert isinstance(b, MarkovBlanket)

    def test_init_empty(self):
        b = MarkovBlanketL1L2()
        assert b.sensory_states == {}
        assert b.active_states == {}


# ---- MarkovBlanketL2L3 ----

class TestMarkovBlanketL2L3:
    def test_defaults(self):
        b = MarkovBlanketL2L3()
        assert b.active_states["precision_sensory"] == 0.5
        assert b.active_states["policy_precision"] == 1.0

    def test_reset_restores_defaults(self):
        b = MarkovBlanketL2L3()
        b.update_active_states({"precision_sensory": 0.99})
        b.update_sensory_states({"meta_awareness": 0.7})
        b.reset()
        assert b.sensory_states == {}
        assert b.active_states["precision_sensory"] == 0.5
        assert b.active_states["policy_precision"] == 1.0

    def test_update_active_overrides_defaults(self):
        b = MarkovBlanketL2L3()
        b.update_active_states({"precision_sensory": 0.8})
        assert b.active_states["precision_sensory"] == 0.8
