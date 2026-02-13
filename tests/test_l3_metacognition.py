"""Tests for model/l3_metacognition.py — Layer3Monitor."""

import pytest
import torch

from model.l3_metacognition import Layer3Monitor
from model.markov_blankets import MarkovBlanketL2L3
from utils.config import STATES, THOUGHTSEEDS


class TestInit:
    def test_ema_starts_none(self, l3_monitor):
        l3_monitor.reset()
        assert l3_monitor.meta_awareness_ema is None

    def test_blanket_created_if_not_provided(self):
        m = Layer3Monitor(blanket_l2l3=None)
        assert m.blanket_l2l3 is not None

    def test_blanket_used_if_provided(self):
        b = MarkovBlanketL2L3()
        m = Layer3Monitor(blanket_l2l3=b)
        assert m.blanket_l2l3 is b


class TestReset:
    def test_clears_ema(self, l3_monitor):
        z = torch.rand(len(THOUGHTSEEDS))
        l3_monitor.update_meta_awareness("breath_focus", z)
        assert l3_monitor.meta_awareness_ema is not None
        l3_monitor.reset()
        assert l3_monitor.meta_awareness_ema is None

    def test_resets_blanket(self, l3_monitor):
        l3_monitor.blanket_l2l3.update_sensory_states({"foo": 1.0})
        l3_monitor.reset()
        assert l3_monitor.blanket_l2l3.sensory_states == {}
        assert l3_monitor.blanket_l2l3.active_states["precision_sensory"] == 0.5


class TestUpdateMetaAwareness:
    def test_returns_float_in_range(self, l3_monitor):
        l3_monitor.reset()
        z = torch.rand(len(THOUGHTSEEDS))
        meta = l3_monitor.update_meta_awareness("breath_focus", z)
        assert isinstance(meta, float)
        assert 0.0 <= meta <= 1.0

    @pytest.mark.parametrize("state", STATES)
    def test_all_states_valid(self, l3_monitor, state):
        l3_monitor.reset()
        z = torch.rand(len(THOUGHTSEEDS))
        meta = l3_monitor.update_meta_awareness(state, z)
        assert 0.0 <= meta <= 1.0

    def test_ema_smoothing_not_instant(self, l3_monitor):
        """EMA should smooth — second call differs from raw computation."""
        l3_monitor.reset()
        z_high = torch.tensor([0.9] * len(THOUGHTSEEDS))
        z_low = torch.tensor([0.1] * len(THOUGHTSEEDS))

        m1 = l3_monitor.update_meta_awareness("breath_focus", z_high)
        m2 = l3_monitor.update_meta_awareness("breath_focus", z_low)
        # After a high value, the EMA should not drop fully to z_low's raw value
        assert m2 > 0.05  # EMA retains some of the previous high

    def test_writes_to_blanket(self, l3_monitor):
        l3_monitor.reset()
        z = torch.rand(len(THOUGHTSEEDS))
        meta = l3_monitor.update_meta_awareness("breath_focus", z)
        blanket_meta = l3_monitor.blanket_l2l3.sensory_states.get("meta_awareness")
        assert blanket_meta is not None
        assert blanket_meta == pytest.approx(meta, abs=1e-6)

    def test_high_vs_low_activations(self, l3_monitor):
        l3_monitor.reset()
        z_high = torch.tensor([0.9] * len(THOUGHTSEEDS))
        meta_high = l3_monitor.update_meta_awareness("breath_focus", z_high)

        l3_monitor.reset()
        z_low = torch.tensor([0.1] * len(THOUGHTSEEDS))
        meta_low = l3_monitor.update_meta_awareness("breath_focus", z_low)

        assert meta_high > meta_low

    def test_sequential_convergence(self, l3_monitor):
        """Multiple identical inputs should converge EMA."""
        l3_monitor.reset()
        z = torch.tensor([0.5] * len(THOUGHTSEEDS))
        values = []
        for _ in range(20):
            m = l3_monitor.update_meta_awareness("breath_focus", z)
            values.append(m)
        # Should stabilize: last few values should be very close
        assert abs(values[-1] - values[-2]) < 0.01
