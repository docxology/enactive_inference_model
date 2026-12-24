"""Tests for model/l3_metacognition.py — Layer3Monitor."""

import pytest
import numpy as np

from model.l3_metacognition import Layer3Monitor
from model.markov_blankets import MarkovBlanketL2L3
from utils.config import STATES, THOUGHTSEEDS


def _ts_list():
    return [0.5] * len(THOUGHTSEEDS)


class TestInit:
    def test_meta_starts_unset_after_reset(self, l3_monitor):
        l3_monitor.reset()
        assert l3_monitor.meta_awareness is None

    def test_blanket_created_if_not_provided(self):
        m = Layer3Monitor(blanket_l2l3=None)
        assert m.blanket_l2l3 is not None

    def test_blanket_used_if_provided(self):
        b = MarkovBlanketL2L3()
        m = Layer3Monitor(blanket_l2l3=b)
        assert m.blanket_l2l3 is b


class TestReset:
    def test_clears_meta(self, l3_monitor):
        l3_monitor.blanket_l2l3.update_sensory_states({"thoughtseed_activations": _ts_list()})
        l3_monitor.update_meta_awareness_from_conflict(
            g_vals=[1.0, 2.0, 3.0, 4.0],
            state_belief={s: 0.25 for s in STATES},
        )
        assert l3_monitor.meta_awareness is not None
        l3_monitor.reset()
        assert l3_monitor.meta_awareness is None

    def test_resets_blanket(self, l3_monitor):
        l3_monitor.blanket_l2l3.update_sensory_states(
            {"thoughtseed_activations": _ts_list()}
        )
        l3_monitor.reset()
        assert l3_monitor.blanket_l2l3.sensory_states == {}
        assert l3_monitor.blanket_l2l3.active_states["precision_sensory"] == 0.5


class TestUpdateMetaAwarenessFromConflict:
    def test_returns_float_in_range(self, l3_monitor):
        l3_monitor.reset()
        l3_monitor.blanket_l2l3.update_sensory_states(
            {"thoughtseed_activations": _ts_list()}
        )
        meta = l3_monitor.update_meta_awareness_from_conflict(
            g_vals=[1.0, 2.0, 3.0, 4.0],
            state_belief={s: 0.25 for s in STATES},
        )
        assert isinstance(meta, float)
        assert 0.0 <= meta <= 1.0

    @pytest.mark.parametrize("state", STATES)
    def test_all_states_valid(self, l3_monitor, state):
        l3_monitor.reset()
        l3_monitor.blanket_l2l3.update_sensory_states(
            {"thoughtseed_activations": _ts_list()}
        )
        sb = {s: (1.0 if s == state else 0.0) for s in STATES}
        meta = l3_monitor.update_meta_awareness_from_conflict(
            g_vals=[0.5, 0.5, 0.5, 0.5],
            state_belief=sb,
        )
        assert 0.0 <= meta <= 1.0


class TestSelectPolicy:
    def test_returns_normalized_posterior(self, l3_monitor):
        g = [1.0, 2.0, 0.5, 1.5]
        priors = [0.25] * 4
        q = l3_monitor.select_policy(
            g_vals=g,
            priors=priors,
            state_belief={s: 0.25 for s in STATES},
            meta_precision=0.5,
        )
        assert isinstance(q, np.ndarray)
        assert abs(q.sum() - 1.0) < 1e-5


class TestStateExtension:
    def test_policy_vectors_follow_extended_states(self, monkeypatch):
        import model.l3_metacognition as l3_module

        extended = list(STATES) + ["body_scan"]
        monkeypatch.setattr(l3_module, "STATES", extended)

        monitor = Layer3Monitor(blanket_l2l3=MarkovBlanketL2L3())
        belief = {state: 1.0 / len(extended) for state in extended}

        monitor.update_policy_state(belief, [0.2] * len(extended))
        q = monitor.select_policy(
            g_vals=[1.0, 2.0, 0.5, 1.5, 0.75],
            priors=[0.2] * len(extended),
            state_belief=belief,
            meta_precision=0.5,
        )

        assert q.shape == (len(extended),)
        assert abs(q.sum() - 1.0) < 1e-6

