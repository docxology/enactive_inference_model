"""Tests for utils/math_utils.py — functions present in the lean build."""

import pytest
import numpy as np
import torch

from utils.math_utils import (
    to_float,
    clip_probability,
    softmax,
    policy_posterior,
    normalize_scores,
    normalize_belief,
    belief_entropy,
    policy_entropy,
    clamp_activation,
    mse_error,
    networks_to_tensor,
)
from utils.config import NETWORKS


class TestToFloat:
    def test_from_int(self):
        assert to_float(3) == 3.0

    def test_from_float(self):
        assert to_float(2.5) == 2.5

    def test_from_zero_dim_tensor(self):
        t = torch.tensor(4.2)
        assert abs(to_float(t) - 4.2) < 1e-5

    def test_from_grad_tensor(self):
        t = torch.tensor(1.0, requires_grad=True) * 2
        assert abs(to_float(t) - 2.0) < 1e-5


class TestClipProbability:
    def test_within_range(self):
        assert clip_probability(0.5) == 0.5

    def test_below_zero(self):
        assert clip_probability(-0.3) == 0.0

    def test_above_one(self):
        assert clip_probability(1.5) == 1.0

    def test_tensor_input(self):
        assert clip_probability(torch.tensor(0.7)) == pytest.approx(0.7, abs=1e-5)


class TestSoftmax:
    def test_uniform_logits(self):
        logits = np.array([1.0, 1.0, 1.0])
        result = softmax(logits)
        np.testing.assert_allclose(result, [1 / 3, 1 / 3, 1 / 3], atol=1e-6)

    def test_sums_to_one(self):
        logits = np.array([2.0, 1.0, 0.5])
        assert abs(softmax(logits).sum() - 1.0) < 1e-6

    def test_empty_array(self):
        result = softmax(np.array([]))
        assert result.size == 0


class TestPolicyPosterior:
    def test_basic(self):
        log_prior = np.array([0.0, 0.0, 0.0])
        g_vals = np.array([1.0, 2.0, 3.0])
        gamma = 1.0
        result = policy_posterior(log_prior, g_vals, gamma)
        assert abs(result.sum() - 1.0) < 1e-6
        assert result[0] > result[1] > result[2]


class TestNormalizeScores:
    def test_known_z_scores(self):
        values = np.array([10.0, 20.0, 30.0])
        result = normalize_scores(values)
        assert abs(result.mean()) < 1e-5

    def test_zero_variance_unchanged(self):
        values = np.array([5.0, 5.0, 5.0])
        result = normalize_scores(values)
        np.testing.assert_allclose(result, values)

    def test_empty(self):
        result = normalize_scores(np.array([]))
        assert result.size == 0


class TestNormalizeBelief:
    def test_uniform_from_empty(self):
        b = normalize_belief(None, keys=["a", "b", "c", "d"])
        assert abs(b.sum() - 1.0) < 1e-6


class TestBeliefEntropy:
    def test_uniform(self):
        p = np.array([0.25, 0.25, 0.25, 0.25])
        h = belief_entropy(p)
        assert h == pytest.approx(np.log(4), abs=1e-4)


class TestPolicyEntropy:
    def test_uniform(self):
        p = np.array([0.25, 0.25, 0.25, 0.25])
        h = policy_entropy(p)
        assert h > 0


class TestClampActivation:
    def test_clamping(self):
        x = torch.tensor([-0.5, 0.5, 1.5])
        result = clamp_activation(x, 0.05, 0.9)
        assert result[0].item() == pytest.approx(0.05)
        assert result[1].item() == pytest.approx(0.5)
        assert result[2].item() == pytest.approx(0.9)


class TestMSEError:
    def test_identical(self):
        x = torch.tensor([1.0, 2.0, 3.0])
        assert mse_error(x, x).item() == pytest.approx(0.0)

    def test_known_difference(self):
        x_hat = torch.tensor([1.0, 1.0])
        x = torch.tensor([2.0, 2.0])
        assert mse_error(x_hat, x).item() == pytest.approx(1.0)


class TestNetworksToTensor:
    def test_correct_ordering(self):
        values = {"DMN": 0.1, "VAN": 0.2, "DAN": 0.3, "FPN": 0.4}
        t = networks_to_tensor(values, NETWORKS)
        expected = torch.tensor([0.1, 0.2, 0.3, 0.4])
        torch.testing.assert_close(t, expected, atol=1e-5, rtol=0)

    def test_missing_key_uses_default(self):
        values = {"DMN": 0.5}
        t = networks_to_tensor(values, NETWORKS, default=0.0)
        assert t[0].item() == pytest.approx(0.5)
        assert t[1].item() == pytest.approx(0.0)
