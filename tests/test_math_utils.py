"""Tests for utils/math_utils.py — all 18 functions."""

import pytest
import numpy as np
import torch

from utils.math_utils import (
    to_float, clip_probability, precision_from_surprisal,
    fuse_precision_logit, softmax, entropy, policy_posterior,
    policy_precision, policy_confidence, normalize_scores,
    clamp_for_log, clamp_activation,
    bernoulli_kl, bernoulli_entropy, bernoulli_nll, mse_error,
    networks_to_tensor,
)
from utils.config import NETWORKS


# ---- Scalar utilities ----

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


# ---- Precision functions ----

class TestPrecisionFromSurprisal:
    def test_zero_surprisal(self):
        assert precision_from_surprisal(0.0) == pytest.approx(1.0, abs=1e-5)

    def test_large_surprisal(self):
        result = precision_from_surprisal(10.0)
        assert result < 0.01

    def test_negative_clamped(self):
        # Negative surprisal clamped to 0 → precision = 1
        assert precision_from_surprisal(-5.0) == pytest.approx(1.0, abs=1e-5)


class TestFusePrecisionLogit:
    def test_known_values(self):
        # Both at 0.5 → logits are 0 → sum is 0 → precision = 0.5
        assert fuse_precision_logit(0.5, 0.5) == pytest.approx(0.5, abs=1e-3)

    def test_high_both(self):
        result = fuse_precision_logit(0.9, 0.9)
        assert result > 0.9

    def test_low_both(self):
        result = fuse_precision_logit(0.1, 0.1)
        assert result < 0.1

    def test_symmetry(self):
        a = fuse_precision_logit(0.3, 0.7)
        b = fuse_precision_logit(0.7, 0.3)
        assert a == pytest.approx(b, abs=1e-6)

    def test_tensor_inputs(self):
        result = fuse_precision_logit(torch.tensor(0.6), torch.tensor(0.4))
        assert isinstance(result, float)
        assert 0 <= result <= 1


# ---- Array utilities ----

class TestSoftmax:
    def test_uniform_logits(self):
        logits = np.array([1.0, 1.0, 1.0])
        result = softmax(logits)
        np.testing.assert_allclose(result, [1/3, 1/3, 1/3], atol=1e-6)

    def test_sums_to_one(self):
        logits = np.array([2.0, 1.0, 0.5])
        assert abs(softmax(logits).sum() - 1.0) < 1e-6

    def test_empty_array(self):
        result = softmax(np.array([]))
        assert result.size == 0

    def test_single_element(self):
        result = softmax(np.array([5.0]))
        assert result[0] == pytest.approx(1.0)

    def test_large_values_numerical_stability(self):
        logits = np.array([1000.0, 999.0, 998.0])
        result = softmax(logits)
        assert abs(result.sum() - 1.0) < 1e-6
        assert not np.any(np.isnan(result))


class TestEntropy:
    def test_uniform_max_entropy(self):
        p = np.array([0.25, 0.25, 0.25, 0.25])
        h = entropy(p)
        assert h == pytest.approx(np.log(4), abs=1e-4)

    def test_deterministic_zero_entropy(self):
        p = np.array([1.0, 0.0, 0.0])
        h = entropy(p)
        assert h < 0.01

    def test_empty(self):
        assert entropy(np.array([])) == 0.0


class TestPolicyPosterior:
    def test_basic(self):
        log_prior = np.array([0.0, 0.0, 0.0])
        g_vals = np.array([1.0, 2.0, 3.0])
        gamma = 1.0
        result = policy_posterior(log_prior, g_vals, gamma)
        assert abs(result.sum() - 1.0) < 1e-6
        # Lower G → higher posterior
        assert result[0] > result[1] > result[2]


class TestPolicyPrecision:
    def test_uniform_gives_zero(self):
        p = np.array([0.25, 0.25, 0.25, 0.25])
        assert policy_precision(p) == pytest.approx(0.0, abs=0.05)

    def test_deterministic_gives_one(self):
        p = np.array([1.0, 0.0, 0.0, 0.0])
        assert policy_precision(p) == pytest.approx(1.0, abs=0.05)

    def test_empty(self):
        assert policy_precision(np.array([])) == 0.0

    def test_single(self):
        assert policy_precision(np.array([1.0])) == 1.0


class TestPolicyConfidence:
    def test_mirrors_precision_for_uniform(self):
        p = np.array([0.25, 0.25, 0.25, 0.25])
        assert policy_confidence(p) == pytest.approx(0.0, abs=0.05)

    def test_mirrors_precision_for_deterministic(self):
        p = np.array([1.0, 0.0, 0.0])
        assert policy_confidence(p) == pytest.approx(1.0, abs=0.05)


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


# ---- Tensor utilities ----

class TestClampForLog:
    def test_within_bounds(self):
        x = torch.tensor([0.3, 0.7])
        result = clamp_for_log(x, eps=1e-6)
        torch.testing.assert_close(result, x, atol=1e-6, rtol=0)

    def test_at_boundaries(self):
        x = torch.tensor([0.0, 1.0])
        result = clamp_for_log(x, eps=1e-4)
        # Allow slight float precision error
        assert result[0].item() >= 1e-4 - 1e-7
        assert result[1].item() <= 1 - 1e-4 + 1e-7


class TestClampActivation:
    def test_clamping(self):
        x = torch.tensor([-0.5, 0.5, 1.5])
        result = clamp_activation(x, 0.05, 0.9)
        assert result[0].item() == pytest.approx(0.05)
        assert result[1].item() == pytest.approx(0.5)
        assert result[2].item() == pytest.approx(0.9)


# ---- Loss functions ----

class TestBernoulliKL:
    def test_identical_distributions(self):
        q = torch.tensor([0.5, 0.5])
        p = torch.tensor([0.5, 0.5])
        kl = bernoulli_kl(q, p, eps=1e-6)
        assert kl.item() == pytest.approx(0.0, abs=1e-4)

    def test_different_distributions_positive(self):
        q = torch.tensor([0.9, 0.1])
        p = torch.tensor([0.1, 0.9])
        kl = bernoulli_kl(q, p, eps=1e-6)
        assert kl.item() > 0


class TestBernoulliEntropy:
    def test_max_at_half(self):
        p_half = torch.tensor([0.5, 0.5])
        p_skew = torch.tensor([0.9, 0.1])
        h_half = bernoulli_entropy(p_half, eps=1e-6)
        h_skew = bernoulli_entropy(p_skew, eps=1e-6)
        assert h_half.item() > h_skew.item()


class TestBernoulliNLL:
    def test_perfect_reconstruction_low(self):
        x = torch.tensor([0.8, 0.2])
        nll = bernoulli_nll(x, x, eps=1e-6)
        # With eps=1e-6, perfect reconstruct is not 0.0, but around 0.5 for binary entropy
        # just check it's reasonably low
        assert nll.item() < 0.6

    def test_bad_reconstruction_high(self):
        x_hat = torch.tensor([0.1, 0.9])
        x = torch.tensor([0.9, 0.1])
        nll = bernoulli_nll(x_hat, x, eps=1e-6)
        assert nll.item() > 1.0


class TestMSEError:
    def test_identical(self):
        x = torch.tensor([1.0, 2.0, 3.0])
        assert mse_error(x, x).item() == pytest.approx(0.0)

    def test_known_difference(self):
        x_hat = torch.tensor([1.0, 1.0])
        x = torch.tensor([2.0, 2.0])
        assert mse_error(x_hat, x).item() == pytest.approx(1.0)


# ---- networks_to_tensor ----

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

    def test_detach_mode(self):
        values = {"DMN": torch.tensor(0.5, requires_grad=True)}
        t = networks_to_tensor(values, ["DMN"], detach=True)
        assert not t.requires_grad

    def test_tensor_values(self):
        values = {"DMN": torch.tensor(0.3), "VAN": torch.tensor(0.7),
                  "DAN": torch.tensor(0.5), "FPN": torch.tensor(0.6)}
        t = networks_to_tensor(values, NETWORKS)
        assert t.shape == (4,)
