"""Tests for model/l2_recognition.py — ThoughtseedModel / MeditationVAE + Layer2Agent."""

import pytest
import torch

from model.l2_recognition import MeditationVAE, Layer2Agent
from model.markov_blankets import MarkovBlanketL1L2, MarkovBlanketL2L3
from utils.config import STATES, NETWORKS, THOUGHTSEEDS
from utils.math_utils import networks_to_tensor


class TestMeditationVAE:
    def test_init_layers_exist(self, vae):
        assert hasattr(vae, "encoder")
        assert hasattr(vae, "decoder")
        assert hasattr(vae, "forward_net")

    def test_encode_shape(self, vae):
        x = torch.rand(4)
        z = vae.encode(x)
        assert z.shape == (5,)

    def test_encode_bounded(self, vae):
        x = torch.rand(4)
        z = vae.encode(x)
        assert z.min().item() >= 0.0
        assert z.max().item() <= 1.0

    def test_decode_shape(self, vae):
        z = torch.rand(5)
        x_hat = vae.decode(z)
        assert x_hat.shape == (4,)

    def test_decode_bounded(self, vae):
        z = torch.rand(5)
        x_hat = vae.decode(z)
        assert x_hat.min().item() >= 0.0
        assert x_hat.max().item() <= 1.0

    def test_predict_next_shape(self, vae):
        x = torch.rand(4)
        z = torch.rand(5)
        x_next = vae.predict_next(x, z)
        assert x_next.shape == (4,)


class TestLayer2AgentInit:
    def test_components_created(self, l2_agent):
        assert hasattr(l2_agent, "thoughtseed_model")
        assert hasattr(l2_agent, "vae")
        assert l2_agent.vae is l2_agent.thoughtseed_model
        assert hasattr(l2_agent, "blanket_l1l2")
        assert hasattr(l2_agent, "blanket_l2l3")

    def test_default_blankets_created(self):
        agent = Layer2Agent(experience_level="expert")
        assert agent.blanket_l1l2 is not None
        assert agent.blanket_l2l3 is not None

    def test_custom_blankets_used(self):
        bl12 = MarkovBlanketL1L2()
        bl23 = MarkovBlanketL2L3()
        agent = Layer2Agent(blanket_l1l2=bl12, blanket_l2l3=bl23)
        assert agent.blanket_l1l2 is bl12
        assert agent.blanket_l2l3 is bl23


class TestInferZFromX:
    def test_returns_tensor(self, l2_agent):
        net_acts = {net: 0.5 for net in NETWORKS}
        l2_agent.blanket_l1l2.update_sensory_states(net_acts)
        z = l2_agent.infer_z_from_x()
        assert isinstance(z, torch.Tensor)
        assert z.shape == (len(THOUGHTSEEDS),)


class TestDecodeWithState:
    def test_returns_tensor(self, l2_agent):
        z = torch.rand(len(THOUGHTSEEDS))
        x_hat = l2_agent.decode_with_state(z)
        assert isinstance(x_hat, torch.Tensor)
        assert x_hat.shape == (len(NETWORKS),)


class TestComputeVFE:
    def test_returns_positive_scalar(self, l2_agent):
        z = torch.rand(len(THOUGHTSEEDS))
        x = networks_to_tensor({net: torch.tensor(0.5) for net in NETWORKS}, NETWORKS)
        vfe = l2_agent.compute_vfe("breath_focus", z, x)
        assert isinstance(vfe, torch.Tensor)
        assert vfe.dim() == 0
        assert vfe.item() >= 0

    def test_differentiable(self, l2_agent):
        z = torch.rand(len(THOUGHTSEEDS), requires_grad=True)
        x = networks_to_tensor({net: torch.tensor(0.5) for net in NETWORKS}, NETWORKS)
        vfe = l2_agent.compute_vfe("breath_focus", z, x)
        vfe.backward()
        assert z.grad is not None


class TestUpdatePosteriorZ:
    def test_returns_refined_tensor(self, l2_agent):
        net_acts = {net: torch.tensor(0.5) for net in NETWORKS}
        l2_agent.blanket_l1l2.update_sensory_states(net_acts)
        l2_agent.blanket_l2l3.update_active_states({"precision_sensory": 0.5})

        z_rec = torch.rand(len(THOUGHTSEEDS))
        z_prior = torch.rand(len(THOUGHTSEEDS))
        x = networks_to_tensor(net_acts, NETWORKS)
        z_post = l2_agent.update_posterior_z(
            "breath_focus",
            z_recognition=z_rec,
            z_prior=z_prior,
            observed_x=x,
        )
        assert z_post.shape == (len(THOUGHTSEEDS),)

    def test_bounded_output(self, l2_agent):
        net_acts = {net: torch.tensor(0.5) for net in NETWORKS}
        l2_agent.blanket_l1l2.update_sensory_states(net_acts)
        z_rec = torch.rand(len(THOUGHTSEEDS))
        z_prior = torch.rand(len(THOUGHTSEEDS))
        x = networks_to_tensor(net_acts, NETWORKS)
        z_post = l2_agent.update_posterior_z(
            "breath_focus",
            z_recognition=z_rec,
            z_prior=z_prior,
            observed_x=x,
        )
        assert z_post.min().item() >= 0.0
        assert z_post.max().item() <= 1.0


class TestInferZStep:
    def test_returns_three_tensors(self, l2_agent):
        net_acts = {net: torch.tensor(0.5) for net in NETWORKS}
        l2_agent.blanket_l1l2.update_sensory_states(net_acts)
        activations = torch.rand(len(THOUGHTSEEDS))
        z_post, z_rec, z_prior = l2_agent.infer_z_step("breath_focus", activations)
        assert z_post.shape == (len(THOUGHTSEEDS),)
        assert z_rec.shape == (len(THOUGHTSEEDS),)
        assert z_prior.shape == (len(THOUGHTSEEDS),)


class TestInferPi:
    def test_returns_dict_with_expected_keys(self, l2_agent):
        net_acts = {net: torch.tensor(0.5) for net in NETWORKS}
        l2_agent.blanket_l1l2.update_sensory_states(net_acts)
        z = torch.rand(len(THOUGHTSEEDS))
        result = l2_agent.infer_pi(z, "breath_focus")
        assert isinstance(result, dict)
        expected_keys = {"selected_action_mu", "mu_x", "precision_gain", "policy_confidence"}
        assert expected_keys.issubset(set(result.keys()))

    def test_policy_confidence_bounded(self, l2_agent):
        net_acts = {net: torch.tensor(0.5) for net in NETWORKS}
        l2_agent.blanket_l1l2.update_sensory_states(net_acts)
        z = torch.rand(len(THOUGHTSEEDS))
        result = l2_agent.infer_pi(z, "breath_focus")
        assert 0.0 <= result["policy_confidence"] <= 1.0

    @pytest.mark.parametrize("state", STATES)
    def test_all_states(self, l2_agent, state):
        net_acts = {net: torch.tensor(0.5) for net in NETWORKS}
        l2_agent.blanket_l1l2.update_sensory_states(net_acts)
        z = torch.rand(len(THOUGHTSEEDS))
        result = l2_agent.infer_pi(z, state)
        assert "mu_x" in result
