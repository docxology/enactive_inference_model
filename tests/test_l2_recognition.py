"""Tests for model/l2_recognition.py — MeditationVAE + Layer2Agent."""

import pytest
import torch

from model.l2_recognition import MeditationVAE, Layer2Agent
from model.markov_blankets import MarkovBlanketL1L2, MarkovBlanketL2L3
from utils.config import STATES, NETWORKS, THOUGHTSEEDS


# ===========================================================================
# MeditationVAE
# ===========================================================================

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

    def test_predict_next_bounded(self, vae):
        x = torch.rand(4)
        z = torch.rand(5)
        x_next = vae.predict_next(x, z)
        assert x_next.min().item() >= 0.0
        assert x_next.max().item() <= 1.0

    def test_encode_decode_roundtrip(self, vae):
        """Encode then decode should produce same-shaped output."""
        x = torch.tensor([0.5, 0.5, 0.5, 0.5])
        z = vae.encode(x)
        x_recon = vae.decode(z)
        assert x_recon.shape == x.shape

    def test_gradients_flow(self, vae):
        x = torch.rand(4, requires_grad=True)
        z = vae.encode(x)
        recon = vae.decode(z)
        loss = recon.sum()
        loss.backward()
        assert x.grad is not None


# ===========================================================================
# Layer2Agent
# ===========================================================================

class TestLayer2AgentInit:
    def test_components_created(self, l2_agent):
        assert hasattr(l2_agent, "vae")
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
        # Set up sensory state on blanket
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
        obs = {net: torch.tensor(0.5) for net in NETWORKS}
        vfe = l2_agent.compute_vfe("breath_focus", z, obs)
        assert isinstance(vfe, torch.Tensor)
        assert vfe.dim() == 0  # scalar
        assert vfe.item() >= 0

    def test_differentiable(self, l2_agent):
        z = torch.rand(len(THOUGHTSEEDS), requires_grad=True)
        obs = {net: torch.tensor(0.5) for net in NETWORKS}
        vfe = l2_agent.compute_vfe("breath_focus", z, obs)
        vfe.backward()
        assert z.grad is not None


class TestUpdatePosteriorZ:
    def test_returns_refined_tensor(self, l2_agent):
        net_acts = {net: torch.tensor(0.5) for net in NETWORKS}
        l2_agent.blanket_l1l2.update_sensory_states(net_acts)
        l2_agent.blanket_l2l3.update_active_states({"precision_sensory": 0.5})

        activations = torch.rand(len(THOUGHTSEEDS))
        z_rec = torch.rand(len(THOUGHTSEEDS))
        z_post = l2_agent.update_posterior_z(
            "breath_focus", activations, net_acts, z_rec
        )
        assert z_post.shape == (len(THOUGHTSEEDS),)

    def test_bounded_output(self, l2_agent):
        net_acts = {net: torch.tensor(0.5) for net in NETWORKS}
        l2_agent.blanket_l1l2.update_sensory_states(net_acts)
        activations = torch.rand(len(THOUGHTSEEDS))
        z_rec = torch.rand(len(THOUGHTSEEDS))
        z_post = l2_agent.update_posterior_z(
            "breath_focus", activations, net_acts, z_rec
        )
        assert z_post.min().item() >= 0.0
        assert z_post.max().item() <= 1.0


class TestInferZStep:
    def test_returns_tuple(self, l2_agent):
        net_acts = {net: torch.tensor(0.5) for net in NETWORKS}
        l2_agent.blanket_l1l2.update_sensory_states(net_acts)
        activations = torch.rand(len(THOUGHTSEEDS))
        result = l2_agent.infer_z_step(
            "breath_focus", activations, net_acts
        )
        assert isinstance(result, tuple)
        assert len(result) == 2
        acts, z_post = result
        assert acts.shape == (len(THOUGHTSEEDS),)
        assert z_post.shape == (len(THOUGHTSEEDS),)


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
