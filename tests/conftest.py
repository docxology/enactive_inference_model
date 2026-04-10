"""Shared pytest fixtures for enactive inference model tests.

All fixtures use real methods — no mocks or fakes.
"""

import os
import matplotlib
matplotlib.use('Agg')
import pytest
import torch
import numpy as np

# Workaround for OpenMP conflict on macOS
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

from utils.config import STATES, NETWORKS, THOUGHTSEEDS
from model.markov_blankets import MarkovBlanketL1L2, MarkovBlanketL2L3
from model.l1_generative_process import Layer1Process
from model.l2_recognition import Layer2Agent, MeditationVAE
from model.l3_metacognition import Layer3Monitor
from model.training_loop import MeditationTrainer, train_meditation



# ---------------------------------------------------------------------------
# Short training results (real, not mocked)
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def expert_results():
    """Real 100-step expert training run (session-scoped for speed)."""
    return train_meditation(
        experience_level="expert", timesteps=100, seed=42, save_results=False
    )


@pytest.fixture(scope="session")
def novice_results():
    """Real 100-step novice training run (session-scoped for speed)."""
    return train_meditation(
        experience_level="novice", timesteps=100, seed=42, save_results=False
    )


# ---------------------------------------------------------------------------
# Tensor / dict fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def sample_z():
    """Sample thoughtseed activation tensor (5 dims)."""
    return torch.tensor([0.8, 0.1, 0.05, 0.15, 0.6], dtype=torch.float32)


@pytest.fixture
def sample_network_acts():
    """Sample network activations dict."""
    return {"DMN": 0.45, "VAN": 0.55, "DAN": 0.60, "FPN": 0.50}


@pytest.fixture
def sample_state_history():
    """A short deterministic state history for testing analysis functions."""
    return (
        ["breath_focus"] * 20
        + ["mind_wandering"] * 15
        + ["meta_awareness"] * 5
        + ["redirect_attention"] * 10
        + ["breath_focus"] * 10
    )


# ---------------------------------------------------------------------------
# Component fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def blanket_l1l2():
    return MarkovBlanketL1L2(smoothing=0.0)


@pytest.fixture
def blanket_l2l3():
    return MarkovBlanketL2L3(smoothing=0.0)


@pytest.fixture
def l1_process():
    return Layer1Process(experience_level="expert", seed=42)


@pytest.fixture
def vae():
    return MeditationVAE(input_dim=4, latent_dim=5, hidden_dim=32)


@pytest.fixture
def l2_agent():
    bl12 = MarkovBlanketL1L2()
    bl23 = MarkovBlanketL2L3()
    return Layer2Agent(experience_level="expert", blanket_l1l2=bl12, blanket_l2l3=bl23)


@pytest.fixture
def l3_monitor():
    return Layer3Monitor(blanket_l2l3=MarkovBlanketL2L3())


@pytest.fixture
def trainer():
    return MeditationTrainer(experience_level="expert", seed=42)


@pytest.fixture
def tmp_plot_path(tmp_path):
    """Temporary path for plot output."""
    return str(tmp_path / "test_plot.pdf")
