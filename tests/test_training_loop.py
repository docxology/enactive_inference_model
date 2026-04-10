"""Tests for model/training_loop.py — MeditationTrainer + train_meditation."""

import json
import pytest
import torch

from model.training_loop import MeditationTrainer, train_meditation
from utils.config import STATES, NETWORKS, THOUGHTSEEDS


# ===========================================================================
# MeditationTrainer.__init__
# ===========================================================================

class TestTrainerInit:
    def test_components_created(self, trainer):
        assert hasattr(trainer, "agent")
        assert hasattr(trainer, "monitor")
        assert hasattr(trainer, "process")  # Was l1_process in test, but is self.process in code
        assert hasattr(trainer, "blanket_l1l2")
        assert hasattr(trainer, "blanket_l2l3")

    def test_level_stored(self, trainer):
        assert trainer.level == "expert"

    def test_seed_stored(self, trainer):
        assert trainer.seed == 42


# ===========================================================================
# MeditationTrainer.step
# ===========================================================================

class TestStep:
    def test_returns_loss_tensor(self, trainer):
        trainer._reset_run_state(reseed_rng=True)
        activations = torch.rand(len(THOUGHTSEEDS))
        loss, state, new_acts, metrics = trainer.step(
            t=0, activations=activations, enable_learning=True
        )
        assert isinstance(loss, torch.Tensor)
        assert loss.dim() == 0

    def test_returns_valid_state(self, trainer):
        trainer._reset_run_state(reseed_rng=True)
        activations = torch.rand(len(THOUGHTSEEDS))
        _, state, _, _ = trainer.step(t=0, activations=activations)
        assert state in STATES

    def test_returns_activations(self, trainer):
        trainer._reset_run_state(reseed_rng=True)
        activations = torch.rand(len(THOUGHTSEEDS))
        _, _, new_acts, _ = trainer.step(t=0, activations=activations)
        assert new_acts.shape == (len(THOUGHTSEEDS),)

    def test_returns_metrics_dict(self, trainer):
        trainer._reset_run_state(reseed_rng=True)
        activations = torch.rand(len(THOUGHTSEEDS))
        _, _, _, metrics = trainer.step(t=0, activations=activations)
        assert isinstance(metrics, dict)


# ===========================================================================
# MeditationTrainer.train (short run)
# ===========================================================================

class TestTrain:
    def test_returns_results_dict(self):
        t = MeditationTrainer(experience_level="expert", seed=42)
        results = t.train(timesteps=50, enable_learning=True, reseed_rng=True)
        assert isinstance(results, dict)

    def test_results_contain_required_keys(self):
        t = MeditationTrainer(experience_level="expert", seed=42)
        results = t.train(timesteps=50, reseed_rng=True)
        required_keys = [
            "experience_level", "seed", "timesteps",
            "state_history", "free_energy_history", "loss_history",
            "meta_awareness_history", "network_activations_history",
            "thoughtseed_activations_history", "dominant_ts_history",
            "action_errors_history", "final_free_energy",
            "avg_dwell_times", "avg_action_errors",
            "transition_matrix", "transitions",
        ]
        for key in required_keys:
            assert key in results, f"Missing key: {key}"

    def test_history_lengths_match_timesteps(self):
        t = MeditationTrainer(experience_level="expert", seed=42)
        results = t.train(timesteps=50, reseed_rng=True)
        assert len(results["state_history"]) == 50
        assert len(results["free_energy_history"]) == 50
        assert len(results["meta_awareness_history"]) == 50
        assert len(results["network_activations_history"]) == 50
        assert len(results["thoughtseed_activations_history"]) == 50

    def test_no_learning_mode(self):
        t = MeditationTrainer(experience_level="expert", seed=42)
        results = t.train(timesteps=30, enable_learning=False, reseed_rng=True)
        assert len(results["state_history"]) == 30


# ===========================================================================
# MeditationTrainer._package_results
# ===========================================================================

class TestPackageResults:
    def test_avg_dwell_times_all_states(self):
        t = MeditationTrainer(experience_level="expert", seed=42)
        results = t.train(timesteps=100, reseed_rng=True)
        for state in STATES:
            assert state in results["avg_dwell_times"]

    def test_transition_matrix_structure(self):
        t = MeditationTrainer(experience_level="expert", seed=42)
        results = t.train(timesteps=100, reseed_rng=True)
        tm = results["transition_matrix"]
        for from_state in STATES:
            assert from_state in tm
            assert isinstance(tm[from_state], dict)

    def test_network_activations_format(self):
        t = MeditationTrainer(experience_level="expert", seed=42)
        results = t.train(timesteps=50, reseed_rng=True)
        entry = results["network_activations_history"][0]
        assert isinstance(entry, dict)
        assert set(entry.keys()) == set(NETWORKS)


# ===========================================================================
# MeditationTrainer._reset_run_state
# ===========================================================================

class TestResetRunState:
    def test_clears_histories(self):
        t = MeditationTrainer(experience_level="expert", seed=42)
        t.train(timesteps=20, reseed_rng=True)
        t._reset_run_state(reseed_rng=True)
        # After reset, internal history lists should be empty
        assert len(t.history['states']) == 0
        assert len(t.history['free_energy']) == 0


# ===========================================================================
# MeditationTrainer.save_results
# ===========================================================================

class TestSaveResults:
    def test_writes_valid_json(self, tmp_path):
        t = MeditationTrainer(experience_level="expert", seed=42)
        t.train(timesteps=30, reseed_rng=True)
        output_dir = str(tmp_path / "output")
        t.save_results(output_dir=output_dir)

        # Find the JSON file
        import os
        files = os.listdir(output_dir)
        json_files = [f for f in files if f.endswith(".json")]
        assert len(json_files) == 1

        with open(os.path.join(output_dir, json_files[0]), "r") as f:
            data = json.load(f)
        assert data["experience_level"] == "expert"
        assert data["timesteps"] == 30


# ===========================================================================
# train_meditation convenience wrapper
# ===========================================================================

class TestTrainMeditation:
    def test_expert(self, expert_results):
        assert expert_results["experience_level"] == "expert"
        assert len(expert_results["state_history"]) == 100

    def test_novice(self, novice_results):
        assert novice_results["experience_level"] == "novice"
        assert len(novice_results["state_history"]) == 100

    def test_reproducibility(self):
        r1 = train_meditation(timesteps=50, seed=99, save_results=False, reseed_rng=True)
        r2 = train_meditation(timesteps=50, seed=99, save_results=False, reseed_rng=True)
        assert r1["state_history"] == r2["state_history"]
        for fe1, fe2 in zip(r1["free_energy_history"], r2["free_energy_history"]):
            assert abs(fe1 - fe2) < 1e-4
