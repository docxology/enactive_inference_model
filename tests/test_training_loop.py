"""Tests for model/training_loop.py — MeditationTrainer + train_meditation."""

import json
import inspect
import os
from pathlib import Path

import pytest

from model.training_loop import (
    MeditationTrainer,
    train_meditation,
    train_meditation_model,
)
from tests.results_schema import EXPECTED_LEAN_RESULT_KEYS
from utils.config import TOTAL_STEPS, TRAIN_STEPS

_REPO_ROOT = Path(__file__).resolve().parents[1]


# ===========================================================================
# MeditationTrainer.__init__
# ===========================================================================

class TestTrainerInit:
    def test_components_created(self, trainer):
        assert hasattr(trainer, "agent")
        assert hasattr(trainer, "monitor")
        assert hasattr(trainer, "process")
        assert hasattr(trainer, "blanket_l1l2")
        assert hasattr(trainer, "blanket_l2l3")

    def test_level_stored(self, trainer):
        assert trainer.level == "expert"

    def test_seed_stored(self, trainer):
        assert trainer.seed == 42


# ===========================================================================
# MeditationTrainer.train (short run)
# ===========================================================================

class TestTrain:
    def test_returns_results_dict(self):
        t = MeditationTrainer(experience_level="expert", seed=42)
        results = t.train(timesteps=50, enable_learning=True, reseed_rng=True)
        assert isinstance(results, dict)

    def test_results_keys_match_documented_schema(self):
        t = MeditationTrainer(experience_level="expert", seed=42)
        results = t.train(timesteps=50, reseed_rng=True)
        assert set(results.keys()) == EXPECTED_LEAN_RESULT_KEYS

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


class TestCanonicalProtocolDefaults:
    def test_defaults_match_config(self):
        for fn in (MeditationTrainer.train, train_meditation_model, train_meditation):
            params = inspect.signature(fn).parameters
            assert params["timesteps"].default == TOTAL_STEPS
            assert params["train_steps"].default == TRAIN_STEPS

    def test_m_step_skipped_after_train_steps(self, monkeypatch):
        t = MeditationTrainer(experience_level="expert", seed=42)
        flags = []
        original = t._run_m_step_window

        def recording(buffer, enable_learning):
            flags.append(enable_learning)
            return original(buffer, enable_learning)

        monkeypatch.setattr(t, "_run_m_step_window", recording)
        results = t.train(timesteps=75, train_steps=50, reseed_rng=True)

        assert len(results["state_history"]) == 75
        assert flags == [True, True, False]


# ===========================================================================
# train_meditation convenience wrapper
# ===========================================================================

class TestTrainMeditation:
    def test_expert(self, expert_results):
        assert expert_results["experience_level"] == "expert"
        assert len(expert_results["state_history"]) == 100
        assert set(expert_results.keys()) == EXPECTED_LEAN_RESULT_KEYS

    def test_novice(self, novice_results):
        assert novice_results["experience_level"] == "novice"
        assert len(novice_results["state_history"]) == 100
        assert set(novice_results.keys()) == EXPECTED_LEAN_RESULT_KEYS

    @pytest.mark.parametrize("experience_level", ["expert", "novice"])
    def test_short_run_keys_match_schema(self, experience_level):
        results = train_meditation(
            experience_level=experience_level,
            timesteps=8,
            seed=7,
            save_results=False,
            reseed_rng=True,
        )
        assert set(results.keys()) == EXPECTED_LEAN_RESULT_KEYS

    def test_reproducibility(self):
        r1 = train_meditation(
            timesteps=50, seed=99, save_results=False, reseed_rng=True
        )
        r2 = train_meditation(
            timesteps=50, seed=99, save_results=False, reseed_rng=True
        )
        assert r1["state_history"] == r2["state_history"]
        for fe1, fe2 in zip(r1["free_energy_history"], r2["free_energy_history"]):
            assert abs(fe1 - fe2) < 1e-4


# ===========================================================================
# MeditationTrainer.save_results
# ===========================================================================

class TestSaveResults:
    def test_writes_valid_json(self, tmp_path):
        t = MeditationTrainer(experience_level="expert", seed=42)
        t.train(timesteps=30, reseed_rng=True)
        output_dir = str(tmp_path / "output")
        t.save_results(output_dir=output_dir)

        files = os.listdir(output_dir)
        json_files = [f for f in files if f.endswith(".json")]
        assert len(json_files) == 1

        with open(os.path.join(output_dir, json_files[0]), "r") as f:
            data = json.load(f)
        assert data["experience_level"] == "expert"
        assert data["timesteps"] == 30
        assert set(data.keys()) == EXPECTED_LEAN_RESULT_KEYS


class TestCommittedResultsJson:
    """Optional: committed sample under data/ matches schema (docs/data_format.md)."""

    def test_data_sample_expert_keys(self):
        path = _REPO_ROOT / "data" / "training_results_expert_seed42.json"
        if not path.is_file():
            pytest.skip(f"No committed sample at {path}")
        with open(path) as f:
            data = json.load(f)
        assert set(data.keys()) == EXPECTED_LEAN_RESULT_KEYS
