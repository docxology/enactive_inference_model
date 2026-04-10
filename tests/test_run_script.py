"""Tests for run_enactive_inference.py orchestrator script using real integration tests."""

import sys
import shutil
import pytest
from pathlib import Path
from unittest.mock import patch

import run_enactive_inference as orchestrator

class TestOrchestratorIntegration:
    """Integration tests that actually run the model pipeline."""

    @pytest.fixture
    def output_dir(self, tmp_path):
        """Temporary directory for test outputs."""
        d = tmp_path / "output_test"
        d.mkdir()
        return d

    def test_help(self, capsys):
        """Test that --help prints usage."""
        with patch.object(sys, 'argv', ['prog', '--help']):
            with pytest.raises(SystemExit) as exc:
                orchestrator.main()
            assert exc.value.code == 0
        captured = capsys.readouterr()
        assert "Enactive Inference Model Orchestrator" in captured.out
        assert "run" in captured.out
        assert "plot" in captured.out

    def test_full_run_and_plot_pipeline(self, output_dir):
        """Run a short simulation and verify all artifacts are created."""
        data_dir = output_dir / "data"
        plot_dir = output_dir / "figures"
        anim_dir = output_dir / "animations"

        # 1. Run Simulation (short timesteps for speed)
        # using only one phenotype to save time, or both if needed for comparison plots
        cmd_run = [
            'prog', 'run',
            '--timesteps', '50',
            '--phenotypes', 'expert', 'novice',
            '--data-dir', str(data_dir),
            '--plot-dir', str(plot_dir),
            '--animation-dir', str(anim_dir),
            '--tail-steps', '20',
            # We allow plotting in this same command (default behavior)
        ]

        with patch.object(sys, 'argv', cmd_run):
            # This will run training AND plotting because we didn't pass --no-plots
            orchestrator.main()

        # 2. Verify Data Artifacts
        assert (data_dir / "training_results_expert_seed42.json").exists()
        assert (data_dir / "training_results_novice_seed42.json").exists()

        # 3. Verify Plot Artifacts (Comparative plots should exist)
        assert (plot_dir / "FigS1_Convergence_Expert.pdf").exists()
        assert (plot_dir / "fig2a.pdf").exists()  # Radar
        assert (plot_dir / "fig2b.pdf").exists()  # FE & Dwell
        assert (plot_dir / "fig4.pdf").exists()   # Attractor PCA

    def test_plot_command_only(self, output_dir):
        """Test the 'plot' command correctly loads existing data."""
        data_dir = output_dir / "data"
        plot_dir = output_dir / "figures_retry"
        
        # Create dummy data properly formatted
        data_dir.mkdir(parents=True, exist_ok=True)
        dummy_results = {
            "experience_level": "expert",
            "seed": 99,
            "timesteps": 100,
            "state_history": ["breath_focus"] * 100,
            "free_energy_history": [0.5] * 100,
            "loss_history": [0.5] * 100,
            "meta_awareness_history": [0.1] * 100,
            "network_activations_history": [{"DMN": 0.0}] * 100,
            "thoughtseed_activations_history": [[0.0]] * 100,
            "dominant_ts_history": ["A"] * 100,
            "action_errors_history": [0.0] * 100,
        }
        
        import json
        with open(data_dir / "training_results_expert_seed99.json", "w") as f:
            json.dump(dummy_results, f)

        cmd_plot = [
            'prog', 'plot',
            '--data-dir', str(data_dir),
            '--plot-dir', str(plot_dir),
            '--phenotypes', 'expert',
            '--seed', '99',
            '--tail-steps', '50',
            '--no-animations'
        ]

        with patch.object(sys, 'argv', cmd_plot):
            orchestrator.main()

        assert (plot_dir / "FigS1_Convergence_Expert.pdf").exists()
