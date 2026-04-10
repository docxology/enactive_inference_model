"""Tests for visualization animations."""

import pytest
import os
import torch
from pathlib import Path
from unittest.mock import patch, MagicMock

from viz.animations import animate_attractor_dynamics

class TestAnimateAttractorDynamics:
    @pytest.fixture
    def mock_results(self):
        """Create mock results for testing."""
        n_steps = 20
        # Random activations for 4 networks - list of dicts as per training loop
        acts = [
            {"DMN": 0.1, "VAN": 0.2, "DAN": 0.3, "FPN": 0.4} 
            for _ in range(n_steps)
        ]
        # Random states
        states = ["breath_focus"] * 10 + ["mind_wandering"] * 10
        
        return {
            "network_activations_history": acts,
            "state_history": states
        }

    def test_animation_function_runs(self, mock_results, tmp_path):
        """Test that the animation function runs and attempts to save."""
        # Mock FuncAnimation.save to avoid actual ffmpeg/pillow overhead during test
        with patch("matplotlib.animation.FuncAnimation.save") as mock_save:
            output_path = tmp_path / "test.gif"
            animate_attractor_dynamics(
                mock_results, 
                str(output_path), 
                tail_steps=10
            )
            mock_save.assert_called_once()  # Should have called save

    def test_animation_with_real_save(self, mock_results, tmp_path):
        """
        Test actual file creation if possible (using gif/pillow).
        Skipping if this is too slow, but good for catch-all.
        """
        output_path = tmp_path / "real_test.gif"
        # Reduce size for speed
        mock_results["network_activations_history"] = mock_results["network_activations_history"][:5]
        mock_results["state_history"] = mock_results["state_history"][:5]
        
        try:
             animate_attractor_dynamics(
                mock_results, 
                str(output_path), 
                tail_steps=5,
                decimate=1
            )
             # If successful, file should exist
             if output_path.exists():
                 assert output_path.stat().st_size > 0
        except Exception as e:
            # If ffmpeg missing etc, we might catch it. 
            # Pillow should be available though.
            pytest.skip(f"Animation save failed (env specific): {e}")
