"""Contract: keys returned by MeditationTrainer._package_results / train_meditation.

Keep in sync with docs/data_format.md and model/training_loop.py `_package_results`.
"""

from typing import FrozenSet

# Exactly the keys written by MeditationTrainer._package_results()
EXPECTED_LEAN_RESULT_KEYS: FrozenSet[str] = frozenset(
    {
        "experience_level",
        "seed",
        "timesteps",
        "free_energy_history",
        "loss_history",
        "meta_awareness_history",
        "state_history",
        "transitions",
        "network_activations_history",
        "thoughtseed_activations_history",
        "thoughtseed_prior_activations_history",
    }
)
