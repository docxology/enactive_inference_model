# API index — Enactive Inference Model

Version `1.0.0`. Curated index of the public Python API; module sources live at
the repository root (`model/`, `utils/`, `viz/`, `run_enactive_inference.py`).
The fuller parameter notes remain in [../api_reference.md](../api_reference.md).

## Entry points

| Entry point | Location | Signature / usage |
| --- | --- | --- |
| CLI `run` (default) | `run_enactive_inference.py` (`build_parser`, `main`) | `python run_enactive_inference.py [run]` trains both phenotypes (12,000 steps: 8,000 train / 2,000 eval / 2,000 plot) and writes `data/*.json` and `figures/*.pdf`; `python run_enactive_inference.py plot` regenerates figures from saved `data/`. |
| `run_training_and_simulation()` | `run_enactive_inference.py:97` | Trains expert and novice phenotypes with seed 42 and packages results. |
| `generate_plots(expert_results, novice_results)` | `run_enactive_inference.py:140` | Writes `FigS1_Convergence_{Expert,Novice}.pdf`, `fig3a.pdf`, `fig3b.pdf`, `fig3c.pdf`, `fig4a.pdf`, `fig4b.pdf`, `fig5.pdf` under `figures/`. |
| Programmatic training | `model/training_loop.py` | `train_meditation_model(phenotype=None, experience_level=None, timesteps=..., train_steps=..., seed=42, ...)` returns `(trainer, results)`; `train_meditation(...)` returns the results `dict`. |
| Statistics CLI | `utils.extract_stats` (`run_stats`) | `python -m utils.extract_stats` summarizes the committed JSON results. |

## `model/`

| Symbol | Location | Public surface |
| --- | --- | --- |
| `Layer1Process(phenotype=None, seed=None, experience_level=None)` | `model/l1_generative_process.py:23` | `update(active_states) -> (networks, state)`, `reset(state)`. MVOU network dynamics with `N_SUBSTEPS = 2`. |
| `ThoughtseedModel(input_dim=4, latent_dim=5, hidden_dim=32)` (`MeditationVAE` alias) | `model/l2_recognition.py:41` | `encode(x) -> z`, `decode(z) -> x`, `predict_next(x_t, z_t) -> x_next`. |
| `Layer2Agent(phenotype=None, blanket_l1l2=None, blanket_l2l3=None, experience_level=None)` | `model/l2_recognition.py:99` | `infer_z_step`, `infer_z_from_x`, `update_posterior_z`, `compute_vfe`, `evaluate_policies`, `action_from_policy`, `infer_pi`, `decode_with_state`, `infer_state_belief`; property `vae`/`thoughtseed_model`. |
| `Layer3Monitor(blanket_l2l3=None, bptt_steps=25)` | `model/l3_metacognition.py:53` | `update_meta_awareness_from_conflict(...) -> float`, `select_policy(...) -> q(pi)`, `update_policy_state(...)`, `reset(preserve_habit=False)`. |
| `MarkovBlanket`, `MarkovBlanketL1L2`, `MarkovBlanketL2L3` | `model/markov_blankets.py:13,59,77` | `update_sensory_states`, `update_active_states`, `reset`; strict key validation. |
| `PhenotypeConfig`, `EXPERT_PHENOTYPE`, `NOVICE_PHENOTYPE` | `model/phenotype.py:12,36,44` | Per-phenotype learning and L1 scaling configuration. |
| `MeditationTrainer(phenotype=None, seed=42, experience_level=None)` | `model/training_loop.py:40` | `train(...)`, `save_results(...)`; variational EM window loop with BPTT. |

## `utils/`

| Symbol | Location | Purpose |
| --- | --- | --- |
| `to_float`, `clip_probability`, `softmax`, `policy_posterior`, `normalize_scores`, `normalize_belief`, `belief_entropy`, `state_confidence`, `policy_entropy` | `utils/math_utils.py` | Scalar, probability, belief, and policy-posterior helpers. |
| `clamp_activation`, `ou_step_scalar`, `mse_error`, `recon_error`, `prior_error`, `forward_error`, `networks_to_tensor` | `utils/math_utils.py` | Tensor math, Ornstein-Uhlenbeck stepping, loss helpers, and dict-to-tensor conversion. |
| `get_policy_candidate_order(current_state)`, `get_exit_transition_probs(experience_level, current_state)` | `utils/config.py:155,160` | Policy candidate ordering and state-exit transition priors. |
| Constants (`STATES`, `NETWORKS`, `THOUGHTSEEDS`, `THETA_BASE`, `DWELL_TIMES`, `STATE_TRANSITION_PROBS`, `THOUGHTSEED_STATE_PRIORS`, `LEARNING_RATES`, `TRAIN_STEPS`, `EVAL_STEPS`, `PLOT_STEPS`, `BPTT_STEPS`) | `utils/config.py` | Core model configuration (see [../configuration.md](../configuration.md)). |

## `viz/`

| Symbol | Location | Figure / role |
| --- | --- | --- |
| `plot_convergence(...)` | `viz/convergence.py:175` | Fig. S1 convergence diagnostics (`FigS1_Convergence_{Expert,Novice}.pdf`). |
| `plot_comparison(novice_data, expert_data, save_path)` | `viz/radar_plot.py:20` | `fig3a.pdf` state-conditional network profiles. |
| `prepare_tail_data`, `compute_metrics`, `print_summary` | `viz/analysis_utils.py:38,259,320` | Tail-window (`PLOT_STEPS = 2000`) statistics and summary. |
| `plot_fe_and_dwell(novice_data, expert_data, save_path)` | `viz/analysis_utils.py:395` | `fig3b.pdf` free energy and dwell-time comparisons. |
| `plot_transitions(novice_data, expert_data, save_path)` | `viz/analysis_utils.py:476` | `fig3c.pdf` transition probability matrices. |
| `plot_hierarchy_continuous(data, save_path, level_name)` | `viz/hierarchy.py:21` | `fig4a.pdf` / `fig4b.pdf` hierarchical traces. |
| `plot_attractor_pca(...)` | `viz/attractors.py:155` | `fig5.pdf` pooled PCA state-space geometry. |
| `animate_attractor_dynamics(...)` | `viz/animations.py:14` | Optional trajectory GIF (not run by the CLI). |
| `set_plot_style()`, `save_figure(fig, save_path, label=None)` | `viz/plotting_utils.py:52,62` | Shared plotting style and saving helpers. |
| `compute_metrics`, `print_summary` | `viz/analysis.py` | Thin re-export of the analysis utilities. |

See [../visualization_api.md](../visualization_api.md) for plotting details and
[../data_format.md](../data_format.md) for the saved JSON schema.
