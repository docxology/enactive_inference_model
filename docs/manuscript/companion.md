# Companion: Paper Concepts to Code

Line numbers refer to the commit this folder was written against and were
checked with `grep -n`. Re-check them after editing the sources. Numeric values
are quoted from the file named in each row.

## Run protocol

| Concept | Value | Source |
|---------|-------|--------|
| Train / eval / plot windows | 8000 / 2000 / 2000 steps | `utils/config.py:125-127` (`TRAIN_STEPS`, `EVAL_STEPS`, `PLOT_STEPS`) |
| Total run length | `TRAIN_STEPS + EVAL_STEPS + PLOT_STEPS` (12000) | `utils/config.py:128`; `timesteps` field of `data/training_results_expert_seed42.json` |
| Seed | 42 | `run_enactive_inference.py:57` (`SEED`) |
| Seeding of torch and Layer 1 RNG | `torch.manual_seed`, `np.random.RandomState` | `model/training_loop.py:58`, `model/l1_generative_process.py:46` |
| Integration step, BPTT window | `DEFAULT_DT = 0.2`, `BPTT_STEPS = 25` | `utils/config.py:122-123` |
| Entry point, `run` and `plot` subcommands | | `run_enactive_inference.py:238` (`build_parser`), `:267` (`main`) |
| Train then save results | | `run_enactive_inference.py:97` (`run_training_and_simulation`) |
| Figure generation from tail window | | `run_enactive_inference.py:140` (`generate_plots`) |

## Vocabulary (declared in `utils/config.py`)

| Concept | Items | Source |
|---------|-------|--------|
| 4 states (BF, MW, MA, RA) | `breath_focus`, `mind_wandering`, `meta_awareness`, `redirect_attention` | `utils/config.py:13` |
| 4 networks | DMN, VAN, DAN, FPN | `utils/config.py:14` |
| 5 thoughtseeds | `attend_breath`, `pain_discomfort`, `pending_tasks`, `aha_moment`, `equanimity` | `utils/config.py:15` |
| Phenotypes | `EXPERT_PHENOTYPE`, `NOVICE_PHENOTYPE` | `model/phenotype.py:36`, `:44` |
| Learning rates (novice / expert) | 0.01 / 0.02 | `utils/config.py:150-152` |
| Per-state coupling, dwell ranges, transition priors | | `utils/config.py:17` (`THETA_BASE`), `:57` (`DWELL_TIMES`), `:72` (`STATE_TRANSITION_PROBS`) |
| Thoughtseed priors per state | | `utils/config.py:87` (`THOUGHTSEED_STATE_PRIORS`) |

## Three layers

| Layer | Role in the code | Source |
|-------|------------------|--------|
| 1: generative process | Multivariate Ornstein-Uhlenbeck network dynamics with state-dependent coupling; 2 substeps | `model/l1_generative_process.py:23` (`Layer1Process`), `:28` (`N_SUBSTEPS`), `:165` (`update`) |
| 2: recognition | Encoder/decoder over thoughtseeds, forward model, variational free energy, expected free energy policy evaluation | `model/l2_recognition.py:41` (`ThoughtseedModel`), `:99` (`Layer2Agent`), `:197` (`compute_vfe`), `:341` (`_evaluate_efe`), `:398` (`evaluate_policies`) |
| 3: metacognition | Policy-versus-habit conflict via KL divergence, gated by thoughtseed ignition; policy selection | `model/l3_metacognition.py:22` (`Layer3Monitor`), `:91` (`select_policy`), `:140` (`update_meta_awareness_from_conflict`), ignition gate at `:159`, KL at `:175` |
| Markov blankets | L1-L2 and L2-L3 interfaces (sensory and active states) | `model/markov_blankets.py:13`, `:59` (`MarkovBlanketL1L2`), `:77` (`MarkovBlanketL2L3`) |
| Training | Variational EM with BPTT; E-step, M-step, result packaging | `model/training_loop.py:40` (`MeditationTrainer`), `:87` (`_e_step`), `:268` (`_m_step`), `:376` (`train`), `:461` (`_package_results`) |

Layer 3 uses an ignition gate built from `aha_moment`, `equanimity`, and the
larger of `pain_discomfort` and `pending_tasks` (`model/l3_metacognition.py:153-160`).
The README states the same summary at a higher level (`README.md`, Architecture).

## Equations

The repository's own mathematical reference is [`../equations.md`](https://github.com/docxology/enactive_inference_model/blob/a7258556dfe152941600cabb34bd37a858086b17/docs/equations.md);
layer details are in [`../layer1_generative_process.md`](https://github.com/docxology/enactive_inference_model/blob/a7258556dfe152941600cabb34bd37a858086b17/docs/layer1_generative_process.md),
[`../layer2_recognition.md`](https://github.com/docxology/enactive_inference_model/blob/a7258556dfe152941600cabb34bd37a858086b17/docs/layer2_recognition.md), and
[`../layer3_metacognition.md`](https://github.com/docxology/enactive_inference_model/blob/a7258556dfe152941600cabb34bd37a858086b17/docs/layer3_metacognition.md). This companion does not
restate equations; see those files.

## Saved results

The `expert` and `novice` labels refer to simulated phenotypes configured in
`model/phenotype.py`. The runner saves each trajectory from
`run_training_and_simulation` (`run_enactive_inference.py:97`) as one JSON file
under `data/`
(`training_results_expert_seed42.json`, `training_results_novice_seed42.json`).
Fields (checked against the committed files): `experience_level`, `seed`,
`timesteps`, `free_energy_history`, `loss_history`, `meta_awareness_history`,
`state_history`, `transitions`, `network_activations_history`,
`thoughtseed_activations_history`, `thoughtseed_prior_activations_history`.
Schema narrative: [`../data_format.md`](https://github.com/docxology/enactive_inference_model/blob/a7258556dfe152941600cabb34bd37a858086b17/docs/data_format.md).

Event counts in the `transitions` field of the committed files: 210 (expert)
and 183 (novice) in `data/`. The legacy snapshot under `output/data/` is a
different, longer run; see [figure_map.md](https://github.com/docxology/enactive_inference_model/blob/a7258556dfe152941600cabb34bd37a858086b17/docs/manuscript/figure_map.md).
