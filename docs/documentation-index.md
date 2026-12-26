# Documentation index — Enactive Inference Model

Complete index of tracked documentation. Start at [README.md](README.md).

## Standard surfaces

| Document | Purpose |
| --- | --- |
| [README.md](README.md) | Documentation front door and map |
| [repository-standard.md](repository-standard.md) | Docxology public-repository standard compliance and root-layout mapping |
| [documentation-index.md](documentation-index.md) | This index |
| [verification.md](verification.md) | Reproducible verification commands and expected results |
| [guides/getting-started.md](guides/getting-started.md) | Environment, install, and first run |
| [guides/testing.md](guides/testing.md) | Test layout, commands, and CI |
| [guides/manuscript-rendering.md](guides/manuscript-rendering.md) | Companion manuscript validation and rendering |
| [guides/versioning-and-releases.md](guides/versioning-and-releases.md) | Versioning, citation, and license scope |
| [api/README.md](api/README.md) | API reference organization |
| [api/index.md](api/index.md) | Curated public API index |
| [releases/v1.0.0.md](releases/v1.0.0.md) | Release notes v1.0.0 |

## Architecture and theory

| Document | Purpose |
| --- | --- |
| [architecture.md](architecture.md) | Three-layer hierarchy, Markov blankets, data flow |
| [equations.md](equations.md) | Mathematical reference for model equations |
| [active_inference_primer.md](active_inference_primer.md) | Active inference concepts used in the model |

## Model components

| Document | Purpose |
| --- | --- |
| [layer1_generative_process.md](layer1_generative_process.md) | MVOU dynamics, coupling matrices, state transitions |
| [layer2_recognition.md](layer2_recognition.md) | VAE architecture, variational inference, policy selection |
| [layer3_metacognition.md](layer3_metacognition.md) | Meta-awareness computation and precision modulation |
| [markov_blankets.md](markov_blankets.md) | Sensory/active state interfaces between layers |
| [training.md](training.md) | BPTT loop, loss balancing, gradient management |

## Configuration, data, visualization

| Document | Purpose |
| --- | --- |
| [configuration.md](configuration.md) | Configurable parameters with defaults |
| [phenotypes.md](phenotypes.md) | Expert vs novice differences |
| [figures.md](figures.md) | Generated figure filenames and source modules |
| [visualization_api.md](visualization_api.md) | Plotting functions, style system, customization |
| [data_format.md](data_format.md) | JSON output schema and fields |
| [api_reference.md](api_reference.md) | Original detailed public API reference |
| [extending.md](extending.md) | How to extend states, networks, thoughtseeds, losses |

## Manuscript companion

| Document | Purpose |
| --- | --- |
| [manuscript/README.md](manuscript/README.md) | Companion overview and build/render instructions |
| [manuscript/companion.md](manuscript/companion.md) | Paper concepts mapped to code (`file:line` pointers) |
| [manuscript/reproduction.md](manuscript/reproduction.md) | Environment, run, plot, and test recipe |
| [manuscript/figure_map.md](manuscript/figure_map.md) | Figure-to-module map; `figures/` vs `output/` |
| [manuscript/references.md](manuscript/references.md) | Citation sources, verification status, license scope |
| [manuscript/AGENTS.md](manuscript/AGENTS.md) | Rules for editing the manuscript folder |
| [manuscript/retained_claim_ledger.yaml](manuscript/retained_claim_ledger.yaml) | Retained claim ledger |

## Development

| Document | Purpose |
| --- | --- |
| [AGENTS.md](AGENTS.md) | Agent and contributor development rules |
| [../tests/README.md](../tests/README.md) | Test suite layout and run notes |
| [../CONTRIBUTING.md](../CONTRIBUTING.md) | Contribution workflow and checks |
