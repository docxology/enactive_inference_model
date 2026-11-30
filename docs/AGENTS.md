# AGENTS.md — Documentation 

> Development guidelines for AI agents and human contributors working within the `docs/` module.

---

## Documentation Standards

1. **Accuracy**: Maintain modular, accurate internal guides bridging operational Python instructions with overarching Active Inference conceptual theories.
2. **Link Verification**: Ensure links connecting within `README.md` and related `.md` structures never break. 
3. **Synchronization**: Synchronize `extending.md`, `configuration.md`, and `architecture.md` immediately mapping any internal parameter changes made to `utils/config.py`. When `MeditationTrainer._package_results` changes, update `data_format.md` and `tests/results_schema.py` together.
4. **Authenticity**: Never fabricate details in markdown files; only describe exactly what operates in codebase paths.
5. **Manuscript folder**: `docs/manuscript/` holds the source-grounded companion to the subject paper. It adds no new claims; every number is quoted from a repository file with its path, and `file:line` pointers are re-verified with `grep -n` after source edits. Never create a root `manuscript/` folder. See [manuscript/AGENTS.md](manuscript/AGENTS.md).
