# Manuscript rendering — Enactive Inference Model

`docs/manuscript/` holds the source-grounded **companion** to the subject paper
(not the paper itself). It adds no new scientific claims or results; every
number is quoted from a named repository file.

`docs/manuscript/config.yaml` sets `paper.version: "1.0.0"` and lists the four
sections in order:

1. `companion.md` — paper concepts mapped to code with `file:line` pointers
2. `reproduction.md` — environment, run, plot, and test recipe
3. `figure_map.md` — figure-to-module map and `figures/` vs `output/` notes
4. `references.md` — citation verification status and license scope

The bibliography is `docs/manuscript/references.bib` (subject paper arXiv record,
related Thoughtseeds paper, repository metadata, software citation principles,
and the docxology public-repository standard). `docs/manuscript/figures/`
documents figure assets; the retained claim ledger is
`docs/manuscript/retained_claim_ledger.yaml`.

## Offline standard validate, render, and check

```bash
python -m pip install pyyaml
python scripts/render_manuscript.py --root . --formats md,html
python scripts/render_manuscript.py --root . --check
```

This validates the listed sections (exist, non-empty, no `{{token}}`/`<<TOKEN>>`
placeholders) and writes `output/manuscript/_combined_manuscript.md`,
`output/manuscript/manuscript.html`, and a deterministic
`output/manuscript/render_manifest.json` with SHA-256 digests. Output is ignored
and never hand-edited.

## Pinned Template companion build

The full combined PDF/HTML build with the pinned Template stages is documented
in [../manuscript/README.md](../manuscript/README.md). Editing rules are in
[../manuscript/AGENTS.md](../manuscript/AGENTS.md): re-verify every `file:line`
pointer with `grep -n` after source edits.
