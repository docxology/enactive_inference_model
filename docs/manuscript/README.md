# Manuscript Companion

> **Companion documentation for the docxology fork of
> [`prakash-kavi/enactive_inference_model`](https://github.com/prakash-kavi/enactive_inference_model).
> This is not the paper.** It maps what the code in this repository implements
> and how to reproduce it. It adds no new scientific claims, results, or
> numbers: every number quoted here comes from a repository file named next to it.

## Subject paper

Kavi, P. C., Friedman, D. A., and Patow, G. *Recognizing Mind Wandering: A
Computational Phenomenology of Focused-Attention Meditation.* `arXiv:2607.14833`
(q-bio.NC), first posted 2026-07-16, v2 updated 2026-11-11. No DOI is listed
on arXiv. See [references.md](references.md) for the metadata source and the
unverified status of the citation in the root `README.md`.

The paper's text is not reproduced here. Read it at
<https://arxiv.org/abs/2607.14833>.

## Contents

| File | Purpose |
|------|---------|
| [companion.md](companion.md) | Paper-level concepts mapped to code with `file:line` pointers |
| [reproduction.md](reproduction.md) | Environment, run, plot, and test recipe |
| [figure_map.md](figure_map.md) | Figure file to generating module table; `figures/` vs `output/figures/` |
| [references.md](references.md) | Citation sources and verification status |
| [AGENTS.md](AGENTS.md) | Rules for editing this folder |

## Build the companion

[The configuration](config.yaml) selects PDF and HTML. Set `source_checkout`
to the absolute path of a disposable source checkout named
`enactive_inference_model`. Use a separate checkout of the
[pinned Template preparation revision](https://github.com/docxology/template/commit/a3b72e74b11c6f6a9ab7e734715bdc92e58ca962)
with the [required renderer tools](https://github.com/docxology/template/blob/a3b72e74b11c6f6a9ab7e734715bdc92e58ca962/docs/guides/startup-and-setup.md).

Run from the Template checkout.

```sh
uv sync --locked --python 3.14
mkdir -p projects/working
ln -s "$source_checkout" projects/working/enactive_inference_model
uv run --no-sync python scripts/pipeline/stage_03_render.py --project working/enactive_inference_model
uv run --no-sync python scripts/pipeline/stage_04_validate.py --project working/enactive_inference_model
```

Open the combined PDF in `output/pdf/` and `output/web/index.html` in the
disposable source checkout. Check the retained-record descriptions and
links in both editions. Record the source commit and Template revision
with `output/reports/rendered_provenance.json`. The renderer reads the
existing companion sources and retained records.

## Credit

The model, code, and original documentation are by the upstream authors
(see the repository `CITATION.cff` and root `README.md`). The upstream
repository carries no license file, so rights to upstream code remain with the
upstream authors; the fork's original documentation, compliance scripts, and
repository-standard tests are released under Apache-2.0 (root `LICENSE`).
