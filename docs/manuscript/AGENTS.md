# AGENTS.md - docs/manuscript

Rules for agents and contributors editing this folder.

1. **Companion, not paper.** Keep the "companion documentation for the fork, not
   the paper" label in `README.md`. Never copy text from the paper; summarize
   and cite.
2. **No new claims.** Every number must be quoted from a repository file, and
   the file path must appear next to it. Do not add results, statistics, or
   interpretations that the repository does not already state.
3. **Pointers are checked.** A `file:line` pointer must be re-verified with
   `grep -n` after any edit to the cited source file.
4. **Citation metadata** comes only from verified sources (arXiv API or the
   upstream repository files). Omit what cannot be verified.
5. **No LICENSE changes here.** Do not alter licensing claims from this folder;
   the fork's documentation/compliance license scope is recorded in the root
   `LICENSE`, `CITATION.cff`, and `README.md`.
6. **American English; no absolute local paths, secrets, or private links.**
7. Manuscript sources live here, never in a root `manuscript/` folder.
