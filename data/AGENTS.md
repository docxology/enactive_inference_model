# AGENTS.md — Data 

> Guidelines managing JSON generated logs inside the `data/` directory.

---

## Data Management & Integrity 

1. **Automated Logs Only**: This directory remains an automated dump point for experimental logs representing `expert` and `novice` model comparisons. 
2. **No Faked Outputs**: Do not insert, commit or simulate mocked manual JSON logs. Allow genuine `run_enactive_inference.py` operational blocks to populate this repository folder realistically. 
3. **Reproducibility Validation**: Ensure training seeds align correctly during generation so subsequent reruns recreate identical output arrays. 
