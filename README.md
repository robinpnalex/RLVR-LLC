# How Reinforcement Learning Changes Model Circuits: Testing Refined Local Learning Coefficients

Reproducible experimental pipeline (Phases 0–5) combining causal circuit analysis with refined Local Learning Coefficients (component-refined `wrLLC`, data-refined `drLLC`, and joint `wdrLLC`, using both Expected Regret $R(\theta) = \mathbb{E}_x[1 - p_\theta(y^*(x) \mid x)]$ with EOS termination and NLL) across RLVR (GRPO) vs. SFT checkpoints on verifiable arithmetic tasks.

## Hypotheses

Evaluated per [research-proposal.pdf](research-proposal.pdf):
- **H2 (Primary):** Refined LLC changes identify when and where causal roles change (tested against reward-based, evenly spaced, and shifted-timeline null baselines).
- **H1 (Mechanistic Pattern):** RLVR mainly strengthens or recruits existing arithmetic mechanisms (distinguished via input contrasts, component/path interventions, and related-task baseline roles, with unresolved cases reported separately).
- **H3 (Exploratory):** Task-specific LLC patterns differ between causally established recruitment and strengthening on separate runs.

## Repository Layout

```text
RLVR-LLC/
├── pyproject.toml
├── README.md
├── research-proposal.pdf
├── LLC-paper.md
├── configs/
│   ├── phase0_pilot.yaml
│   ├── pretrained_grpo.yaml
│   ├── pretrained_sft.yaml
│   ├── causal_patching.yaml
│   └── llc_sgld.yaml
├── src/aaai_rlvr_llc/
│   ├── __init__.py
│   ├── env/          # storage, VRAM, and GPU precision guards
│   ├── data/         # deterministic algebraic & unfamiliar-base arithmetic + verifier
│   ├── pilot/        # Phase 0 toy transformer, SFT+RLVR pilot & preregistration lock
│   ├── training/     # 135M–500M SFT prep, branched GRPO vs. SFT, checkpoint manager
│   ├── causal/       # attribution patching (EAP), activation/path patching, controls
│   ├── llc/          # localized SGLD (R(theta) w/ EOS & NLL), wrLLC/drLLC/wdrLLC
│   └── eval/         # change-point detector, H2/H1/H3 tests, baselines, paper tables
├── scripts/
│   ├── run_phase0_pilot.py
│   ├── run_training.py
│   ├── run_causal.py
│   ├── run_llc.py
│   ├── run_phase5_eval.py
│   └── reproduce_all.py
├── tests/
│   ├── unit/
│   └── e2e/
└── artifacts/
    ├── preregistration.json
    ├── results/
    ├── failure_cases/
    └── experiment_logs/
```

## Setup

Requires Python 3.11+ and a CUDA GPU with $\ge 8\text{ GB}$ VRAM (e.g., Ampere `bf16`-capable GPU) for 135M–500M pretrained model runs (unit tests and Phase 0 smoke configs also run on CPU).

```bash
pip install -e .
```

Update the `paths:` section in `configs/*.yaml` to point to your local or shared storage directory for datasets, Hugging Face caches, and model checkpoints.

## Running the Pipeline (Phases 0–5)

```bash
# Unit tests
PYTHONPATH=src pytest tests/unit -v

# Phase 0: Controlled toy transformer pilot & preregistration lock
PYTHONPATH=src python scripts/run_phase0_pilot.py --config configs/phase0_pilot.yaml

# Phases 1–2: Pretrained calibration, shared prepared checkpoint & branched GRPO vs. SFT
PYTHONPATH=src python scripts/run_training.py --config configs/pretrained_grpo.yaml
PYTHONPATH=src python scripts/run_training.py --config configs/pretrained_sft.yaml

# Phase 3: Causal circuit analysis (EAP screening + activation/path patching + controls)
PYTHONPATH=src python scripts/run_causal.py --config configs/causal_patching.yaml

# Phase 4: Refined LLC estimation (Expected Regret with EOS & NLL; wrLLC/drLLC/wdrLLC)
PYTHONPATH=src python scripts/run_llc.py --config configs/llc_sgld.yaml

# Phase 5: Alignment evaluation (H2, H1, H3) & deterministic reproduction
PYTHONPATH=src python scripts/run_phase5_eval.py --config configs/phase0_pilot.yaml
PYTHONPATH=src python scripts/reproduce_all.py --config configs/phase0_pilot.yaml
```

## Summary of Results (`Qwen/Qwen2.5-0.5B`, Base-7 3-Digit Addition)

Full tables, provenance, and failure logs are stored in [`artifacts/results/paper_tables.md`](artifacts/results/paper_tables.md), [`artifacts/results/phase5_summary.json`](artifacts/results/phase5_summary.json), and [`artifacts/failure_cases/disagreements_and_failures.json`](artifacts/failure_cases/disagreements_and_failures.json):

- **Training (3 seeds RLVR/GRPO vs. 3 seeds SFT):** Branched from a shared prepared checkpoint (61 saved checkpoints); RLVR base-7 3-digit addition accuracy improved from `48.4%` to `57.8%`.
- **Causal Circuit Analysis:** 32,940 causal records (`reliability_passed=True`); top 6 EAP candidates: `L0.MLP`, `L15.H2`, `L14.MLP`, `L1.MLP`, `L2.MLP`, `L7.MLP`.
- **H1 (Mechanisms):** 32 confirmed strengthening instances, 0 confirmed recruitment, 2,488 unresolved (strictly enforcing ablation-only and undetected-baseline caveats).
- **H2 (Primary Alignment):** Across 1,464 `wdrLLC` records under a compact SGLD budget (`num_chains=2, burnin=8, draws=12`), 97.9% (1,433/1,464) were flagged inconclusive by multi-chain stability/stationarity/$n\beta=0$/$\gamma$-sweep gates; among conclusive NLL signals, precision was `0.667` with recall `0.005` (`F1 = 0.010` vs. shifted-timeline null `F1 = 0.014`, $p = 0.985$), highlighting the variance boundary of short-chain refined LLC on 0.5B models.
- **H3 (Exploratory):** Decoupled from H2 (`status: insufficient_established_cases`, `strengthening=32, recruitment=0`).
