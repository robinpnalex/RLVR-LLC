# How Reinforcement Learning Changes Model Circuits: Testing Refined Local Learning Coefficients

Reproducible experimental pipeline (Phases 0–5) combining causal circuit analysis with refined Local Learning Coefficients (component-refined `wrLLC`, data-refined `drLLC`, and joint `wdrLLC`, using both Expected Regret $R(\theta)$ with EOS termination and NLL) across RLVR (GRPO) vs. SFT checkpoints on verifiable arithmetic tasks.

Evaluates three hypotheses per `research-proposal.pdf`:
- **H2 (Primary)**: Refined LLC changes identify when and where causal roles change (tested against reward, evenly spaced, and shifted-timeline baselines).
- **H1 (Mechanistic Pattern)**: RLVR mainly strengthens or recruits existing arithmetic mechanisms (distinguished via input contrasts, component/path interventions, and related-task roles, with unresolved cases reported separately).
- **H3 (Exploratory)**: Task-specific LLC patterns differ between causally established recruitment and strengthening on separate runs.

## Repository Layout

```text
/home/robinalex/Documents/AAAI/
├── pyproject.toml
├── README.md
├── configs/
│   ├── phase0_pilot.yaml
│   ├── pretrained_grpo.yaml
│   ├── pretrained_sft.yaml
│   ├── causal_patching.yaml
│   └── llc_sgld.yaml
├── src/aaai_rlvr_llc/
│   ├── __init__.py
│   ├── env/          # /mnt/sdb1 path/env guards, VRAM & GPU dtype/sm_86 guards
│   ├── data/         # deterministic algebraic & unfamiliar-base arithmetic + verifier
│   ├── pilot/        # Phase 0 toy transformer, SFT+RLVR pilot & preregistration lock
│   ├── training/     # 135M–500M SFT prep, branched GRPO vs. SFT, checkpoint manager
│   ├── causal/       # attribution patching (EAP), activation/path patching, controls
│   ├── llc/          # localized SGLD (R(theta) w/ EOS & NLL), wrLLC/drLLC/wdrLLC
│   └── eval/         # change-point detector, H2/H1/H3 tests, baselines, paper tables
├── scripts/
│   ├── env_vars.sh
│   ├── remote_setup.sh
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
    └── failure_cases/
```

## Remote Compute, Storage & SSH Rules (`manas@10.68.98.4`)

- Connect explicitly using the dedicated key without touching local SSH configuration:
  ```bash
  ssh -i ~/.ssh/manas manas@10.68.98.4
  ```
  **Never** modify local `~/.ssh/config`.
- Root filesystem `/` on `manas` has only **9.1 GB free** (~99% full, untouched). **All** remote code, conda environments/packages, Hugging Face caches, PyTorch caches, pip caches, temp files, checkpoints, logs, and outputs **must** reside exclusively under `/mnt/sdb1/aaai_rlvr_llc/` (`~/storage/aaai_rlvr_llc/`, **671 GB free**):
  - `/mnt/sdb1/aaai_rlvr_llc/{repo,conda_envs,conda_pkgs,hf_cache,torch_cache,pip_cache,xdg_cache,tmp,checkpoints,logs,outputs}`
  - Provisioned Conda environment: `/mnt/sdb1/aaai_rlvr_llc/conda_envs/rlvr_llc/bin/python` (Python `3.11.18`, env name `rlvr_llc`) with `torch 2.15.0+cu132`, `transformers 5.23.0`, `transformer-lens 4.4.1`, `devinterp 2.0.1`, `bitsandbytes 0.50.2`, `ruptures 1.1.10`, `datasets 5.2.0`, `accelerate 1.16.0`, and `pytest 9.2.0`.

### GPU Scheduling & Precision Policy

| PCI GPU Index | Model | VRAM | Compute Cap | Status under `torch 2.15.0+cu132` | Recommended Precision |
|---|---|---|---|---|---|
| `GPU 1` | NVIDIA RTX 3070 | 8 GB | `sm_86` (8.6) | **Supported** (seen as `cuda:0` with `CUDA_VISIBLE_DEVICES=1`) | `bfloat16` (`auto`) |
| `GPU 0` | NVIDIA GTX 1080 | 8 GB | `sm_61` (6.1) | **UNSUPPORTED** (explicitly rejected by `guards.py`) | N/A — forbidden |
| `GPU 2` | NVIDIA GTX 1080 | 8 GB | `sm_61` (6.1) | **UNSUPPORTED** (explicitly rejected by `guards.py`) | N/A — forbidden |

`scripts/env_vars.sh` always exports `CUDA_DEVICE_ORDER=PCI_BUS_ID` and `CUDA_VISIBLE_DEVICES=1` so all GPU workloads target the RTX 3070 (`sm_86`), while `select_torch_dtype`, `recommend_device`, and `assert_supported_gpu` reject `sm_61` devices and support CPU fallback for local unit tests.

CPU/RAM: 24 CPU cores, 31 GB RAM; `~/miniforge3`, `tmux`, `git`.

## Remote Environment Setup

On `manas@10.68.98.4` inside `/mnt/sdb1/aaai_rlvr_llc/repo`:

```bash
source scripts/env_vars.sh
bash scripts/remote_setup.sh
```

Note: When core packages (`torch`, `transformers`, `transformer_lens`, `devinterp`, `ruptures`) are already pre-installed on `manas`, `scripts/remote_setup.sh` runs `pip install --no-cache-dir --no-deps -e .` to preserve pre-installed CUDA wheels (pass `--with-deps` to override). If `trl` is needed for Milestone M3 and not yet present in the environment, install it separately via `pip install --no-cache-dir --no-deps trl`.

## CLI Workflows (Phases 0–5)

```bash
# Unit tests (local CPU or remote)
pytest tests/unit

# Phase 0: Toy transformer pilot & preregistration lock
python scripts/run_phase0_pilot.py --config configs/phase0_pilot.yaml

# Phases 1–2: Pretrained calibration, SFT prep & branched GRPO vs. SFT
python scripts/run_training.py --config configs/pretrained_grpo.yaml
python scripts/run_training.py --config configs/pretrained_sft.yaml

# Phase 3: Causal circuit analysis (EAP + activation/path patching + controls)
python scripts/run_causal.py --config configs/causal_patching.yaml

# Phase 4: Refined LLC estimation (R(theta) with EOS & NLL; wrLLC/drLLC/wdrLLC)
python scripts/run_llc.py --config configs/llc_sgld.yaml

# Phase 5: Alignment evaluation (H2, H1, H3) & deterministic reproduction
python scripts/run_phase5_eval.py
python scripts/reproduce_all.py
```
