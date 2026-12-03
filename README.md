# CS-368 Reinforcement Learning — Assignment 3 (Hill Climb Racing RL)

Modular, CPU-optimized reinforcement learning codebase for **Hill Climb Racing** (`hill_racing_env/HillRacing-v0`), designed for full reproducibility on **Kaggle Notebooks (CPU-only, no GPU needed)** or any multi-core Linux/macOS/Windows machine.

---

## Repository Structure

```text
code-files/
├── README.md                               # Setup & reproduction instructions
├── requirements.txt                        # Python dependencies
├── run_experiments.py                      # End-to-end & staged CLI experiment runner
├── verify_wrappers.py                      # Gymnasium env_checker + safe-seed & FPS test
├── configs/
│   ├── base_common.yaml                    # Shared env, budget (400k), seeds [101, 202, 303]
│   ├── exp_a1_ppo_baseline.yaml            # Component A: PPO (continuous, normalized)
│   ├── exp_a2_sac_baseline.yaml            # Component A: SAC (continuous, normalized)
│   ├── exp_a3_dqn_discrete.yaml            # Component A (optional): DQN (discrete_3)
│   ├── exp_b1_m1_obs.yaml                  # Single-factor M1: Physics + 8-pt Terrain Lookahead
│   ├── exp_b2_m2_reward.yaml               # Single-factor M2: Progress-Velocity-Stability Reward
│   ├── exp_b3_m3_curriculum.yaml           # Single-factor M3: Probabilistic Terrain Curriculum
│   ├── exp_b4_combined_m1_m2.yaml          # Combined M1 + M2
│   └── exp_b5_combined_full.yaml           # Full Combined M1 + M2 + M3
├── src/
│   ├── seed_utils.py                       # Safe disjoint seed-pool scanner & RNG seeding
│   ├── wrappers.py                         # Bug fixes + M1, M2, M3 Gymnasium wrappers
│   ├── env_factory.py                      # Headless Box2D setup & SubprocVecEnv builder
│   ├── callbacks.py                        # True-task validation EvalCallback & Curriculum hook
│   ├── train.py                            # CPU-only SB3 training loop with auto-resume
│   ├── evaluate.py                         # 100-episode held-out deterministic evaluator
│   ├── failure_analysis.py                 # 4-way failure taxonomy & terrain-profile traces
│   └── plotting.py                         # Publication-quality 300-DPI PNG + PDF plots
└── notebooks/
    └── hill_climb_rl_experiments.ipynb     # Ready-to-run Kaggle CPU orchestration notebook
```

---

## Quick Start on Kaggle (CPU-Only, Recommended)

1. Upload this `code-files/` directory (or zip it as `hcr-assignment3-code.zip`) as a **Kaggle Dataset**.
2. Create a new Kaggle Notebook by importing `notebooks/hill_climb_rl_experiments.ipynb` and attach your Dataset via **Add Input**.
3. Set **Accelerator = None (CPU)** and **Internet = ON**.
4. First set `RUN_STAGE = "smoke_test"` and run (~5 min) to verify `swig`, Box2D, wrappers, disjoint safe seeds, CPU FPS, and pause/resume (`[resume_selftest] PASSED`).
5. Then set `RUN_STAGE = "all"` and click **Save Version → Save & Run All (Commit)**.
6. The full pipeline needs more than Kaggle's 12 h limit, so after `TIME_BUDGET_HOURS` (default 11.25 h) it **pauses itself**: the seed in progress is checkpointed (model + replay buffer + learning curve), `outputs/RUN_STATUS.json` reports `paused`, and the notebook finishes normally so Kaggle keeps every output file.
7. To continue, attach the latest version's output (**Add Input → Notebook Output Files**) and commit again. `PREVIOUS_OUTPUT_DIR = "auto"` merges it in: finished seeds are skipped, the paused seed resumes from its checkpoint, and finished held-out evaluations are reused (cached per model in `runs/<exp>/seed_<n>/test_eval_best_model.csv`).
8. Repeat until the last cell prints `RUN STATUS: COMPLETE`, then download `/kaggle/working/outputs/results_bundle.zip`.

> Resumed runs are not bit-identical to an uninterrupted run (the resumed segment draws a fresh terrain sequence and torch RNG state). `train_meta.json` records `resume_count` and `resumed_from_steps` for every seed so this can be disclosed in the report.

---

## Local / CLI Reproduction Commands

### 1. Install Prerequisites
```bash
sudo apt-get update && sudo apt-get install -y swig
pip install -r requirements.txt
export SDL_VIDEODRIVER=dummy
export SDL_AUDIODRIVER=dummy
```

### 2. Verify Wrappers & Build Safe Disjoint Seed Pools
```bash
python verify_wrappers.py --configs-dir configs --seed-pools configs/seed_pools.json
```

### 3. Run Experiments
```bash
# Full end-to-end pipeline (Component A -> Auto-select B0 -> Component B -> 100-ep Eval -> Plots)
python run_experiments.py --stage all --output-dir outputs

# Or run stage-by-stage:
python run_experiments.py --stage component_a --include-dqn --output-dir outputs
python run_experiments.py --stage component_b --primary-algo auto --output-dir outputs
python run_experiments.py --stage eval_and_plot --output-dir outputs

# Or run a single experiment config:
python -m src.train --config configs/exp_a2_sac_baseline.yaml --output-dir outputs
```

### 4. Reproducibility & Evaluation Guarantees
* **Strict Seed Disjointness (`configs/seed_pools.json`):** Training (`[0, 19999]`), Validation (`[20000, 29999]`, 20 seeds), and Held-Out Test (`[50000, 59999]`, 100 seeds) are guaranteed disjoint and pre-verified against `HillRacingEnv`'s `groundTooSteep()` infinite-loop bug.
* **Exact Config Snapshots:** Every trained seed writes its fully resolved `run_config_snapshot.yaml` alongside `best_model.zip`, `final_model.zip`, `eval_history.csv`, and `train_meta.json`.
* **Auto-Resume:** Re-running any stage skips completed runs with `done.flag` unless `--force` is passed.
