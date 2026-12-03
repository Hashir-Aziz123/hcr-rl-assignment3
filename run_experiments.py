"""Master experiment orchestrator for CS-368 RL Assignment 3.

Supports running the entire assignment pipeline or individual stages cleanly on
Kaggle CPU-only notebooks (including parallel notebook splits via `--configs`):

    python run_experiments.py --stage smoke_test
    python run_experiments.py --stage component_a
    python run_experiments.py --stage component_b --primary-algo auto
    python run_experiments.py --stage eval_and_plot
    python run_experiments.py --stage all
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from src.env_factory import load_experiment_config
from src.evaluate import evaluate_all_runs
from src.failure_analysis import run_failure_analysis
from src.plotting import generate_all_plots
from src import time_budget
from src.seed_utils import build_or_load_seed_pools, ensure_headless_sdl
from src.time_budget import TimeBudgetExhausted
from src.train import train_experiment

COMPONENT_A_CORE = [
    "exp_a1_ppo_baseline",
    "exp_a2_sac_baseline",
]

COMPONENT_A_OPTIONAL = [
    "exp_a3_dqn_discrete",
]

COMPONENT_B_CONFIGS = [
    "exp_b1_m1_obs",
    "exp_b2_m2_reward",
    "exp_b3_m3_curriculum",
    "exp_b4_combined_m1_m2",
    "exp_b5_combined_full",
]


def _load_comp_a_val_score(output_root: Path, exp_name: str) -> Optional[float]:
    exp_dir = output_root / "runs" / exp_name
    if not exp_dir.exists():
        return None
    scores = []
    for seed_dir in sorted(exp_dir.glob("seed_*")):
        meta_file = seed_dir / "train_meta.json"
        if meta_file.exists():
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
            scores.append(float(meta["best_val_score"]))
    return float(np.mean(scores)) if scores else None


def resolve_primary_algorithm(
    configs_dir: Path,
    output_root: Path,
    primary_algo_arg: str = "auto",
) -> Dict[str, Any]:
    """Determine Component A winner ('ppo' or 'sac') and return its exact algorithm config."""
    info_path = output_root / "primary_algo.json"

    if primary_algo_arg in ("ppo", "sac"):
        chosen_algo = primary_algo_arg
        chosen_exp = "exp_a1_ppo_baseline" if chosen_algo == "ppo" else "exp_a2_sac_baseline"
        reason = f"Explicit user/CLI override (--primary-algo {chosen_algo})."
    else:
        ppo_val = _load_comp_a_val_score(output_root, "exp_a1_ppo_baseline")
        sac_val = _load_comp_a_val_score(output_root, "exp_a2_sac_baseline")
        if ppo_val is None and sac_val is None:
            if info_path.exists():
                saved = json.loads(info_path.read_text(encoding="utf-8"))
                chosen_algo = saved["primary_algo"]
                chosen_exp = saved["primary_baseline_exp"]
                reason = f"Loaded previously selected winner from {info_path}."
            else:
                chosen_algo = "sac"
                chosen_exp = "exp_a2_sac_baseline"
                reason = "Defaulted to SAC (Component A runs not found yet)."
        elif ppo_val is not None and (sac_val is None or ppo_val > sac_val):
            chosen_algo = "ppo"
            chosen_exp = "exp_a1_ppo_baseline"
            reason = f"PPO beat SAC on Component A validation mean score ({ppo_val:.1f} vs {sac_val})."
        else:
            chosen_algo = "sac"
            chosen_exp = "exp_a2_sac_baseline"
            reason = f"SAC beat PPO on Component A validation mean score ({sac_val:.1f} vs {ppo_val})."

    baseline_cfg = load_experiment_config(configs_dir / f"{chosen_exp}.yaml")
    payload = {
        "primary_algo": chosen_algo,
        "primary_baseline_exp": chosen_exp,
        "reason": reason,
        "algorithm_config": baseline_cfg["algorithm"],
    }
    output_root.mkdir(parents=True, exist_ok=True)
    info_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n[run_experiments] Primary Algorithm B0 = {chosen_algo.upper()} ({chosen_exp}) | {reason}\n")
    return payload


def run_smoke_test(
    configs_dir: Path,
    output_root: Path,
    seed_pools_path: Path,
    include_dqn: bool = False,
) -> None:
    """Fast ~2-minute end-to-end verification (wrappers + 8k-step PPO/SAC[/DQN]/Full sanity runs)."""
    from verify_wrappers import verify_all

    verify_all(configs_dir=configs_dir, seed_pools_path=seed_pools_path, benchmark_steps=8000)
    smoke_root = output_root / "_smoke_test"
    smoke_exps = ["exp_a1_ppo_baseline", "exp_a2_sac_baseline"]
    if include_dqn:
        smoke_exps.append("exp_a3_dqn_discrete")
    smoke_exps.append("exp_b5_combined_full")
    print(f"\n[smoke_test] Running 8,000-step end-to-end sanity check on {smoke_exps}...")
    for exp_name in smoke_exps:
        train_experiment(
            config_path=configs_dir / f"{exp_name}.yaml",
            output_root=smoke_root,
            seed_pools_path=seed_pools_path,
            seeds=[101],
            timesteps_override=8000,
            skip_if_done=False,
        )
    print(f"[smoke_test] End-to-end training & validation callbacks verified cleanly in {smoke_root}!")
    run_resume_selftest(configs_dir, smoke_root, seed_pools_path)


def run_resume_selftest(configs_dir: Path, smoke_root: Path, seed_pools_path: Path) -> None:
    """Pause a short SAC run via the time budget, then resume it and check it completes."""
    import shutil

    from src.train import train_single_seed

    seed_pools = build_or_load_seed_pools(seed_pools_path)
    cfg = load_experiment_config(configs_dir / "exp_a2_sac_baseline.yaml")
    cfg["experiment_name"] = "resume_selftest"
    cfg["training"]["total_timesteps"] = 10000
    cfg["training"]["eval_freq"] = 2000
    cfg["algorithm"]["params"]["learning_starts"] = 500
    run_dir = smoke_root / "runs" / "resume_selftest" / "seed_101"
    shutil.rmtree(run_dir, ignore_errors=True)

    print("\n[resume_selftest] Phase 1: train with a 45 s budget (should pause mid-run)...")
    time_budget.set_deadline(time.time() + 45)
    try:
        train_single_seed(cfg=cfg, seed=101, output_root=smoke_root, seed_pools=seed_pools)
        raise AssertionError("expected the run to pause at the deadline, but it finished")
    except TimeBudgetExhausted as exc:
        print(f"[resume_selftest] paused as expected: {exc}")
    finally:
        time_budget.set_deadline(None)
    state = json.loads((run_dir / "ckpt" / "state.json").read_text(encoding="utf-8"))
    paused_at = int(state["num_timesteps"])
    assert 0 < paused_at < 10000 and state["replay_buffer_file"], state
    assert not (run_dir / "done.flag").exists()

    print(f"[resume_selftest] Phase 2: resume from step {paused_at:,} without a deadline...")
    meta = train_single_seed(cfg=cfg, seed=101, output_root=smoke_root, seed_pools=seed_pools)
    assert (run_dir / "done.flag").exists() and not (run_dir / "ckpt").exists()
    assert meta["resume_count"] == 1 and meta["resumed_from_steps"] == [paused_at], meta
    import pandas as pd

    steps = pd.read_csv(run_dir / "eval_history.csv")["timesteps"].tolist()
    assert steps == sorted(set(steps)) and steps[0] == 0 and steps[-1] == 10000, steps
    print(f"[resume_selftest] PASSED: paused at {paused_at:,}, resumed to 10,000; learning curve {steps}")


def collect_progress(
    configs_dir: Path, output_root: Path, include_dqn: bool, seeds: Optional[List[int]] = None
) -> List[Dict[str, Any]]:
    """Per (experiment, seed): 'done', 'paused @ N steps', or 'not started'."""
    exp_names = list(COMPONENT_A_CORE) + list(COMPONENT_B_CONFIGS)
    if include_dqn or (output_root / "runs" / COMPONENT_A_OPTIONAL[0]).exists():
        exp_names[2:2] = list(COMPONENT_A_OPTIONAL)
    rows = []
    for exp_name in exp_names:
        cfg = load_experiment_config(configs_dir / f"{exp_name}.yaml")
        for s in seeds or [int(x) for x in cfg["training"]["seeds"]]:
            run_dir = output_root / "runs" / exp_name / f"seed_{s}"
            state_path = run_dir / "ckpt" / "state.json"
            if (run_dir / "done.flag").exists():
                status = "done"
            elif state_path.exists():
                steps = json.loads(state_path.read_text(encoding="utf-8"))["num_timesteps"]
                status = f"paused @ {steps:,} steps"
            else:
                status = "not started"
            rows.append({"experiment": exp_name, "seed": int(s), "status": status})
    return rows


def write_run_status(
    output_root: Path, status: str, message: str, stage: str, progress: List[Dict[str, Any]]
) -> None:
    n_done = sum(r["status"] == "done" for r in progress)
    tables_ready = (output_root / "tables" / "eval_summary.csv").exists()
    payload = {
        "status": status,
        "stage": stage,
        "message": message,
        "training_runs_done": f"{n_done}/{len(progress)}",
        "eval_tables_ready": tables_ready,
        "progress": progress,
    }
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "RUN_STATUS.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\n" + "=" * 78)
    print(f"RUN STATUS: {status.upper()}  |  training runs done: {n_done}/{len(progress)}")
    print(f"  {message}")
    print("-" * 78)
    for r in progress:
        print(f"  {r['experiment']:<26} seed={r['seed']:<4} {r['status']}")
    print("=" * 78 + "\n")


def main() -> None:
    ensure_headless_sdl()
    code_root = str(Path(__file__).resolve().parent)
    py_path = os.environ.get("PYTHONPATH", "")
    if code_root not in py_path.split(os.pathsep):
        os.environ["PYTHONPATH"] = f"{code_root}{os.pathsep}{py_path}" if py_path else code_root
    parser = argparse.ArgumentParser(description="Run CS-368 RL Assignment 3 experiment suite.")
    parser.add_argument(
        "--stage",
        choices=["smoke_test", "component_a", "component_b", "eval_and_plot", "all"],
        required=True,
    )
    parser.add_argument("--configs-dir", type=str, default="configs")
    parser.add_argument("--output-dir", type=str, default="outputs")
    parser.add_argument("--seed-pools", type=str, default="configs/seed_pools.json")
    parser.add_argument("--primary-algo", choices=["auto", "ppo", "sac"], default="auto")
    parser.add_argument(
        "--include-dqn",
        action="store_true",
        help="Also run optional 3rd Component A comparator (DQN on discrete_3).",
    )
    parser.add_argument(
        "--configs",
        nargs="*",
        default=None,
        help="Optional subset of experiment names (useful for parallel Kaggle CPU commits).",
    )
    parser.add_argument("--seeds", type=int, nargs="*", default=None, help="Override training seeds.")
    parser.add_argument("--timesteps", type=int, default=None, help="Override total_timesteps.")
    parser.add_argument("--force", action="store_true", help="Re-run completed seeds.")
    parser.add_argument("--no-repo-ref", action="store_true", help="Skip external repo PPO benchmark.")
    parser.add_argument(
        "--deadline-epoch",
        type=float,
        default=None,
        help="Absolute UNIX time at which to pause cleanly (checkpoint + exit 0) so the "
        "notebook can save outputs before the platform's hard runtime limit.",
    )
    args = parser.parse_args()

    configs_dir = Path(args.configs_dir)
    output_root = Path(args.output_dir)
    seed_pools_path = Path(args.seed_pools)
    time_budget.set_deadline(args.deadline_epoch)
    print(f"[run_experiments] Stage={args.stage} | time budget: {time_budget.describe_remaining()}")

    # Always ensure safe seed pools exist up front
    build_or_load_seed_pools(seed_pools_path)

    if args.stage == "smoke_test":
        run_smoke_test(configs_dir, output_root, seed_pools_path, include_dqn=args.include_dqn)
        return

    try:
        run_stages(args, configs_dir, output_root, seed_pools_path)
    except TimeBudgetExhausted as exc:
        progress = collect_progress(configs_dir, output_root, args.include_dqn, args.seeds)
        write_run_status(
            output_root,
            status="paused",
            message=f"{exc} Re-run the notebook with this version's output attached as input "
            "to continue from here.",
            stage=args.stage,
            progress=progress,
        )
        return

    progress = collect_progress(configs_dir, output_root, args.include_dqn, args.seeds)
    finished_all = args.stage in ("all", "eval_and_plot") and (output_root / "tables" / "eval_summary.csv").exists()
    write_run_status(
        output_root,
        status="complete" if finished_all else "stage_complete",
        message=(
            "All training, held-out evaluation, failure analysis and plots are finished."
            if finished_all
            else f"Stage '{args.stage}' finished."
        ),
        stage=args.stage,
        progress=progress,
    )


def run_stages(args: argparse.Namespace, configs_dir: Path, output_root: Path, seed_pools_path: Path) -> None:
    """Run the requested stages. Finished seeds are skipped, paused seeds resume from their
    checkpoint, and cached held-out evaluations are reused, so calling this repeatedly across
    Kaggle sessions converges to the full pipeline. Raises TimeBudgetExhausted at the deadline."""
    if args.stage in ("component_a", "all"):
        comp_a_list = list(COMPONENT_A_CORE) + (list(COMPONENT_A_OPTIONAL) if args.include_dqn else [])
        if args.configs:
            comp_a_list = [c for c in comp_a_list if c in set(args.configs)]
        for exp_name in comp_a_list:
            train_experiment(
                config_path=configs_dir / f"{exp_name}.yaml",
                output_root=output_root,
                seed_pools_path=seed_pools_path,
                seeds=args.seeds,
                timesteps_override=args.timesteps,
                skip_if_done=not args.force,
            )
        resolve_primary_algorithm(configs_dir, output_root, primary_algo_arg=args.primary_algo)

    if args.stage in ("component_b", "all"):
        primary_info = resolve_primary_algorithm(
            configs_dir, output_root, primary_algo_arg=args.primary_algo
        )
        comp_b_list = list(COMPONENT_B_CONFIGS)
        if args.configs:
            comp_b_list = [c for c in comp_b_list if c in set(args.configs)]
        for exp_name in comp_b_list:
            train_experiment(
                config_path=configs_dir / f"{exp_name}.yaml",
                output_root=output_root,
                seed_pools_path=seed_pools_path,
                seeds=args.seeds,
                algo_override=primary_info["algorithm_config"],
                timesteps_override=args.timesteps,
                skip_if_done=not args.force,
            )

    if args.stage in ("eval_and_plot", "all"):
        primary_info = resolve_primary_algorithm(
            configs_dir, output_root, primary_algo_arg=args.primary_algo
        )
        evaluate_all_runs(
            output_root=output_root,
            seed_pools_path=seed_pools_path,
            checkpoint="best",
            include_repo_reference=not args.no_repo_ref,
            experiment_filter=args.configs,
        )
        run_failure_analysis(
            output_root=output_root,
            baseline_exp=primary_info["primary_baseline_exp"],
            final_exp=None,
            checkpoint="best",
        )
        generate_all_plots(
            output_root=output_root,
            primary_baseline=primary_info["primary_baseline_exp"],
        )


if __name__ == "__main__":
    main()
