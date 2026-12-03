"""100-episode deterministic held-out evaluator for CS-368 Assignment 3.

Evaluates every trained (config, seed) checkpoint deterministically on the exact
100 unseen terrain seeds in `seed_pools["test_hard"]`, plus optionally evaluates
the repository's pre-trained 1M-step PPO baseline as an external reference.

Outputs:
    - <output_root>/tables/episode_records.csv   (1 row per episode = 300/config)
    - <output_root>/tables/per_seed_summary.csv  (1 row per trained seed)
    - <output_root>/tables/eval_summary.csv      (across-seed mean, std, 95% CI)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
import yaml
from stable_baselines3 import DQN, PPO, SAC

from . import time_budget
from .env_factory import make_hill_racing_env
from .seed_utils import build_or_load_seed_pools, ensure_headless_sdl

ALGO_CLASSES = {
    "ppo": PPO,
    "sac": SAC,
    "dqn": DQN,
}


def _fingerprint(model_zip: Optional[Path], test_seeds: Sequence[int]) -> str:
    """Identify (exact model file, exact test seed list) so cached results are never stale."""
    h = hashlib.sha1()
    if model_zip is not None:
        h.update(model_zip.read_bytes())
    h.update(json.dumps([int(s) for s in test_seeds]).encode("utf-8"))
    return h.hexdigest()


def _cached_or_evaluate(
    cache_csv: Path,
    fingerprint: str,
    run_eval: Callable[[], List[Dict[str, Any]]],
) -> List[Dict[str, Any]]:
    """Reuse `<cache_csv>` when its fingerprint matches, else evaluate and cache the records.

    Per-model caching lets the (multi-hour) held-out evaluation resume across Kaggle sessions.
    """
    meta_path = cache_csv.with_suffix(".json")
    if cache_csv.exists() and meta_path.exists():
        try:
            if json.loads(meta_path.read_text(encoding="utf-8")).get("fingerprint") == fingerprint:
                print(f"             (cached: {cache_csv.name})")
                return pd.read_csv(cache_csv).to_dict("records")
        except Exception:
            pass
    records = run_eval()
    if records:
        cache_csv.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(records).to_csv(cache_csv, index=False)
        meta_path.write_text(json.dumps({"fingerprint": fingerprint}), encoding="utf-8")
    return records


def _t_critical_95(n: int) -> float:
    """Two-sided 95% Student-t critical value for small sample sizes."""
    table = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 10: 2.262}
    if n <= 1:
        return 0.0
    return table.get(n, 1.96)


def evaluate_model_on_seeds(
    model: Any,
    cfg: Dict[str, Any],
    test_seeds: Sequence[int],
    experiment_name: str,
    train_seed: int,
    algo_name: str,
) -> List[Dict[str, Any]]:
    """Run deterministic evaluation of `model` over every seed in `test_seeds`."""
    ensure_headless_sdl()
    env = make_hill_racing_env(cfg=cfg, mode="test", record_trace=False)
    records: List[Dict[str, Any]] = []
    try:
        for ep_idx, t_seed in enumerate(test_seeds):
            time_budget.check(f"held-out evaluation of {experiment_name} seed={train_seed}")
            obs, _ = env.reset(seed=int(t_seed))
            done = False
            ep_summary = None
            while not done:
                action, _ = model.predict(obs, deterministic=True)
                obs, _reward, terminated, truncated, info = env.step(action)
                done = bool(terminated or truncated)
                if done:
                    ep_summary = dict(info["episode_summary"])

            assert ep_summary is not None
            ep_summary["experiment_name"] = experiment_name
            ep_summary["algorithm"] = algo_name
            ep_summary["train_seed"] = int(train_seed)
            ep_summary["episode_idx"] = int(ep_idx)
            records.append(ep_summary)
    finally:
        env.close()
    return records


def evaluate_repo_reference_baseline(
    test_seeds: Sequence[int],
    max_episode_steps: int = 8000,
    max_steps_stuck: int = 1200,
) -> List[Dict[str, Any]]:
    """Evaluate the repo's pre-trained 1M-step continuous PPO model as an external benchmark.

    Note: The pre-trained checkpoint uses unnormalized Box[-13, 13] actions and raw Dict obs,
    so `normalize_continuous_action` is explicitly set to False here.
    """
    ensure_headless_sdl()
    import hill_racing_env

    model_path = (
        Path(hill_racing_env.__file__).parent
        / "envs"
        / "baseline_models"
        / "ppo_cont_wheel_speed_aggressive_1000_0.zip"
    )
    if not model_path.exists():
        print(f"[evaluate] External repo baseline not found at {model_path}; skipping.")
        return []

    ref_cfg: Dict[str, Any] = {
        "experiment_name": "ref_repo_ppo_1m",
        "env": {
            "action_space": "continuous",
            "reward_function": "wheel_speed",
            "reward_type": "aggressive",
            "max_steps": max_steps_stuck,
            "max_episode_steps": max_episode_steps,
            "original_noise": False,
            "normalize_continuous_action": False,
        },
        "modifications": {
            "m1_obs_terrain": {"enabled": False},
            "m2_shaped_reward": {"enabled": False},
            "m3_curriculum": {"enabled": False},
        },
    }
    print(f"[evaluate] Evaluating external 1M-step repo benchmark on {len(test_seeds)} held-out seeds...")
    try:
        model = PPO.load(
            str(model_path),
            device="cpu",
            custom_objects={"learning_rate": 0.0, "lr_schedule": lambda _: 0.0, "clip_range": lambda _: 0.2},
        )
    except Exception as exc:
        print(f"[evaluate] Warning: could not load pre-trained repo baseline ({exc}); skipping.")
        return []
    return evaluate_model_on_seeds(
        model=model,
        cfg=ref_cfg,
        test_seeds=test_seeds,
        experiment_name="ref_repo_ppo_1m",
        train_seed=0,
        algo_name="ppo_ref_1m",
    )


def summarize_records(episodes_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute per-seed means and across-seed (mean, std, 95% CI) summary tables."""
    metric_cols = [
        "score",
        "episode_length",
        "speed",
        "success",
        "flip",
        "stuck",
        "timeout",
        "max_abs_tilt_deg",
        "airtime_ratio",
    ]
    per_seed = (
        episodes_df.groupby(["experiment_name", "algorithm", "train_seed"], sort=False)[metric_cols]
        .mean()
        .reset_index()
    )

    summary_rows: List[Dict[str, Any]] = []
    for (exp_name, algo_name), grp in per_seed.groupby(["experiment_name", "algorithm"], sort=False):
        n_seeds = len(grp)
        t_crit = _t_critical_95(n_seeds)
        row: Dict[str, Any] = {
            "experiment_name": exp_name,
            "algorithm": algo_name,
            "n_seeds": int(n_seeds),
            "n_episodes_total": int(len(episodes_df[episodes_df["experiment_name"] == exp_name])),
        }
        for col in metric_cols:
            vals = grp[col].to_numpy(dtype=np.float64)
            mean_val = float(np.mean(vals))
            std_val = float(np.std(vals, ddof=1)) if n_seeds > 1 else 0.0
            ci95 = float(t_crit * std_val / math.sqrt(n_seeds)) if n_seeds > 1 else 0.0
            row[f"{col}_mean"] = mean_val
            row[f"{col}_std"] = std_val
            row[f"{col}_ci95"] = ci95
        summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows)
    return per_seed, summary_df


def evaluate_all_runs(
    output_root: str | Path,
    seed_pools_path: str | Path,
    checkpoint: str = "best",
    include_repo_reference: bool = True,
    experiment_filter: Optional[Sequence[str]] = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Evaluate all completed runs under `<output_root>/runs/` on the 100 held-out test seeds."""
    ensure_headless_sdl()
    root = Path(output_root)
    runs_dir = root / "runs"
    tables_dir = root / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    seed_pools = build_or_load_seed_pools(seed_pools_path)
    test_seeds = seed_pools["test_hard"]
    print(f"[evaluate] Running deterministic held-out evaluation on {len(test_seeds)} unseen seeds...")

    all_records: List[Dict[str, Any]] = []
    exp_dirs = sorted([d for d in runs_dir.iterdir() if d.is_dir()]) if runs_dir.exists() else []
    if experiment_filter:
        allowed = set(experiment_filter)
        exp_dirs = [d for d in exp_dirs if d.name in allowed]

    for exp_dir in exp_dirs:
        seed_dirs = sorted([d for d in exp_dir.iterdir() if d.is_dir() and d.name.startswith("seed_")])
        for seed_dir in seed_dirs:
            snap_path = seed_dir / "run_config_snapshot.yaml"
            if not snap_path.exists():
                continue
            if not (seed_dir / "done.flag").exists():
                print(f"[evaluate] Skipping {exp_dir.name}/{seed_dir.name}: training not finished.")
                continue
            with snap_path.open("r", encoding="utf-8") as f:
                cfg = yaml.safe_load(f)

            algo_name = str(cfg["algorithm"]["name"]).lower()
            algo_cls = ALGO_CLASSES[algo_name]
            train_seed = int(cfg.get("resolved_seed", int(seed_dir.name.replace("seed_", ""))))

            model_zip = seed_dir / (
                "best_model.zip" if checkpoint == "best" else "final_model.zip"
            )
            if not model_zip.exists():
                model_zip = seed_dir / "final_model.zip"
            if not model_zip.exists():
                print(f"[evaluate] Skipping {exp_dir.name}/{seed_dir.name}: no saved checkpoint.")
                continue

            print(f"[evaluate] -> {exp_dir.name} | seed={train_seed} | {model_zip.name}")

            def _run(model_zip=model_zip, algo_cls=algo_cls, cfg=cfg, exp_name=exp_dir.name,
                     train_seed=train_seed, algo_name=algo_name) -> List[Dict[str, Any]]:
                model = algo_cls.load(str(model_zip), device="cpu")
                return evaluate_model_on_seeds(
                    model=model,
                    cfg=cfg,
                    test_seeds=test_seeds,
                    experiment_name=exp_name,
                    train_seed=train_seed,
                    algo_name=algo_name,
                )

            recs = _cached_or_evaluate(
                cache_csv=seed_dir / f"test_eval_{model_zip.stem}.csv",
                fingerprint=_fingerprint(model_zip, test_seeds),
                run_eval=_run,
            )
            mean_sc = float(np.mean([r["score"] for r in recs]))
            succ = float(np.mean([r["success"] for r in recs])) * 100.0
            spd = float(np.mean([r["speed"] for r in recs]))
            print(
                f"             Mean Score={mean_sc:6.1f} | Speed={spd:.3f} | "
                f"Success={succ:5.1f}% | Flip={np.mean([r['flip'] for r in recs])*100:5.1f}%"
            )
            all_records.extend(recs)

    if include_repo_reference:
        all_records.extend(
            _cached_or_evaluate(
                cache_csv=tables_dir / "cache_ref_repo_ppo_1m.csv",
                fingerprint=_fingerprint(None, test_seeds),
                run_eval=lambda: evaluate_repo_reference_baseline(test_seeds=test_seeds),
            )
        )

    if not all_records:
        raise RuntimeError(f"No completed runs found under {runs_dir} to evaluate.")

    episodes_df = pd.DataFrame(all_records)
    per_seed_df, summary_df = summarize_records(episodes_df)

    episodes_df.to_csv(tables_dir / "episode_records.csv", index=False)
    per_seed_df.to_csv(tables_dir / "per_seed_summary.csv", index=False)
    summary_df.to_csv(tables_dir / "eval_summary.csv", index=False)

    print_formatted_summary_table(summary_df)
    return episodes_df, per_seed_df, summary_df


def print_formatted_summary_table(summary_df: pd.DataFrame) -> None:
    """Print clean console table suitable for report console screenshots."""
    print("\n" + "=" * 106)
    print("HELD-OUT TEST EVALUATION SUMMARY (100 UNSEEN TERRAIN SEEDS PER AGENT, DETERMINISTIC POLICY)")
    print("=" * 106)
    header = (
        f"{'Experiment':<26} {'Algo':<10} {'Seeds':>5} "
        f"{'Score (0-1000)':>16} {'Ep Len':>14} {'Speed':>13} {'Succ %':>11} {'Flip %':>11}"
    )
    print(header)
    print("-" * 106)
    for _, r in summary_df.iterrows():
        print(
            f"{str(r['experiment_name']):<26} {str(r['algorithm']):<10} {int(r['n_seeds']):>5d} "
            f"{r['score_mean']:6.1f} +/- {r['score_std']:5.1f} "
            f"{r['episode_length_mean']:6.0f} +/- {r['episode_length_std']:4.0f} "
            f"{r['speed_mean']:.3f} +/- {r['speed_std']:.3f} "
            f"{r['success_mean']*100:5.1f}+/-{r['success_std']*100:4.1f} "
            f"{r['flip_mean']*100:5.1f}+/-{r['flip_std']*100:4.1f}"
        )
    print("=" * 106 + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate all trained agents on 100 unseen seeds.")
    parser.add_argument("--output-dir", type=str, default="outputs")
    parser.add_argument("--seed-pools", type=str, default="configs/seed_pools.json")
    parser.add_argument("--checkpoint", choices=["best", "final"], default="best")
    parser.add_argument("--no-repo-ref", action="store_true")
    parser.add_argument("--experiments", nargs="*", default=None)
    args = parser.parse_args()

    evaluate_all_runs(
        output_root=args.output_dir,
        seed_pools_path=args.seed_pools,
        checkpoint=args.checkpoint,
        include_repo_reference=not args.no_repo_ref,
        experiment_filter=args.experiments,
    )


if __name__ == "__main__":
    main()
