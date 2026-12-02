"""CPU-optimized Stable-Baselines3 training pipeline for CS-368 Assignment 3.

Supports PPO, SAC, and DQN with:
    - Strict CPU execution (`device="cpu"`) optimized for Kaggle 4-vCPU notebooks.
    - Identical MLP backbone capacity ([128, 128]) whether obs is Dict (MultiInputPolicy)
      or engineered flat Box (MlpPolicy).
    - Idempotent checkpoint-and-resume via `done.flag` so interrupted runs never lose progress.
    - Automatic saving of exact `run_config_snapshot.yaml` for every reported run.
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import gymnasium as gym
import yaml
from stable_baselines3 import DQN, PPO, SAC
from stable_baselines3.common.callbacks import CallbackList

from .callbacks import CurriculumProgressCallback, TrueTaskEvalCallback
from .env_factory import load_experiment_config, make_train_vec_env
from .seed_utils import build_or_load_seed_pools, ensure_headless_sdl, set_global_seeds

ALGO_REGISTRY = {
    "ppo": PPO,
    "sac": SAC,
    "dqn": DQN,
}


def resolve_policy_type(obs_space: gym.Space) -> str:
    """Choose MultiInputPolicy for Dict observations and MlpPolicy for flat Box vectors."""
    return "MultiInputPolicy" if isinstance(obs_space, gym.spaces.Dict) else "MlpPolicy"


def build_sb3_model(
    cfg: Dict[str, Any],
    vec_env: Any,
    seed: int,
) -> Any:
    """Instantiate PPO, SAC, or DQN with CPU-optimized hyperparameters from config."""
    algo_name = str(cfg["algorithm"]["name"]).lower()
    if algo_name not in ALGO_REGISTRY:
        raise ValueError(f"Unsupported algorithm '{algo_name}'. Choose from {list(ALGO_REGISTRY)}.")

    algo_cls = ALGO_REGISTRY[algo_name]
    algo_params = dict(cfg["algorithm"].get("params", {}))
    policy_type = resolve_policy_type(vec_env.observation_space)
    net_arch = list(cfg["algorithm"].get("net_arch", [128, 128]))

    if algo_name == "ppo":
        policy_kwargs = {"net_arch": {"pi": net_arch, "vf": net_arch}}
    else:
        policy_kwargs = {"net_arch": net_arch}

    # Allow YAML override for train_freq represented as list [1, "step"] -> tuple
    if "train_freq" in algo_params and isinstance(algo_params["train_freq"], list):
        algo_params["train_freq"] = (int(algo_params["train_freq"][0]), str(algo_params["train_freq"][1]))

    device = str(cfg["training"].get("device", "cpu"))
    return algo_cls(
        policy=policy_type,
        env=vec_env,
        seed=seed,
        device=device,
        policy_kwargs=policy_kwargs,
        verbose=0,
        **algo_params,
    )


def train_single_seed(
    cfg: Dict[str, Any],
    seed: int,
    output_root: str | Path,
    seed_pools: Dict[str, List[int]],
    skip_if_done: bool = True,
) -> Dict[str, Any]:
    """Train one (config, seed) pair and persist models, config snapshot, and learning curve."""
    ensure_headless_sdl()
    exp_name = str(cfg["experiment_name"])
    run_dir = Path(output_root) / "runs" / exp_name / f"seed_{seed}"
    done_flag = run_dir / "done.flag"
    meta_path = run_dir / "train_meta.json"

    if skip_if_done and done_flag.exists() and meta_path.exists():
        print(f"[train] SKIP (already complete): {exp_name} | seed={seed}")
        with meta_path.open("r", encoding="utf-8") as f:
            return json.load(f)

    run_dir.mkdir(parents=True, exist_ok=True)
    set_global_seeds(seed)

    total_timesteps = int(cfg["training"]["total_timesteps"])
    eval_freq = int(cfg["training"].get("eval_freq", 20000))
    algo_name = str(cfg["algorithm"]["name"]).lower()

    # Snapshot exact resolved configuration for reproducibility deliverable
    snapshot = dict(cfg)
    snapshot["resolved_seed"] = int(seed)
    with (run_dir / "run_config_snapshot.yaml").open("w", encoding="utf-8") as f:
        yaml.safe_dump(snapshot, f, sort_keys=False)

    print("=" * 78)
    print(
        f"[train] START: {exp_name} | algo={algo_name.upper()} | seed={seed} | "
        f"budget={total_timesteps:,} steps | device={cfg['training'].get('device', 'cpu')}"
    )
    print("=" * 78)

    t0 = time.time()
    vec_env = make_train_vec_env(cfg=cfg, seed_pools=seed_pools, run_seed=seed)
    try:
        model = build_sb3_model(cfg=cfg, vec_env=vec_env, seed=seed)

        callbacks = [
            TrueTaskEvalCallback(
                cfg=cfg,
                val_seeds=seed_pools["val_hard"],
                run_dir=run_dir,
                eval_freq=eval_freq,
                verbose=1,
            )
        ]
        if bool(cfg.get("modifications", {}).get("m3_curriculum", {}).get("enabled", False)):
            callbacks.append(
                CurriculumProgressCallback(
                    total_timesteps=total_timesteps,
                    update_every_steps=2000,
                    verbose=0,
                )
            )

        model.learn(
            total_timesteps=total_timesteps,
            callback=CallbackList(callbacks),
            progress_bar=False,
        )
        model.save(str(run_dir / "final_model"))
        elapsed = time.time() - t0
        eval_cb: TrueTaskEvalCallback = callbacks[0]  # type: ignore[assignment]
        final_val = eval_cb.history[-1] if eval_cb.history else {}

        meta = {
            "experiment_name": exp_name,
            "algorithm": algo_name,
            "seed": int(seed),
            "total_timesteps": total_timesteps,
            "elapsed_sec": round(elapsed, 2),
            "fps": round(total_timesteps / max(elapsed, 1e-6), 1),
            "best_val_score": float(eval_cb.best_mean_score),
            "final_val_score": float(final_val.get("mean_score", 0.0)),
            "final_val_speed": float(final_val.get("mean_speed", 0.0)),
            "final_val_success_rate": float(final_val.get("success_rate", 0.0)),
            "run_dir": str(run_dir),
        }
        with meta_path.open("w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
        done_flag.write_text("ok\n", encoding="utf-8")

        print(
            f"[train] DONE: {exp_name} | seed={seed} | {elapsed/60:.2f} min "
            f"({meta['fps']:.0f} steps/s) | Best Val Score={meta['best_val_score']:.1f}\n"
        )
        return meta
    finally:
        vec_env.close()


def train_experiment(
    config_path: str | Path,
    output_root: str | Path,
    seed_pools_path: str | Path,
    seeds: Optional[List[int]] = None,
    algo_override: Optional[Dict[str, Any]] = None,
    timesteps_override: Optional[int] = None,
    skip_if_done: bool = True,
) -> List[Dict[str, Any]]:
    """Train all configured seeds for a single experiment YAML file."""
    cfg = load_experiment_config(config_path)
    if algo_override is not None:
        cfg["algorithm"] = copy.deepcopy(algo_override)
    if timesteps_override is not None:
        cfg["training"]["total_timesteps"] = int(timesteps_override)

    seed_pools = build_or_load_seed_pools(seed_pools_path)
    run_seeds = seeds if seeds is not None else [int(s) for s in cfg["training"]["seeds"]]

    results = []
    for s in run_seeds:
        meta = train_single_seed(
            cfg=cfg,
            seed=s,
            output_root=output_root,
            seed_pools=seed_pools,
            skip_if_done=skip_if_done,
        )
        results.append(meta)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a Hill Climb Racing RL experiment.")
    parser.add_argument("--config", type=str, required=True, help="Path to experiment YAML config.")
    parser.add_argument("--output-dir", type=str, default="outputs", help="Root output directory.")
    parser.add_argument(
        "--seed-pools",
        type=str,
        default="configs/seed_pools.json",
        help="Path to safe disjoint seed pools JSON.",
    )
    parser.add_argument("--seeds", type=int, nargs="*", default=None, help="Override seed list.")
    parser.add_argument("--timesteps", type=int, default=None, help="Override total_timesteps.")
    parser.add_argument("--force", action="store_true", help="Re-run even if done.flag exists.")
    args = parser.parse_args()

    train_experiment(
        config_path=args.config,
        output_root=args.output_dir,
        seed_pools_path=args.seed_pools,
        seeds=args.seeds,
        timesteps_override=args.timesteps,
        skip_if_done=not args.force,
    )


if __name__ == "__main__":
    main()
