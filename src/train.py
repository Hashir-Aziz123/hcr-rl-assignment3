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
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional

import gymnasium as gym
import yaml
from stable_baselines3 import DQN, PPO, SAC
from stable_baselines3.common.callbacks import CallbackList

from . import time_budget
from .callbacks import CurriculumProgressCallback, TimeBudgetCheckpointCallback, TrueTaskEvalCallback
from .env_factory import load_experiment_config, make_train_vec_env
from .seed_utils import build_or_load_seed_pools, ensure_headless_sdl, set_global_seeds
from .time_budget import TimeBudgetExhausted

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


def load_resume_state(ckpt_dir: Path) -> Optional[Dict[str, Any]]:
    """Return the checkpoint state of a paused run, or None if there is no usable checkpoint."""
    state_path = ckpt_dir / "state.json"
    if not state_path.exists():
        return None
    try:
        state = json.loads(state_path.read_text(encoding="utf-8"))
    except Exception as exc:
        print(f"[train] Ignoring unreadable checkpoint {state_path} ({exc}); starting fresh.")
        return None
    files = [state.get("model_file"), state.get("replay_buffer_file")]
    missing = [f for f in files if f and not (ckpt_dir / f).exists()]
    if missing:
        print(f"[train] Checkpoint {ckpt_dir} is missing {missing}; starting fresh.")
        return None
    return state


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

    if time_budget.expired():
        raise TimeBudgetExhausted(f"Time budget reached before starting {exp_name} seed={seed}.")

    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = run_dir / "ckpt"
    resume_state = load_resume_state(ckpt_dir)

    total_timesteps = int(cfg["training"]["total_timesteps"])
    eval_freq = int(cfg["training"].get("eval_freq", 20000))
    algo_name = str(cfg["algorithm"]["name"]).lower()

    # Snapshot exact resolved configuration for reproducibility deliverable
    snapshot = dict(cfg)
    snapshot["resolved_seed"] = int(seed)
    with (run_dir / "run_config_snapshot.yaml").open("w", encoding="utf-8") as f:
        yaml.safe_dump(snapshot, f, sort_keys=False)

    resume_count = int(resume_state.get("resume_count", 0)) + 1 if resume_state else 0
    resumed_from = list(resume_state.get("resumed_from_steps", [])) if resume_state else []
    if resume_state:
        resumed_from.append(int(resume_state["num_timesteps"]))

    print("=" * 78)
    print(
        f"[train] {'RESUME' if resume_state else 'START'}: {exp_name} | algo={algo_name.upper()} | "
        f"seed={seed} | budget={total_timesteps:,} steps"
        + (f" | from step {resume_state['num_timesteps']:,}" if resume_state else "")
        + f" | device={cfg['training'].get('device', 'cpu')} | {time_budget.describe_remaining()}"
    )
    print("=" * 78)

    # A resumed segment uses a shifted seed so the training workers draw a fresh terrain
    # sequence instead of replaying the exact terrains seen at the start of the run.
    segment_seed = int(seed) + 7919 * resume_count
    set_global_seeds(segment_seed)

    vec_env = make_train_vec_env(cfg=cfg, seed_pools=seed_pools, run_seed=seed)
    try:
        eval_cb = TrueTaskEvalCallback(
            cfg=cfg,
            val_seeds=seed_pools["val_hard"],
            run_dir=run_dir,
            eval_freq=eval_freq,
            verbose=1,
        )
        if resume_state:
            algo_cls = ALGO_REGISTRY[algo_name]
            model = algo_cls.load(
                str(ckpt_dir / resume_state["model_file"]),
                env=vec_env,
                device=str(cfg["training"].get("device", "cpu")),
            )
            if resume_state.get("replay_buffer_file"):
                model.load_replay_buffer(str(ckpt_dir / resume_state["replay_buffer_file"]))
            model.set_random_seed(segment_seed)
            eval_cb.load_state(resume_state["eval_state"])
        else:
            model = build_sb3_model(cfg=cfg, vec_env=vec_env, seed=seed)

        ckpt_cb = TimeBudgetCheckpointCallback(eval_callback=eval_cb, ckpt_dir=ckpt_dir, verbose=1)
        ckpt_cb.extra_state = {"resume_count": resume_count, "resumed_from_steps": resumed_from}
        callbacks = [eval_cb]
        if bool(cfg.get("modifications", {}).get("m3_curriculum", {}).get("enabled", False)):
            callbacks.append(
                CurriculumProgressCallback(
                    total_timesteps=total_timesteps,
                    update_every_steps=2000,
                    verbose=0,
                )
            )
        callbacks.append(ckpt_cb)  # last: checkpoints right after an eval at the same step

        remaining_steps = total_timesteps - int(model.num_timesteps)
        if remaining_steps > 0:
            model.learn(
                total_timesteps=remaining_steps,
                callback=CallbackList(callbacks),
                progress_bar=False,
                reset_num_timesteps=not bool(resume_state),
            )
        if ckpt_cb.stopped_by_deadline:
            raise TimeBudgetExhausted(
                f"Paused {exp_name} seed={seed} at {model.num_timesteps:,}/{total_timesteps:,} steps "
                f"(checkpoint saved; will resume next session)."
            )

        model.save(str(run_dir / "final_model"))
        # Training wall-clock summed over all sessions (time lost after a hard kill is excluded).
        elapsed = eval_cb.elapsed_sec() if eval_cb._start_time else eval_cb._elapsed_offset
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
            "resume_count": resume_count,
            "resumed_from_steps": resumed_from,
            "run_dir": str(run_dir),
        }
        with meta_path.open("w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
        done_flag.write_text("ok\n", encoding="utf-8")
        # The run is complete: drop the (large) replay-buffer checkpoint to keep outputs small.
        shutil.rmtree(ckpt_dir, ignore_errors=True)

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
