"""Environment factory, config merging, and vectorized env builder.

Builds identical, reproducible Gymnasium environments for:
    - Training (single or SubprocVecEnv with verified-safe training seed pools)
    - Validation (20 fixed held-out validation seeds for learning curves)
    - Held-out Testing (100 fixed unseen test seeds for final metrics & failure analysis)
"""

from __future__ import annotations

import copy
from functools import partial
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

import gymnasium as gym
import yaml
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecEnv

from .seed_utils import ensure_headless_sdl
from .wrappers import (
    HillRacingBaseWrapper,
    PhysicsTerrainObsWrapper,
    RescaleContinuousAction,
    ShapedDrivingRewardWrapper,
    TerrainCurriculumWrapper,
)


def deep_merge_dicts(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively merge `override` onto a deep copy of `base`."""
    merged = copy.deepcopy(base)
    for key, val in override.items():
        if isinstance(val, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge_dicts(merged[key], val)
        else:
            merged[key] = copy.deepcopy(val)
    return merged


def load_experiment_config(
    config_path: str | Path,
    base_config_path: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Load an experiment YAML config, automatically merging `base_common.yaml`."""
    cfg_path = Path(config_path)
    with cfg_path.open("r", encoding="utf-8") as f:
        exp_cfg = yaml.safe_load(f) or {}

    if base_config_path is None:
        candidate = cfg_path.parent / "base_common.yaml"
        if candidate.exists() and candidate.resolve() != cfg_path.resolve():
            base_config_path = candidate

    if base_config_path is not None and Path(base_config_path).exists():
        with Path(base_config_path).open("r", encoding="utf-8") as f:
            base_cfg = yaml.safe_load(f) or {}
        return deep_merge_dicts(base_cfg, exp_cfg)
    return exp_cfg


class TrackedMonitor(Monitor):
    """SB3 Monitor subclass that exposes safe wrapper traversal across Gymnasium versions.

    Avoids Gymnasium 1.0+ `Wrapper.__getattr__` deprecation issues when SubprocVecEnv
    calls `env_method("set_curriculum_progress", ...)` or evaluation accesses traces.
    """

    def _find_wrapper(self, cls: type) -> Optional[gym.Env]:
        cur: Optional[gym.Env] = self
        while cur is not None:
            if isinstance(cur, cls):
                return cur
            cur = getattr(cur, "env", None)
        return None

    def set_curriculum_progress(self, progress: float) -> None:
        w = self._find_wrapper(TerrainCurriculumWrapper)
        if w is not None:
            w.set_curriculum_progress(progress)

    def get_terrain_arrays(self):
        w = self._find_wrapper(HillRacingBaseWrapper)
        if w is None:
            raise RuntimeError("HillRacingBaseWrapper not found in wrapper stack.")
        return w.get_terrain_arrays()

    def get_episode_trace(self):
        w = self._find_wrapper(HillRacingBaseWrapper)
        if w is None:
            return []
        return w.get_episode_trace()


def make_hill_racing_env(
    cfg: Dict[str, Any],
    mode: str = "train",
    seed_pools: Optional[Dict[str, List[int]]] = None,
    worker_rank: int = 0,
    run_seed: int = 0,
    record_trace: bool = False,
    monitor_filename: Optional[str] = None,
) -> gym.Env:
    """Create a single configured HillRacing-v0 environment with exact wrapper stack.

    Args:
        cfg: Merged experiment configuration dictionary.
        mode: One of {"train", "val", "test"}. In "val" and "test" modes, curriculum
              is NEVER active (target steep terrain original_noise=False always) and
              explicit seeds are expected in env.reset(seed=...).
        seed_pools: Disjoint safe terrain seed pools from seed_utils.
        worker_rank: SubprocVecEnv worker index for independent pool sampling.
        run_seed: Global training seed for deterministic worker RNG streams.
        record_trace: If True, HillRacingBaseWrapper logs step-by-step trace for plots.
        monitor_filename: Optional CSV file path for SB3 Monitor logging.
    """
    ensure_headless_sdl()
    import hill_racing_env  # noqa: F401 — registers hill_racing_env/HillRacing-v0

    env_cfg = cfg["env"]
    mods_cfg = cfg.get("modifications", {})

    action_space_type = str(env_cfg.get("action_space", "continuous"))
    reward_function = str(env_cfg.get("reward_function", "distance"))
    reward_type = str(env_cfg.get("reward_type", "soft"))
    max_steps_stuck = int(env_cfg.get("max_steps", 1200))
    max_episode_steps = int(env_cfg.get("max_episode_steps", 8000))
    original_noise = bool(env_cfg.get("original_noise", False))

    # 1. Raw HillRacing-v0 environment (always headless during experiments)
    env: gym.Env = gym.make(
        "hill_racing_env/HillRacing-v0",
        render_mode=None,
        action_space=action_space_type,
        reward_function=reward_function,
        reward_type=reward_type,
        max_steps=max_steps_stuck,
        original_noise=original_noise,
    )

    # 2. Base bug-mitigation, timeout, and diagnostic-telemetry wrapper (ALL runs)
    # When M3 curriculum is active in train mode, TerrainCurriculumWrapper owns safe seed
    # sampling across BOTH hard and easy pools and passes verified seeds straight through.
    m3_cfg = mods_cfg.get("m3_curriculum", {})
    m3_active = (mode == "train") and bool(m3_cfg.get("enabled", False))
    train_hard_pool: Optional[Sequence[int]] = None
    if mode == "train" and seed_pools is not None and not m3_active:
        train_hard_pool = seed_pools["train_hard"]

    env = HillRacingBaseWrapper(
        env,
        max_episode_steps=max_episode_steps,
        seed_pool=train_hard_pool,
        pool_rng_seed=run_seed * 1000 + worker_rank + 17,
        record_trace=record_trace,
    )

    # 3. Continuous action rescaling [-1, 1] -> [-13, 13] (ALL continuous runs)
    if action_space_type == "continuous" and bool(env_cfg.get("normalize_continuous_action", True)):
        env = RescaleContinuousAction(env)

    # 4. Modification M3: Smooth probabilistic terrain curriculum (train mode ONLY)
    if m3_active:
        if seed_pools is None:
            raise ValueError("M3 TerrainCurriculumWrapper requires `seed_pools`.")
        env = TerrainCurriculumWrapper(
            env,
            hard_seed_pool=seed_pools["train_hard"],
            easy_seed_pool=seed_pools["train_easy"],
            p_start=float(m3_cfg.get("p_start", 0.15)),
            ramp_fraction=float(m3_cfg.get("ramp_fraction", 0.40)),
            rng_seed=run_seed * 1000 + worker_rank + 99,
        )

    # 5. Modification M2: Progress-Velocity-Stability shaped reward
    # Applied in train mode (and optionally in val/test for diagnostic shaped return;
    # true task score/length/speed/outcome are ALWAYS read from info["episode_summary"]!).
    m2_cfg = mods_cfg.get("m2_shaped_reward", {})
    if bool(m2_cfg.get("enabled", False)):
        env = ShapedDrivingRewardWrapper(
            env,
            w_prog=float(m2_cfg.get("w_prog", 2.0)),
            w_vel=float(m2_cfg.get("w_vel", 0.05)),
            w_time=float(m2_cfg.get("w_time", 0.005)),
            w_tilt=float(m2_cfg.get("w_tilt", 0.15)),
            safe_tilt_deg=float(m2_cfg.get("safe_tilt_deg", 35.0)),
            w_jerk=float(m2_cfg.get("w_jerk", 0.02)),
            frontier_margin_m=float(m2_cfg.get("frontier_margin_m", 5.0)),
            success_bonus=float(m2_cfg.get("success_bonus", 100.0)),
            failure_penalty=float(m2_cfg.get("failure_penalty", -100.0)),
        )

    # 6. Modification M1: Physics-aware + forward terrain lookahead observation
    m1_cfg = mods_cfg.get("m1_obs_terrain", {})
    if bool(m1_cfg.get("enabled", False)):
        env = PhysicsTerrainObsWrapper(
            env,
            lookahead_distances_m=m1_cfg.get(
                "lookahead_distances_m", PhysicsTerrainObsWrapper.DEFAULT_LOOKAHEAD_M
            ),
            height_scale_m=float(m1_cfg.get("height_scale_m", 5.0)),
        )

    # 7. TrackedMonitor wrapper (records episode returns & exposes safe method forwarding)
    env = TrackedMonitor(env, filename=monitor_filename)
    return env


def make_env_thunk(
    cfg: Dict[str, Any],
    mode: str,
    seed_pools: Optional[Dict[str, List[int]]],
    worker_rank: int,
    run_seed: int,
) -> Callable[[], gym.Env]:
    """Return a picklable factory thunk for SubprocVecEnv / DummyVecEnv."""
    return partial(
        make_hill_racing_env,
        cfg=cfg,
        mode=mode,
        seed_pools=seed_pools,
        worker_rank=worker_rank,
        run_seed=run_seed,
    )


def make_train_vec_env(
    cfg: Dict[str, Any],
    seed_pools: Dict[str, List[int]],
    run_seed: int,
    n_envs: Optional[int] = None,
    use_subproc: Optional[bool] = None,
) -> VecEnv:
    """Create vectorized training environments (SubprocVecEnv by default on multi-core CPU)."""
    train_cfg = cfg["training"]
    num_envs = int(n_envs if n_envs is not None else train_cfg.get("n_envs", 4))
    subproc = bool(
        use_subproc if use_subproc is not None else train_cfg.get("use_subproc", num_envs > 1)
    )

    thunks = [
        make_env_thunk(cfg=cfg, mode="train", seed_pools=seed_pools, worker_rank=rank, run_seed=run_seed)
        for rank in range(num_envs)
    ]
    if subproc and num_envs > 1:
        return SubprocVecEnv(thunks, start_method="spawn")
    return DummyVecEnv(thunks)
