"""Automated wrapper verification, env_checker validation, and CPU FPS benchmark.

Run this BEFORE committing to full 400k-step training runs (takes ~1-2 minutes):
    python verify_wrappers.py --seed-pools configs/seed_pools.json
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import numpy as np
from gymnasium.utils.env_checker import check_env

from src.env_factory import load_experiment_config, make_hill_racing_env, make_train_vec_env
from src.seed_utils import build_or_load_seed_pools, ensure_headless_sdl


def verify_all(configs_dir: Path, seed_pools_path: Path, benchmark_steps: int = 10000) -> None:
    ensure_headless_sdl()
    code_root = str(Path(__file__).resolve().parent)
    py_path = os.environ.get("PYTHONPATH", "")
    if code_root not in py_path.split(os.pathsep):
        os.environ["PYTHONPATH"] = f"{code_root}{os.pathsep}{py_path}" if py_path else code_root
    print("=" * 78)
    print("STEP 1: SCANNING / VERIFYING DISJOINT SAFE TERRAIN SEED POOLS")
    print("=" * 78)
    t0 = time.time()
    pools = build_or_load_seed_pools(seed_pools_path)
    print(
        f"Verified pools in {time.time() - t0:.1f}s -> "
        f"train_hard={len(pools['train_hard'])}, train_easy={len(pools['train_easy'])}, "
        f"val_hard={len(pools['val_hard'])}, test_hard={len(pools['test_hard'])} (0 overlap)."
    )

    print("\n" + "=" * 78)
    print("STEP 2: GYMNASIUM CHECK_ENV & WRAPPER INVARIANT TESTS")
    print("=" * 78)
    test_configs = [
        "exp_a1_ppo_baseline.yaml",
        "exp_a3_dqn_discrete.yaml",
        "exp_b1_m1_obs.yaml",
        "exp_b2_m2_reward.yaml",
        "exp_b3_m3_curriculum.yaml",
        "exp_b5_combined_full.yaml",
    ]

    for fname in test_configs:
        cfg = load_experiment_config(configs_dir / fname)
        env = make_hill_racing_env(cfg, mode="train", seed_pools=pools, worker_rank=0, run_seed=42)
        try:
            check_env(env, skip_render_check=True, skip_close_check=True)
            obs, info = env.reset(seed=pools["val_hard"][0])
            for _ in range(120):
                act = env.action_space.sample()
                obs, rew, term, trunc, info = env.step(act)
                assert np.isfinite(rew), f"Non-finite reward in {fname}"
                if term or trunc:
                    assert "episode_summary" in info, f"Missing episode_summary in {fname}"
                    obs, info = env.reset(seed=pools["val_hard"][1])

            # Check M3 curriculum progress progression explicitly
            if cfg["modifications"]["m3_curriculum"]["enabled"]:
                env.set_curriculum_progress(0.0)
                w = env._find_wrapper  # noqa: SLF001
                from src.wrappers import TerrainCurriculumWrapper

                cw = w(TerrainCurriculumWrapper)
                assert cw is not None and abs(cw.current_p_hard() - 0.15) < 1e-6
                env.set_curriculum_progress(0.40)
                assert abs(cw.current_p_hard() - 1.0) < 1e-6

            print(
                f"  [PASS] {fname:<28} | obs_space={env.observation_space} | "
                f"act_space={env.action_space}"
            )
        finally:
            env.close()

    # Explicitly verify val/test mode bypasses curriculum and honors exact held-out terrain seeds
    val_cfg = load_experiment_config(configs_dir / "exp_b5_combined_full.yaml")
    val_env = make_hill_racing_env(val_cfg, mode="val", seed_pools=pools)
    try:
        target_seed = pools["val_hard"][0]
        _, val_info = val_env.reset(seed=target_seed)
        assert val_info["terrain_seed"] == target_seed, f"Val seed mismatch: {val_info['terrain_seed']}"
        assert val_info["original_noise"] is False, "Val mode must always use steep target terrain!"
        print(f"  [PASS] {'val/test seed isolation':<28} | exact seed={target_seed} | original_noise=False")
    finally:
        val_env.close()

    print("\n" + "=" * 78)
    print(f"STEP 3: VECTORIZED CPU THROUGHPUT BENCHMARK ({benchmark_steps:,} steps, n_envs=4)")
    print("=" * 78)
    cfg = load_experiment_config(configs_dir / "exp_b5_combined_full.yaml")
    vec_env = make_train_vec_env(cfg, seed_pools=pools, run_seed=0, n_envs=4, use_subproc=True)
    try:
        vec_env.reset()
        n_iters = max(1, benchmark_steps // 4)
        t_start = time.time()
        for _ in range(n_iters):
            actions = np.array([vec_env.action_space.sample() for _ in range(4)])
            vec_env.step(actions)
        elapsed = time.time() - t_start
        total_steps = n_iters * 4
        fps = total_steps / max(elapsed, 1e-6)
        est_400k_min = (400000.0 / max(fps, 1.0)) / 60.0
        print(f"  Completed {total_steps:,} env steps in {elapsed:.2f}s -> {fps:,.0f} env steps/sec")
        print(
            f"  Estimated Box2D stepping time per 400k-step seed: ~{est_400k_min:.1f} min "
            f"(+ ~2-4 min CPU neural updates)."
        )
    finally:
        vec_env.close()

    print("\n[verify_wrappers] ALL CHECKS PASSED SUCCESSFULLY.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify wrappers, seed pools, and CPU FPS.")
    parser.add_argument("--configs-dir", type=str, default="configs")
    parser.add_argument("--seed-pools", type=str, default="configs/seed_pools.json")
    parser.add_argument("--benchmark-steps", type=int, default=10000)
    args = parser.parse_args()
    verify_all(
        configs_dir=Path(args.configs_dir),
        seed_pools_path=Path(args.seed_pools),
        benchmark_steps=args.benchmark_steps,
    )


if __name__ == "__main__":
    main()
