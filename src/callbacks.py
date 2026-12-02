"""Custom Stable-Baselines3 callbacks for true-task validation & curriculum scheduling.

Key Design Principle:
    During training, agents with M2 (shaped reward) optimize a different scalar reward
    than baseline agents. Therefore, TrueTaskEvalCallback ALWAYS evaluates policies
    deterministically on the fixed 20-seed Validation pool and logs TRUE task metrics
    (raw distance score [0..1000], episode length, speed, success rate, flip rate).
    Best-model selection is strictly based on validation mean distance score.
"""

from __future__ import annotations

import csv
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback

from .env_factory import make_hill_racing_env


class CurriculumProgressCallback(BaseCallback):
    """Synchronizes global training progress [0, 1] into TerrainCurriculumWrapper workers."""

    def __init__(self, total_timesteps: int, update_every_steps: int = 2000, verbose: int = 0) -> None:
        super().__init__(verbose=verbose)
        self.total_timesteps = max(1, int(total_timesteps))
        self.update_every_steps = max(1, int(update_every_steps))
        self._last_pushed_step = -self.update_every_steps

    def _push_progress(self) -> None:
        progress = float(min(1.0, self.num_timesteps / float(self.total_timesteps)))
        self.training_env.env_method("set_curriculum_progress", progress)
        self._last_pushed_step = self.num_timesteps

    def _on_training_start(self) -> None:
        self._push_progress()

    def _on_step(self) -> bool:
        if (self.num_timesteps - self._last_pushed_step) >= self.update_every_steps:
            self._push_progress()
        return True


class TrueTaskEvalCallback(BaseCallback):
    """Periodic deterministic evaluation on fixed validation terrain seeds.

    Logs exact learning-curve checkpoints to `<run_dir>/eval_history.csv` and
    saves `<run_dir>/best_model.zip` whenever mean validation distance score improves.
    """

    CSV_FIELDS = [
        "timesteps",
        "elapsed_sec",
        "mean_score",
        "std_score",
        "mean_ep_len",
        "mean_speed",
        "success_rate",
        "flip_rate",
        "stuck_rate",
        "timeout_rate",
        "n_episodes",
    ]

    def __init__(
        self,
        cfg: Dict[str, Any],
        val_seeds: Sequence[int],
        run_dir: str | Path,
        eval_freq: int = 20000,
        verbose: int = 1,
    ) -> None:
        super().__init__(verbose=verbose)
        self.cfg = cfg
        self.val_seeds = [int(s) for s in val_seeds]
        self.run_dir = Path(run_dir)
        self.eval_freq = max(1, int(eval_freq))
        self.csv_path = self.run_dir / "eval_history.csv"
        self.best_model_path = self.run_dir / "best_model"

        self._eval_env = None
        self._next_eval_step = 0
        self._start_time = 0.0
        self.best_mean_score = -float("inf")
        self.history: List[Dict[str, Any]] = []

    def _init_csv(self) -> None:
        self.run_dir.mkdir(parents=True, exist_ok=True)
        with self.csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=self.CSV_FIELDS)
            writer.writeheader()

    def _run_evaluation(self) -> Dict[str, Any]:
        if self._eval_env is None:
            self._eval_env = make_hill_racing_env(self.cfg, mode="val")

        summaries: List[Dict[str, Any]] = []
        for t_seed in self.val_seeds:
            obs, _ = self._eval_env.reset(seed=t_seed)
            done = False
            ep_summary = None
            while not done:
                action, _ = self.model.predict(obs, deterministic=True)
                obs, _reward, terminated, truncated, info = self._eval_env.step(action)
                done = bool(terminated or truncated)
                if done:
                    ep_summary = info["episode_summary"]
            assert ep_summary is not None
            summaries.append(ep_summary)

        scores = np.array([s["score"] for s in summaries], dtype=np.float64)
        lengths = np.array([s["episode_length"] for s in summaries], dtype=np.float64)
        speeds = np.array([s["speed"] for s in summaries], dtype=np.float64)
        n = len(summaries)

        row = {
            "timesteps": int(self.num_timesteps),
            "elapsed_sec": round(time.time() - self._start_time, 1),
            "mean_score": float(np.mean(scores)),
            "std_score": float(np.std(scores)),
            "mean_ep_len": float(np.mean(lengths)),
            "mean_speed": float(np.mean(speeds)),
            "success_rate": float(np.mean([s["success"] for s in summaries])),
            "flip_rate": float(np.mean([s["flip"] for s in summaries])),
            "stuck_rate": float(np.mean([s["stuck"] for s in summaries])),
            "timeout_rate": float(np.mean([s["timeout"] for s in summaries])),
            "n_episodes": n,
        }
        self.history.append(row)

        with self.csv_path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=self.CSV_FIELDS)
            writer.writerow(row)

        # Log to SB3 logger as well
        self.logger.record("val/mean_score", row["mean_score"])
        self.logger.record("val/mean_speed", row["mean_speed"])
        self.logger.record("val/success_rate", row["success_rate"])
        self.logger.record("val/flip_rate", row["flip_rate"])

        if row["mean_score"] > self.best_mean_score:
            self.best_mean_score = row["mean_score"]
            self.model.save(str(self.best_model_path))

        if self.verbose >= 1:
            print(
                f"  [Eval @ {row['timesteps']:>7d} steps | {row['elapsed_sec']:>6.1f}s] "
                f"Score: {row['mean_score']:6.1f} +/- {row['std_score']:5.1f} | "
                f"Len: {row['mean_ep_len']:6.0f} | Speed: {row['mean_speed']:.3f} | "
                f"Succ: {row['success_rate']*100:4.1f}% | Flip: {row['flip_rate']*100:4.1f}% "
                f"(Best: {self.best_mean_score:.1f})"
            )
        return row

    def _on_training_start(self) -> None:
        self._start_time = time.time()
        self._init_csv()
        # Evaluate untrained initialization (t=0) for clean learning-curve origin
        self._run_evaluation()
        self._next_eval_step = self.eval_freq

    def _on_step(self) -> bool:
        if self.num_timesteps >= self._next_eval_step:
            self._run_evaluation()
            while self._next_eval_step <= self.num_timesteps:
                self._next_eval_step += self.eval_freq
        return True

    def _on_training_end(self) -> None:
        # Ensure final timestep is always evaluated if not just evaluated
        if not self.history or self.history[-1]["timesteps"] < self.num_timesteps:
            self._run_evaluation()
        if self._eval_env is not None:
            self._eval_env.close()
            self._eval_env = None
