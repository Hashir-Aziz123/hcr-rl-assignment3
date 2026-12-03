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
        # Resume support: elapsed seconds carried over from earlier sessions, and a flag set by
        # TimeBudgetCheckpointCallback so an interrupted run skips the "final" evaluation.
        self._elapsed_offset = 0.0
        self._resumed = False
        self.interrupted = False

    # ------------------------------------------------------------------ resume state
    def elapsed_sec(self) -> float:
        return time.time() - self._start_time

    def get_state(self) -> Dict[str, Any]:
        return {
            "history": self.history,
            "best_mean_score": self.best_mean_score,
            "next_eval_step": self._next_eval_step,
            "elapsed_sec": self.elapsed_sec(),
        }

    def load_state(self, state: Dict[str, Any]) -> None:
        self.history = [dict(r) for r in state.get("history", [])]
        self.best_mean_score = float(state.get("best_mean_score", -float("inf")))
        self._next_eval_step = int(state.get("next_eval_step", 0))
        self._elapsed_offset = float(state.get("elapsed_sec", 0.0))
        self._resumed = True

    def _init_csv(self) -> None:
        self.run_dir.mkdir(parents=True, exist_ok=True)
        with self.csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=self.CSV_FIELDS)
            writer.writeheader()
            # On resume, rewrite the learning curve exactly as of the checkpoint (drops any rows
            # logged after the last checkpoint by a session that was then killed).
            for row in self.history:
                writer.writerow({k: row.get(k) for k in self.CSV_FIELDS})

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
        self._start_time = time.time() - self._elapsed_offset
        self._init_csv()
        if self._resumed:
            return  # Learning-curve origin and earlier evals were restored from the checkpoint.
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
        # Ensure final timestep is always evaluated if not just evaluated (unless the run was
        # paused by the time budget: it is not finished, so there is no "final" evaluation yet).
        if not self.interrupted and (
            not self.history or self.history[-1]["timesteps"] < self.num_timesteps
        ):
            self._run_evaluation()
        if self._eval_env is not None:
            self._eval_env.close()
            self._eval_env = None


class TimeBudgetCheckpointCallback(BaseCallback):
    """Saves a resumable checkpoint after every validation eval and stops at the deadline.

    A checkpoint is `<ckpt_dir>/model_<steps>.zip` (+ `replay_buffer_<steps>.pkl` for SAC/DQN)
    plus `<ckpt_dir>/state.json`, written last and atomically, so a session killed at any
    moment always leaves a loadable checkpoint. Older checkpoint files are deleted.
    """

    def __init__(self, eval_callback: TrueTaskEvalCallback, ckpt_dir: str | Path, verbose: int = 1) -> None:
        super().__init__(verbose=verbose)
        self.eval_callback = eval_callback
        self.ckpt_dir = Path(ckpt_dir)
        self._n_evals_checkpointed = len(eval_callback.history)
        self.stopped_by_deadline = False
        self.extra_state: Dict[str, Any] = {}

    def save_checkpoint(self) -> None:
        import json
        import os

        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        steps = int(self.model.num_timesteps)
        model_path = self.ckpt_dir / f"model_{steps}.zip"
        self.model.save(str(model_path))
        buffer_name = None
        if getattr(self.model, "replay_buffer", None) is not None:
            buffer_name = f"replay_buffer_{steps}.pkl"
            self.model.save_replay_buffer(str(self.ckpt_dir / buffer_name))

        state = {
            "num_timesteps": steps,
            "model_file": model_path.name,
            "replay_buffer_file": buffer_name,
            "eval_state": self.eval_callback.get_state(),
            "saved_at_epoch": time.time(),
            **self.extra_state,
        }
        tmp = self.ckpt_dir / "state.json.tmp"
        tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
        os.replace(tmp, self.ckpt_dir / "state.json")

        keep = {"state.json", model_path.name, buffer_name}
        for p in self.ckpt_dir.iterdir():
            if p.name not in keep:
                p.unlink(missing_ok=True)
        self._n_evals_checkpointed = len(self.eval_callback.history)
        if self.verbose >= 1:
            print(f"  [Checkpoint @ {steps:>7d} steps] saved resumable state -> {self.ckpt_dir}")

    def _on_training_start(self) -> None:
        # Don't checkpoint for the t=0 evaluation (nothing has been learned yet).
        self._n_evals_checkpointed = len(self.eval_callback.history)

    def _on_step(self) -> bool:
        from . import time_budget

        if len(self.eval_callback.history) > self._n_evals_checkpointed:
            self.save_checkpoint()
        if time_budget.expired():
            if self._last_saved_steps() != int(self.model.num_timesteps):
                self.save_checkpoint()
            self.stopped_by_deadline = True
            self.eval_callback.interrupted = True
            print(f"  [TimeBudget] Deadline reached at {self.model.num_timesteps:,} steps -> pausing run.")
            return False
        return True

    def _last_saved_steps(self) -> int:
        import json

        try:
            return int(json.loads((self.ckpt_dir / "state.json").read_text(encoding="utf-8"))["num_timesteps"])
        except Exception:
            return -1
