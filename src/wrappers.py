"""Custom Gymnasium wrappers for Hill Climb Racing (CS-368 Assignment 3).

Wrapper Stack Architecture (innermost -> outermost):
    1. HillRacingEnv                : Raw Box2D Gymnasium environment.
    2. HillRacingBaseWrapper        : Bug mitigations (previous_stuck_pos reset, safe seed
                                      sampling, accurate head-crash detection, outer TimeLimit)
                                      + shared kinematic telemetry in `info`.
    3. RescaleContinuousAction      : Normalizes continuous actions [-1, 1] -> [-13, 13]
                                      so PPO & SAC share identical action conditioning.
    4. TerrainCurriculumWrapper (M3): Optional smooth probabilistic ramp from easier Perlin
                                      terrain (original_noise=True) to target steep terrain.
    5. ShapedDrivingRewardWrapper(M2): Optional progress-velocity-stability-smoothness reward.
    6. PhysicsTerrainObsWrapper (M1): Optional 26-dim physics + 8-point terrain lookahead obs.

Design Guarantee:
    Modifications M1, M2, and M3 are strictly orthogonal — each can be toggled independently
    via YAML config without affecting any other factor, enabling pure single-factor ablations.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import gymnasium as gym
import numpy as np
from gymnasium import spaces

MAX_MOTOR_SPEED = 13.0
MAX_WHEEL_RAD_S = 13.0 * math.pi
MAX_SCORE = 1000
RENDER_FPS = 60.0
DT = 1.0 / RENDER_FPS


def wrap_signed_angle_deg(raw_angle_deg: float) -> float:
    """Map angle in [0, 360) degrees to signed pitch in [-180, 180) degrees.

    Eliminates the 0/360-degree discontinuity right at upright level driving.
    """
    return ((float(raw_angle_deg) + 180.0) % 360.0) - 180.0


def unwrap_angle_diff_rad(cur_rad: float, prev_rad: float) -> float:
    """Compute shortest signed angular displacement in [-pi, pi] radians."""
    return ((cur_rad - prev_rad + math.pi) % (2.0 * math.pi)) - math.pi


def extract_surface_xy(env: gym.Env) -> Tuple[np.ndarray, np.ndarray]:
    """Extract ordered terrain surface (x, y) coordinates in meters from public state.

    Source-code note (ground.py lines 305-306):
        `ground.ground_vectors` appends two closing polygon bottom corners at the end
        of the list ((distance, SCREEN_HEIGHT) and (0, SCREEN_HEIGHT)). Slicing `[:-2]`
        yields strictly the monotonically increasing terrain surface points spaced every
        `smoothness / SCALE = 0.5` meters.
    """
    ground_obj = env.unwrapped.ground
    vectors = ground_obj.ground_vectors
    if len(vectors) <= 2:
        return np.array([0.0, 1000.0], dtype=np.float32), np.array([20.0, 20.0], dtype=np.float32)

    surface = vectors[:-2]
    xs = np.fromiter((float(v.x) for v in surface), dtype=np.float32, count=len(surface))
    ys = np.fromiter((float(v.y) for v in surface), dtype=np.float32, count=len(surface))
    return xs, ys


def query_terrain_elevation_and_slope(
    xs: np.ndarray,
    ys: np.ndarray,
    query_xs: np.ndarray,
    slope_delta_m: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fast O(1) interpolated terrain elevation y(x) and upward slope at `query_xs`.

    Remember Pygame's inverted Y-axis (smaller y = higher elevation):
        upward_slope = (y(x) - y(x + dx)) / dx  > 0 means UPHILL ahead.
    """
    y0 = np.interp(query_xs, xs, ys).astype(np.float32)
    y1 = np.interp(query_xs + slope_delta_m, xs, ys).astype(np.float32)
    upward_slope = (y0 - y1) / float(slope_delta_m)
    return y0, upward_slope


class HillRacingBaseWrapper(gym.Wrapper):
    """Base bug-mitigation, timeout, safe-seed, and diagnostic-telemetry wrapper.

    Applied identically to EVERY baseline and ablation so experimental comparisons
    share the exact same physics lifecycle, termination definitions, and metrics.
    """

    def __init__(
        self,
        env: gym.Env,
        max_episode_steps: int = 8000,
        seed_pool: Optional[Sequence[int]] = None,
        pool_rng_seed: int = 0,
        record_trace: bool = False,
    ) -> None:
        super().__init__(env)
        self.max_episode_steps = int(max_episode_steps)
        self.seed_pool = list(seed_pool) if seed_pool is not None else None
        self._pool_rng = np.random.default_rng(pool_rng_seed)
        self.record_trace = bool(record_trace)

        # Episode state trackers
        self._ep_steps = 0
        self._prev_x = 0.0
        self._prev_y = 0.0
        self._prev_theta_rad = 0.0
        self._prev_max_distance = 0.0
        self._max_abs_tilt_deg = 0.0
        self._airtime_steps = 0
        self._terrain_seed_used: Optional[int] = None
        self._terrain_xs: Optional[np.ndarray] = None
        self._terrain_ys: Optional[np.ndarray] = None
        self._trace: List[Dict[str, float]] = []

    def get_terrain_arrays(self) -> Tuple[np.ndarray, np.ndarray]:
        """Return cached (xs, ys) terrain surface arrays in meters for current episode."""
        if self._terrain_xs is None or self._terrain_ys is None:
            self._terrain_xs, self._terrain_ys = extract_surface_xy(self.env)
        return self._terrain_xs, self._terrain_ys

    def get_episode_trace(self) -> List[Dict[str, float]]:
        """Return step-by-step trajectory trace recorded when `record_trace=True`."""
        return list(self._trace)

    def _sanitize_dict_obs(self, obs: Any) -> Any:
        """Ensure raw Dict obs dtypes, shapes, and bounds match Gymnasium space declarations."""
        if not isinstance(obs, dict) or not isinstance(self.env.observation_space, spaces.Dict):
            return obs
        clean = dict(obs)
        for key, subspace in self.env.observation_space.spaces.items():
            if key not in clean:
                continue
            val = clean[key]
            if isinstance(subspace, spaces.MultiBinary):
                arr = np.asarray(val, dtype=subspace.dtype).reshape(subspace.shape)
                clean[key] = np.clip(arr, 0, 1).astype(subspace.dtype)
            elif isinstance(subspace, spaces.Box):
                arr = np.asarray(val, dtype=subspace.dtype).reshape(subspace.shape)
                if key == "chassis_angle":
                    arr = np.mod(arr, 360.0).astype(subspace.dtype)
                clean[key] = np.clip(arr, subspace.low, subspace.high).astype(subspace.dtype)
        return clean

    def reset(
        self, *, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None
    ) -> Tuple[Any, Dict[str, Any]]:
        # Bug fix #2: HillRacingEnv.reset() does not reset `previous_stuck_pos`
        self.env.unwrapped.previous_stuck_pos = None

        # Bug fix #1: In train mode (when `seed_pool` is configured), ALWAYS sample from
        # the verified-safe pool and reseed `_pool_rng` whenever an explicit `seed` is passed.
        # This guarantees BOTH:
        #   (a) Gymnasium `check_reset_seed_determinism` (`reset(seed=123)` -> `reset()`), and
        #   (b) SB3 `VecEnv.reset(seed=...)` never passes an unsafe raw seed to HillRacingEnv's
        #       `while groundTooSteep():` loop.
        # In val/test mode (`seed_pool=None`), explicit verified terrain seeds pass straight through.
        if self.seed_pool is not None and len(self.seed_pool) > 0:
            if seed is not None:
                self._pool_rng = np.random.default_rng(int(seed))
            idx = int(self._pool_rng.integers(0, len(self.seed_pool)))
            chosen_seed: Optional[int] = int(self.seed_pool[idx])
        else:
            chosen_seed = seed

        obs, info = self.env.reset(seed=chosen_seed, options=options)
        obs = self._sanitize_dict_obs(obs)
        self._terrain_seed_used = chosen_seed
        self._terrain_xs, self._terrain_ys = extract_surface_xy(self.env)

        car = self.env.unwrapped.agent.car
        raw_angle_deg = float(obs["chassis_angle"][0])
        signed_deg = wrap_signed_angle_deg(raw_angle_deg)

        self._ep_steps = 0
        self._prev_x = float(car.pos_x)
        self._prev_y = float(car.pos_y)
        self._prev_theta_rad = math.radians(signed_deg)
        self._prev_max_distance = float(car.max_distance)
        self._max_abs_tilt_deg = abs(signed_deg)
        self._airtime_steps = 0
        self._trace = []

        info = dict(info)
        info.update(
            {
                "terrain_seed": self._terrain_seed_used,
                "original_noise": bool(self.env.unwrapped.original_noise),
                "chassis_x": self._prev_x,
                "chassis_y": self._prev_y,
                "max_distance": self._prev_max_distance,
                "dx_max": 0.0,
                "vx_fd": 0.0,
                "vy_fd": 0.0,
                "omega_fd": 0.0,
                "chassis_angle_signed_deg": signed_deg,
                "chassis_angle_rad": self._prev_theta_rad,
            }
        )
        return obs, info

    def step(self, action: Any) -> Tuple[Any, float, bool, bool, Dict[str, Any]]:
        # Ensure discrete actions are pure Python int so HillRacingEnv's `match action:` always fires
        if isinstance(self.env.action_space, spaces.Discrete):
            action = int(np.asarray(action).reshape(-1)[0])
        obs, reward, terminated, truncated, info = self.env.step(action)
        obs = self._sanitize_dict_obs(obs)
        self._ep_steps += 1

        unwrapped = self.env.unwrapped
        agent = unwrapped.agent
        car = agent.car

        cur_x = float(car.pos_x)
        cur_y = float(car.pos_y)
        cur_max_dist = float(car.max_distance)
        raw_angle_deg = float(obs["chassis_angle"][0])
        signed_deg = wrap_signed_angle_deg(raw_angle_deg)
        theta_rad = math.radians(signed_deg)

        # Clean finite-difference velocities (no peeking at hidden Box2D velocities)
        vx_fd = (cur_x - self._prev_x) / DT
        vy_fd = (cur_y - self._prev_y) / DT
        omega_fd = unwrap_angle_diff_rad(theta_rad, self._prev_theta_rad) / DT
        dx_max = max(0.0, cur_max_dist - self._prev_max_distance)

        self._prev_x = cur_x
        self._prev_y = cur_y
        self._prev_theta_rad = theta_rad
        self._prev_max_distance = cur_max_dist
        self._max_abs_tilt_deg = max(self._max_abs_tilt_deg, abs(signed_deg))

        wheels_on_ground = obs["on_ground"]
        if int(wheels_on_ground[0]) == 0 and int(wheels_on_ground[1]) == 0:
            self._airtime_steps += 1

        # Bug fix #4: Uniform outer TimeLimit separates slow crawling ("timeout") from "stuck"
        hit_timeout = False
        if not terminated and not truncated and self._ep_steps >= self.max_episode_steps:
            truncated = True
            hit_timeout = True

        # Bug fix #3: Inspect agent.dead directly so head-ground flips are never misclassified
        score = int(agent.score)
        agent_dead = bool(agent.dead)
        car_fell_off = bool(car.dead)
        stuck_flag = bool(unwrapped.step_stuck_counter > unwrapped.max_steps)

        outcome = "running"
        outcome_4way = "running"
        if terminated or truncated:
            if score >= MAX_SCORE:
                outcome = "success"
                outcome_4way = "success"
            elif agent_dead:
                outcome = "fall_off" if car_fell_off else "flip_head_crash"
                outcome_4way = "flip"
            elif stuck_flag:
                outcome = "stuck"
                outcome_4way = "stuck"
            elif hit_timeout:
                outcome = "timeout"
                outcome_4way = "timeout"
            else:
                outcome = "other_truncated"
                outcome_4way = "timeout"

        # Compute local terrain slope under the car for failure diagnostics
        xs, ys = self.get_terrain_arrays()
        _, slope_arr = query_terrain_elevation_and_slope(
            xs, ys, np.array([cur_x], dtype=np.float32), slope_delta_m=1.0
        )
        local_slope_deg = float(math.degrees(math.atan(float(slope_arr[0]))))

        if self.record_trace:
            act_scalar = float(np.asarray(action).reshape(-1)[0])
            self._trace.append(
                {
                    "step": float(self._ep_steps),
                    "x": cur_x,
                    "y": cur_y,
                    "angle_deg": signed_deg,
                    "vx": vx_fd,
                    "vy": vy_fd,
                    "omega": omega_fd,
                    "back_on_ground": float(wheels_on_ground[0]),
                    "front_on_ground": float(wheels_on_ground[1]),
                    "action": act_scalar,
                    "local_slope_deg": local_slope_deg,
                }
            )

        info = dict(info)
        info.update(
            {
                "terrain_seed": self._terrain_seed_used,
                "original_noise": bool(unwrapped.original_noise),
                "chassis_x": cur_x,
                "chassis_y": cur_y,
                "max_distance": cur_max_dist,
                "dx_max": dx_max,
                "vx_fd": vx_fd,
                "vy_fd": vy_fd,
                "omega_fd": omega_fd,
                "chassis_angle_signed_deg": signed_deg,
                "chassis_angle_rad": theta_rad,
                "agent_dead": agent_dead,
                "car_fell_off": car_fell_off,
                "stuck_flag": stuck_flag,
                "timeout_flag": hit_timeout,
                "local_slope_deg": local_slope_deg,
                "episode_steps": self._ep_steps,
                "raw_reward": float(reward),
                "outcome": outcome,
                "outcome_4way": outcome_4way,
            }
        )

        if terminated or truncated:
            info["episode_summary"] = {
                "terrain_seed": self._terrain_seed_used,
                "score": score,
                "episode_length": self._ep_steps,
                "speed": float(score) / float(max(1, self._ep_steps)),
                "success": int(outcome == "success"),
                "flip": int(outcome_4way == "flip"),
                "stuck": int(outcome_4way == "stuck"),
                "timeout": int(outcome_4way == "timeout"),
                "outcome": outcome,
                "outcome_4way": outcome_4way,
                "final_x": cur_x,
                "final_y": cur_y,
                "final_angle_deg": signed_deg,
                "max_abs_tilt_deg": self._max_abs_tilt_deg,
                "airtime_ratio": float(self._airtime_steps) / float(max(1, self._ep_steps)),
                "local_slope_deg": local_slope_deg,
            }

        return obs, float(reward), bool(terminated), bool(truncated), info


class RescaleContinuousAction(gym.ActionWrapper):
    """Map normalized continuous policy actions [-1, 1] -> Box2D motor speeds [-13, 13].

    Why: SB3's SAC internally rescales Box spaces to [-1, 1], whereas SB3's PPO outputs
    unscaled Gaussian actions (initial std=1.0). Normalizing to [-1, 1] ensures a fair,
    well-conditioned comparison between PPO and SAC on continuous motor control.
    """

    def __init__(self, env: gym.Env) -> None:
        super().__init__(env)
        assert isinstance(env.action_space, spaces.Box), "RescaleContinuousAction requires Box space."
        self.low = np.asarray(env.action_space.low, dtype=np.float32)
        self.high = np.asarray(env.action_space.high, dtype=np.float32)
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=env.action_space.shape, dtype=np.float32
        )

    def action(self, act: np.ndarray) -> np.ndarray:
        clipped = np.clip(np.asarray(act, dtype=np.float32), -1.0, 1.0)
        return self.low + 0.5 * (clipped + 1.0) * (self.high - self.low)


class TerrainCurriculumWrapper(gym.Wrapper):
    """Modification M3: Smooth probabilistic terrain difficulty curriculum.

    During training resets (seed=None), gradually increases the probability of sampling
    the steep target terrain (original_noise=False) from `p_start` to 1.0 over the first
    `ramp_fraction` of total training timesteps, sampling smoother terrain
    (original_noise=True) otherwise. Avoids catastrophic forgetting at hard switches.
    """

    def __init__(
        self,
        env: gym.Env,
        hard_seed_pool: Sequence[int],
        easy_seed_pool: Sequence[int],
        p_start: float = 0.15,
        ramp_fraction: float = 0.40,
        rng_seed: int = 0,
    ) -> None:
        super().__init__(env)
        self.hard_seed_pool = list(hard_seed_pool)
        self.easy_seed_pool = list(easy_seed_pool)
        self.p_start = float(p_start)
        self.ramp_fraction = max(1e-6, float(ramp_fraction))
        self._rng = np.random.default_rng(rng_seed)
        self._progress = 0.0  # Updated externally in [0, 1] by CurriculumProgressCallback

    def set_curriculum_progress(self, progress: float) -> None:
        """Set normalized training progress in [0.0, 1.0]."""
        self._progress = float(np.clip(progress, 0.0, 1.0))

    def current_p_hard(self) -> float:
        """Compute current probability of selecting hard target terrain."""
        frac = min(1.0, self._progress / self.ramp_fraction)
        return float(self.p_start + (1.0 - self.p_start) * frac)

    def reset(
        self, *, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None
    ) -> Tuple[Any, Dict[str, Any]]:
        # TerrainCurriculumWrapper is mounted ONLY in train mode; reseeding `_rng` when
        # `seed` is provided keeps Gymnasium's `reset(seed=123)` -> `reset()` deterministic
        # while ensuring SB3's initial VecEnv seeds still sample verified-safe terrain pools.
        if seed is not None:
            self._rng = np.random.default_rng(int(seed))

        p_hard = self.current_p_hard()
        use_hard = bool(self._rng.random() < p_hard)
        self.env.unwrapped.original_noise = not use_hard
        pool = self.hard_seed_pool if use_hard else self.easy_seed_pool
        chosen_seed = int(pool[int(self._rng.integers(0, len(pool)))])

        obs, info = self.env.reset(seed=chosen_seed, options=options)
        info = dict(info)
        info["curriculum_p_hard"] = p_hard
        info["curriculum_used_hard"] = use_hard
        return obs, info


class ShapedDrivingRewardWrapper(gym.Wrapper):
    """Modification M2: Progress-Velocity-Stability-Smoothness shaped reward.

    Replaces the built-in step-farming (+1/step) reward with:
        r_t = w_prog * dx_max
              + w_vel * clip(vx_fd, -2, 12) * I[x >= max_dist - 5.0]
              - w_time
              - w_tilt * max(0, |theta_rad| - safe_tilt_rad)^2
              - w_jerk * (a_t - a_{t-1})^2
              + R_term (+100 on score>=1000, -100 on death/stuck)

    Unintended-behavior safeguards:
        1. Frontier gate I[x >= max_dist - 5.0] blocks back-and-forth velocity farming.
        2. Max cumulative time cost (8000 * 0.005 = 40) << 100 death penalty -> blocks
           early-crash suicide exploits.
        3. 35-degree tilt deadzone allows legitimate steep hill climbing unpenalized.
    """

    def __init__(
        self,
        env: gym.Env,
        w_prog: float = 2.0,
        w_vel: float = 0.05,
        w_time: float = 0.005,
        w_tilt: float = 0.15,
        safe_tilt_deg: float = 35.0,
        w_jerk: float = 0.02,
        frontier_margin_m: float = 5.0,
        success_bonus: float = 100.0,
        failure_penalty: float = -100.0,
    ) -> None:
        super().__init__(env)
        self.w_prog = float(w_prog)
        self.w_vel = float(w_vel)
        self.w_time = float(w_time)
        self.w_tilt = float(w_tilt)
        self.safe_tilt_rad = math.radians(float(safe_tilt_deg))
        self.w_jerk = float(w_jerk)
        self.frontier_margin_m = float(frontier_margin_m)
        self.success_bonus = float(success_bonus)
        self.failure_penalty = float(failure_penalty)
        self._prev_action: Optional[float] = None

    @staticmethod
    def _normalize_action_scalar(action: Any, action_space: spaces.Space) -> float:
        if isinstance(action_space, spaces.Discrete):
            # Map 0=idle -> 0.0, 1=gas -> -1.0, 2=reverse -> +1.0
            mapping = {0: 0.0, 1: -1.0, 2: 1.0}
            return mapping.get(int(np.asarray(action).reshape(-1)[0]), 0.0)
        return float(np.clip(np.asarray(action, dtype=np.float32).reshape(-1)[0], -1.0, 1.0))

    def reset(
        self, *, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None
    ) -> Tuple[Any, Dict[str, Any]]:
        self._prev_action = None
        return self.env.reset(seed=seed, options=options)

    def step(self, action: Any) -> Tuple[Any, float, bool, bool, Dict[str, Any]]:
        obs, _raw_reward, terminated, truncated, info = self.env.step(action)

        a_scalar = self._normalize_action_scalar(action, self.action_space)
        action_diff_sq = 0.0 if self._prev_action is None else (a_scalar - self._prev_action) ** 2
        self._prev_action = a_scalar

        dx_max = float(info.get("dx_max", 0.0))
        vx_fd = float(info.get("vx_fd", 0.0))
        car_x = float(info.get("chassis_x", 0.0))
        max_dist = float(info.get("max_distance", 0.0))
        theta_rad = float(info.get("chassis_angle_rad", 0.0))
        outcome = str(info.get("outcome", "running"))

        r_prog = self.w_prog * dx_max
        near_frontier = 1.0 if (car_x >= max_dist - self.frontier_margin_m) else 0.0
        r_vel = self.w_vel * float(np.clip(vx_fd, -2.0, 12.0)) * near_frontier
        r_time = -self.w_time

        excess_tilt = max(0.0, abs(theta_rad) - self.safe_tilt_rad)
        r_tilt = -self.w_tilt * (excess_tilt ** 2)
        r_jerk = -self.w_jerk * action_diff_sq

        r_term = 0.0
        if outcome == "success":
            r_term = self.success_bonus
        elif outcome in ("flip_head_crash", "fall_off", "stuck"):
            r_term = self.failure_penalty

        shaped_reward = float(r_prog + r_vel + r_time + r_tilt + r_jerk + r_term)
        info = dict(info)
        info["shaped_reward"] = shaped_reward
        info["reward_terms"] = {
            "prog": r_prog,
            "vel": r_vel,
            "time": r_time,
            "tilt": r_tilt,
            "jerk": r_jerk,
            "term": r_term,
        }
        return obs, shaped_reward, terminated, truncated, info


class PhysicsTerrainObsWrapper(gym.ObservationWrapper):
    """Modification M1: 26-dim physics-aware + 8-point forward terrain lookahead state.

    Fixes four flaws in raw HillRacingEnv observations:
        1. Replaces discontinuous [0, 360] angle with smooth (sin(theta), cos(theta)).
        2. Removes non-stationary absolute x (0..1000m), keeping bounded x/1000 progress cue.
        3. Restores Markovian kinematics via finite-difference (vx, vy, omega).
        4. Adds 8 ego-centric forward terrain elevation deltas & local upward slopes sampled
           legitimately from public `env.unwrapped.ground.ground_vectors[:-2]`.
    """

    DEFAULT_LOOKAHEAD_M = (1.0, 2.0, 3.5, 5.0, 7.5, 10.0, 14.0, 18.0)

    def __init__(
        self,
        env: gym.Env,
        lookahead_distances_m: Sequence[float] = DEFAULT_LOOKAHEAD_M,
        height_scale_m: float = 5.0,
    ) -> None:
        super().__init__(env)
        self.lookahead = np.asarray(lookahead_distances_m, dtype=np.float32)
        self.height_scale_m = float(height_scale_m)
        self._obs_dim = 10 + 2 * len(self.lookahead)
        self.observation_space = spaces.Box(
            low=-5.0, high=5.0, shape=(self._obs_dim,), dtype=np.float32
        )

        # Internal fallback kinematic tracker (in case info is unavailable on observation())
        self._prev_x: Optional[float] = None
        self._prev_y: Optional[float] = None
        self._prev_theta: Optional[float] = None
        self._terrain_xs: Optional[np.ndarray] = None
        self._terrain_ys: Optional[np.ndarray] = None

    def reset(
        self, *, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        self._prev_x = None
        self._prev_y = None
        self._prev_theta = None
        obs, info = self.env.reset(seed=seed, options=options)
        self._terrain_xs, self._terrain_ys = extract_surface_xy(self.env)
        return self.observation(obs), info

    def observation(self, obs: Dict[str, np.ndarray]) -> np.ndarray:
        pos_x = float(obs["chassis_position"][0])
        pos_y = float(obs["chassis_position"][1])
        signed_deg = wrap_signed_angle_deg(float(obs["chassis_angle"][0]))
        theta_rad = math.radians(signed_deg)

        if self._prev_x is None:
            vx_fd, vy_fd, omega_fd = 0.0, 0.0, 0.0
        else:
            vx_fd = (pos_x - self._prev_x) / DT
            vy_fd = (pos_y - self._prev_y) / DT
            omega_fd = unwrap_angle_diff_rad(theta_rad, self._prev_theta) / DT

        self._prev_x = pos_x
        self._prev_y = pos_y
        self._prev_theta = theta_rad

        wheel_back = float(obs["wheels_speed"][0]) / MAX_WHEEL_RAD_S
        wheel_front = float(obs["wheels_speed"][1]) / MAX_WHEEL_RAD_S
        on_ground_back = float(obs["on_ground"][0])
        on_ground_front = float(obs["on_ground"][1])
        progress_norm = float(np.clip(pos_x / float(MAX_SCORE), 0.0, 1.1))

        if self._terrain_xs is None or self._terrain_ys is None:
            self._terrain_xs, self._terrain_ys = extract_surface_xy(self.env)

        query_xs = pos_x + self.lookahead
        terrain_y, upward_slopes = query_terrain_elevation_and_slope(
            self._terrain_xs, self._terrain_ys, query_xs, slope_delta_m=1.0
        )
        # Positive delta = terrain ahead is HIGHER than the car (uphill)
        rel_heights = (pos_y - terrain_y) / self.height_scale_m

        features = np.concatenate(
            [
                np.array(
                    [
                        math.sin(theta_rad),
                        math.cos(theta_rad),
                        vx_fd / 15.0,
                        vy_fd / 15.0,
                        omega_fd / 10.0,
                        wheel_back,
                        wheel_front,
                        on_ground_back,
                        on_ground_front,
                        progress_norm,
                    ],
                    dtype=np.float32,
                ),
                rel_heights.astype(np.float32),
                np.clip(upward_slopes, -2.0, 2.0).astype(np.float32),
            ]
        )
        return np.clip(features, -5.0, 5.0).astype(np.float32)
