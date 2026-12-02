"""Deterministic RNG seeding and safe terrain seed-pool utilities.

Why safe seed scanning is required (from auditing hill_racing.py & ground.py):
    In HillRacingEnv._generate_ground(seed), the environment executes:
        while ground_template.groundTooSteep():
            ground_template = ground.Ground(original_noise=self.original_noise)
            ground_template.randomize_ground(seed=seed)
    If a fixed integer seed produces terrain that triggers groundTooSteep(),
    passing the exact same seed on every loop iteration causes an infinite loop.

This module pre-verifies strictly disjoint terrain seed pools for:
    - train_hard : original_noise=False, integers in [0, 9999]
    - train_easy : original_noise=True,  integers in [10000, 19999]
    - val_hard   : original_noise=False, integers in [20000, 29999] (20 fixed seeds)
    - test_hard  : original_noise=False, integers in [50000, 59999] (100 held-out seeds)
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np


def ensure_headless_sdl() -> None:
    """Configure SDL for headless Box2D/Pygame execution on servers/Kaggle."""
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")


def set_global_seeds(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs for reproducible training runs."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.set_num_threads(1)  # Avoid thread oversubscription across SubprocVecEnv workers
    except ImportError:
        pass


def is_terrain_seed_safe(seed: int, original_noise: bool = False) -> bool:
    """Return True iff `seed` passes Ground.groundTooSteep() on the first draw.

    Calling Ground.randomize_ground() + groundTooSteep() directly avoids creating
    a Box2D world and eliminates any possibility of entering HillRacingEnv's
    infinite while-loop on bad seeds.
    """
    ensure_headless_sdl()
    # Import lazily after headless SDL env vars are set
    from hill_racing_env.envs import ground as hcr_ground

    # Preserve Python's global RNG state because randomize_ground() calls random.seed()
    rng_state = random.getstate()
    try:
        g = hcr_ground.Ground(original_noise=original_noise)
        with contextlib.redirect_stdout(io.StringIO()):
            g.randomize_ground(seed=seed)
            too_steep = g.groundTooSteep()
        return not bool(too_steep)
    finally:
        random.setstate(rng_state)


def _check_seed_worker(args: Tuple[int, bool]) -> Tuple[int, bool]:
    """Top-level picklable worker for multi-core safe-seed scanning."""
    candidate, original_noise = args
    return candidate, is_terrain_seed_safe(candidate, original_noise=original_noise)


def scan_safe_seeds(
    start_seed: int,
    max_seed: int,
    count: int,
    original_noise: bool = False,
    max_workers: Optional[int] = None,
) -> List[int]:
    """Scan [start_seed, max_seed] until `count` guaranteed-safe terrain seeds are found.

    Uses multi-core parallel batches while preserving strictly deterministic ascending order.
    """
    n_workers = max_workers if max_workers is not None else min(4, os.cpu_count() or 1)
    safe: List[int] = []

    if n_workers > 1 and count > 16:
        try:
            cur = start_seed
            with ProcessPoolExecutor(max_workers=n_workers) as executor:
                while len(safe) < count and cur <= max_seed:
                    remaining = count - len(safe)
                    # Oversample slightly (~1.35x) so most pools finish in 1-2 parallel batches
                    batch_len = min(max_seed - cur + 1, max(32, int(remaining * 1.35) + n_workers * 4))
                    batch = [(s, original_noise) for s in range(cur, cur + batch_len)]
                    for seed_val, is_safe in executor.map(_check_seed_worker, batch, chunksize=8):
                        if is_safe:
                            safe.append(seed_val)
                            if len(safe) >= count:
                                break
                    cur += batch_len
            if len(safe) >= count:
                return safe[:count]
        except Exception:
            # Graceful fallback to single-process scan if multiprocessing is restricted
            safe = []

    for candidate in range(start_seed, max_seed + 1):
        if is_terrain_seed_safe(candidate, original_noise=original_noise):
            safe.append(candidate)
            if len(safe) >= count:
                break
    if len(safe) < count:
        raise RuntimeError(
            f"Only found {len(safe)}/{count} safe seeds in [{start_seed}, {max_seed}] "
            f"(original_noise={original_noise}). Expand scan range."
        )
    return safe


def build_or_load_seed_pools(
    cache_path: str | Path,
    n_train_hard: int = 600,
    n_train_easy: int = 600,
    n_val_hard: int = 20,
    n_test_hard: int = 100,
    force_rebuild: bool = False,
) -> Dict[str, List[int]]:
    """Load pre-verified disjoint seed pools from JSON, or scan and cache them.

    Strictly disjoint integer ranges prevent any terrain leakage between training,
    periodic validation (learning curves), and final 100-episode held-out testing.
    """
    path = Path(cache_path)
    if path.exists() and not force_rebuild:
        with path.open("r", encoding="utf-8") as f:
            pools = json.load(f)
        # Sanity-check expected keys and disjointness
        expected = {
            "train_hard": n_train_hard,
            "train_easy": n_train_easy,
            "val_hard": n_val_hard,
            "test_hard": n_test_hard,
        }
        if all(k in pools and len(pools[k]) >= v for k, v in expected.items()):
            verify_disjoint_pools(pools)
            return pools

    print("[seed_utils] Scanning guaranteed-safe disjoint terrain seed pools...")
    pools = {
        "train_hard": scan_safe_seeds(0, 9999, n_train_hard, original_noise=False),
        "train_easy": scan_safe_seeds(10000, 19999, n_train_easy, original_noise=True),
        "val_hard": scan_safe_seeds(20000, 29999, n_val_hard, original_noise=False),
        "test_hard": scan_safe_seeds(50000, 59999, n_test_hard, original_noise=False),
    }
    verify_disjoint_pools(pools)

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(pools, f, indent=2)
    print(
        f"[seed_utils] Saved safe seed pools to {path} "
        f"(train_hard={len(pools['train_hard'])}, train_easy={len(pools['train_easy'])}, "
        f"val_hard={len(pools['val_hard'])}, test_hard={len(pools['test_hard'])})."
    )
    return pools


def verify_disjoint_pools(pools: Dict[str, List[int]]) -> None:
    """Assert that train, validation, and held-out test terrain seeds never overlap."""
    sets = {k: set(v) for k, v in pools.items()}
    names = list(sets.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            overlap = sets[names[i]].intersection(sets[names[j]])
            if overlap:
                raise ValueError(
                    f"Seed pool leakage detected between '{names[i]}' and '{names[j]}': "
                    f"{len(overlap)} overlapping seeds."
                )
