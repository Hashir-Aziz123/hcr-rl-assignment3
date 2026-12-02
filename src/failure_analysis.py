"""Quantitative failure taxonomy and terrain-level trace extraction (Component C).

Generates:
    1. `<output_root>/tables/failure_taxonomy.csv` : Exact breakdown of Success, Flip
       (split into flip_head_crash vs. fall_off), Stuck, and Timeout across configs.
    2. `<output_root>/tables/spatial_failures.csv` : Failure counts binned across 100m
       segments along the 0 -> 1000m Perlin difficulty ramp.
    3. `<output_root>/tables/failure_traces.json`  : Full terrain profile + car trajectory
       (x, y, chassis pitch, velocity, wheel contact, action, local slope) for top failure
       hotspots so `plotting.py` can render terrain-level root-cause snapshots.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
import yaml

from .env_factory import make_hill_racing_env
from .evaluate import ALGO_CLASSES
from .seed_utils import ensure_headless_sdl


def compute_failure_taxonomy(episodes_df: pd.DataFrame) -> pd.DataFrame:
    """Compute exact 4-way and granular failure percentages per experiment."""
    rows: List[Dict[str, Any]] = []
    for exp_name, grp in episodes_df.groupby("experiment_name", sort=False):
        n = max(1, len(grp))
        fail_grp = grp[grp["outcome_4way"] != "success"]
        rows.append(
            {
                "experiment_name": exp_name,
                "total_episodes": int(len(grp)),
                "success_pct": float((grp["outcome_4way"] == "success").mean() * 100.0),
                "flip_pct": float((grp["outcome_4way"] == "flip").mean() * 100.0),
                "flip_head_crash_pct": float((grp["outcome"] == "flip_head_crash").mean() * 100.0),
                "fall_off_pct": float((grp["outcome"] == "fall_off").mean() * 100.0),
                "stuck_pct": float((grp["outcome_4way"] == "stuck").mean() * 100.0),
                "timeout_pct": float((grp["outcome_4way"] == "timeout").mean() * 100.0),
                "mean_fail_x_m": float(fail_grp["final_x"].mean()) if len(fail_grp) else np.nan,
                "median_fail_x_m": float(fail_grp["final_x"].median()) if len(fail_grp) else np.nan,
                "mean_fail_abs_angle_deg": (
                    float(fail_grp["final_angle_deg"].abs().mean()) if len(fail_grp) else np.nan
                ),
                "mean_fail_slope_deg": (
                    float(fail_grp["local_slope_deg"].mean()) if len(fail_grp) else np.nan
                ),
                "n_failures": int(len(fail_grp)),
            }
        )
    return pd.DataFrame(rows)


def compute_spatial_failure_bins(episodes_df: pd.DataFrame, bin_width_m: int = 100) -> pd.DataFrame:
    """Bin failure x-positions into 100m zones along [0, 1000]m per experiment & mode."""
    edges = list(range(0, 1000 + bin_width_m, bin_width_m))
    labels = [f"{edges[i]}-{edges[i+1]}m" for i in range(len(edges) - 1)]

    fails = episodes_df[episodes_df["outcome_4way"] != "success"].copy()
    if fails.empty:
        return pd.DataFrame(columns=["experiment_name", "zone", "outcome_4way", "count"])

    fails["x_clipped"] = fails["final_x"].clip(lower=0.0, upper=999.9)
    fails["zone"] = pd.cut(fails["x_clipped"], bins=edges, labels=labels, right=False)

    binned = (
        fails.groupby(["experiment_name", "zone", "outcome_4way"], observed=False)
        .size()
        .reset_index(name="count")
    )
    return binned


def capture_episode_trace(
    exp_dir: Path,
    train_seed: int,
    terrain_seed: int,
    checkpoint: str = "best",
) -> Dict[str, Any]:
    """Replay one deterministic episode with full trajectory + terrain surface logging."""
    ensure_headless_sdl()
    seed_dir = exp_dir / f"seed_{train_seed}"
    with (seed_dir / "run_config_snapshot.yaml").open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    algo_name = str(cfg["algorithm"]["name"]).lower()
    algo_cls = ALGO_CLASSES[algo_name]
    model_zip = seed_dir / ("best_model.zip" if checkpoint == "best" else "final_model.zip")
    if not model_zip.exists():
        model_zip = seed_dir / "final_model.zip"

    model = algo_cls.load(str(model_zip), device="cpu")
    env = make_hill_racing_env(cfg=cfg, mode="test", record_trace=True)
    try:
        obs, _ = env.reset(seed=int(terrain_seed))
        done = False
        ep_summary = None
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, _r, terminated, truncated, info = env.step(action)
            done = bool(terminated or truncated)
            if done:
                ep_summary = dict(info["episode_summary"])

        xs, ys = env.get_terrain_arrays()
        trace = env.get_episode_trace()
        assert ep_summary is not None

        # Keep terrain window around the failure / end point + coarse full track
        end_x = float(ep_summary["final_x"])
        win_mask = (xs >= max(0.0, end_x - 40.0)) & (xs <= min(1006.0, end_x + 20.0))
        return {
            "experiment_name": exp_dir.name,
            "train_seed": int(train_seed),
            "terrain_seed": int(terrain_seed),
            "summary": ep_summary,
            "terrain_window_x": [round(float(v), 3) for v in xs[win_mask]],
            "terrain_window_y": [round(float(v), 3) for v in ys[win_mask]],
            # Subsample trace if huge, always keeping the last 400 steps at full 60Hz resolution
            "trace_tail": trace[-400:],
        }
    finally:
        env.close()


def select_representative_failure_cases(
    episodes_df: pd.DataFrame,
    baseline_exp: str,
    final_exp: str,
    n_cases: int = 3,
) -> List[Dict[str, Any]]:
    """Select representative failure terrain seeds spanning flip & stuck mechanisms."""
    selected: List[Dict[str, Any]] = []
    used_seeds = set()

    # 1. Hardest flip terrain for final agent (shows remaining failure mode!)
    final_flips = episodes_df[
        (episodes_df["experiment_name"] == final_exp) & (episodes_df["outcome_4way"] == "flip")
    ].sort_values("final_x", ascending=True)
    if not final_flips.empty:
        row = final_flips.iloc[len(final_flips) // 2]  # Median-position flip
        used_seeds.add(int(row["terrain_seed"]))
        selected.append(
            {
                "label": f"Final Agent Flip ({final_exp})",
                "terrain_seed": int(row["terrain_seed"]),
                "train_seed": int(row["train_seed"]),
                "focus_exp": final_exp,
                "compare_exp": baseline_exp,
            }
        )

    # 2. Representative stuck terrain (final agent if any, else baseline)
    for candidate_exp in (final_exp, baseline_exp):
        stucks = episodes_df[
            (episodes_df["experiment_name"] == candidate_exp)
            & (episodes_df["outcome_4way"] == "stuck")
            & (~episodes_df["terrain_seed"].isin(used_seeds))
        ]
        if not stucks.empty:
            row = stucks.iloc[len(stucks) // 2]
            used_seeds.add(int(row["terrain_seed"]))
            selected.append(
                {
                    "label": f"Stuck Failure ({candidate_exp})",
                    "terrain_seed": int(row["terrain_seed"]),
                    "train_seed": int(row["train_seed"]),
                    "focus_exp": candidate_exp,
                    "compare_exp": final_exp if candidate_exp == baseline_exp else baseline_exp,
                }
            )
            break

    # 3. Contrast case: terrain where baseline flipped early but final agent went much farther/succeeded
    base_df = episodes_df[episodes_df["experiment_name"] == baseline_exp]
    fin_df = episodes_df[episodes_df["experiment_name"] == final_exp]
    if not base_df.empty and not fin_df.empty:
        merged = pd.merge(
            base_df[["terrain_seed", "train_seed", "score", "outcome_4way"]],
            fin_df[["terrain_seed", "train_seed", "score", "outcome_4way"]],
            on=["terrain_seed", "train_seed"],
            suffixes=("_base", "_fin"),
        )
        merged = merged[~merged["terrain_seed"].isin(used_seeds)]
        contrast = merged[
            (merged["outcome_4way_base"] == "flip")
            & (merged["score_fin"] - merged["score_base"] > 150)
        ].sort_values("score_fin", ascending=False)
        if not contrast.empty and len(selected) < n_cases:
            row = contrast.iloc[0]
            used_seeds.add(int(row["terrain_seed"]))
            selected.append(
                {
                    "label": "Baseline Flip vs. Final Agent Recovery",
                    "terrain_seed": int(row["terrain_seed"]),
                    "train_seed": int(row["train_seed"]),
                    "focus_exp": baseline_exp,
                    "compare_exp": final_exp,
                }
            )

    # Fallback: fill up to n_cases from baseline failures if fewer than n_cases selected
    if len(selected) < n_cases:
        extra_fails = episodes_df[
            (episodes_df["experiment_name"] == baseline_exp)
            & (episodes_df["outcome_4way"] != "success")
            & (~episodes_df["terrain_seed"].isin(used_seeds))
        ]
        for _, row in extra_fails.head(n_cases - len(selected)).iterrows():
            used_seeds.add(int(row["terrain_seed"]))
            selected.append(
                {
                    "label": f"Baseline {row['outcome_4way'].title()} ({baseline_exp})",
                    "terrain_seed": int(row["terrain_seed"]),
                    "train_seed": int(row["train_seed"]),
                    "focus_exp": baseline_exp,
                    "compare_exp": final_exp,
                }
            )

    return selected[:n_cases]


def run_failure_analysis(
    output_root: str | Path,
    baseline_exp: Optional[str] = None,
    final_exp: Optional[str] = None,
    checkpoint: str = "best",
) -> tuple[pd.DataFrame, pd.DataFrame, List[Dict[str, Any]]]:
    """Compute taxonomy, spatial bins, and capture terrain-level failure traces."""
    root = Path(output_root)
    tables_dir = root / "tables"
    runs_dir = root / "runs"

    episodes_path = tables_dir / "episode_records.csv"
    if not episodes_path.exists():
        raise FileNotFoundError(f"Run evaluate.py first — missing {episodes_path}")

    episodes_df = pd.read_csv(episodes_path)
    taxonomy_df = compute_failure_taxonomy(episodes_df)
    spatial_df = compute_spatial_failure_bins(episodes_df)

    taxonomy_df.to_csv(tables_dir / "failure_taxonomy.csv", index=False)
    spatial_df.to_csv(tables_dir / "spatial_failures.csv", index=False)

    print("\n" + "=" * 96)
    print("QUANTITATIVE FAILURE TAXONOMY (HELD-OUT 100 TEST SEEDS x 3 TRAINING SEEDS)")
    print("=" * 96)
    print(
        f"{'Experiment':<26} {'Succ%':>7} {'Flip%':>7} {'(Head%)':>8} "
        f"{'Stuck%':>7} {'Time%':>7} {'MedFailX':>9} {'FailSlope':>10}"
    )
    print("-" * 96)
    for _, r in taxonomy_df.iterrows():
        med_x = f"{r['median_fail_x_m']:.1f}m" if pd.notna(r["median_fail_x_m"]) else "  N/A"
        slp = f"{r['mean_fail_slope_deg']:+.1f}deg" if pd.notna(r["mean_fail_slope_deg"]) else "    N/A"
        print(
            f"{str(r['experiment_name']):<26} {r['success_pct']:6.1f}% {r['flip_pct']:6.1f}% "
            f"({r['flip_head_crash_pct']:5.1f}%) {r['stuck_pct']:6.1f}% {r['timeout_pct']:6.1f}% "
            f"{med_x:>9} {slp:>10}"
        )
    print("=" * 96 + "\n")

    # Auto-infer baseline & best final experiment names if not provided
    trained_exps = [
        e for e in episodes_df["experiment_name"].unique().tolist() if not e.startswith("ref_")
    ]
    summary_df = pd.read_csv(tables_dir / "eval_summary.csv")
    trained_summary = summary_df[summary_df["experiment_name"].isin(trained_exps)]

    if baseline_exp is None:
        base_candidates = [e for e in trained_exps if "baseline" in e]
        baseline_exp = base_candidates[0] if base_candidates else trained_exps[0]
    if final_exp is None:
        best_row = trained_summary.sort_values("score_mean", ascending=False).iloc[0]
        final_exp = str(best_row["experiment_name"])

    traces: List[Dict[str, Any]] = []
    if runs_dir.exists() and baseline_exp and final_exp:
        cases = select_representative_failure_cases(
            episodes_df, baseline_exp=baseline_exp, final_exp=final_exp, n_cases=3
        )
        print(f"[failure_analysis] Capturing {len(cases)} terrain-level failure snapshots...")
        for case in cases:
            focus_dir = runs_dir / case["focus_exp"]
            if not focus_dir.exists():
                continue
            trace_obj = capture_episode_trace(
                exp_dir=focus_dir,
                train_seed=case["train_seed"],
                terrain_seed=case["terrain_seed"],
                checkpoint=checkpoint,
            )
            trace_obj["case_label"] = case["label"]
            comp_dir = runs_dir / case["compare_exp"]
            if comp_dir.exists() and case["compare_exp"] != case["focus_exp"]:
                comp_trace = capture_episode_trace(
                    exp_dir=comp_dir,
                    train_seed=case["train_seed"],
                    terrain_seed=case["terrain_seed"],
                    checkpoint=checkpoint,
                )
                trace_obj["comparison"] = comp_trace
            traces.append(trace_obj)

    with (tables_dir / "failure_traces.json").open("w", encoding="utf-8") as f:
        json.dump(traces, f, indent=2)

    return taxonomy_df, spatial_df, traces


def main() -> None:
    parser = argparse.ArgumentParser(description="Run failure taxonomy & terrain trace analysis.")
    parser.add_argument("--output-dir", type=str, default="outputs")
    parser.add_argument("--baseline-exp", type=str, default=None)
    parser.add_argument("--final-exp", type=str, default=None)
    parser.add_argument("--checkpoint", choices=["best", "final"], default="best")
    args = parser.parse_args()

    run_failure_analysis(
        output_root=args.output_dir,
        baseline_exp=args.baseline_exp,
        final_exp=args.final_exp,
        checkpoint=args.checkpoint,
    )


if __name__ == "__main__":
    main()
