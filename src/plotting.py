"""Publication-quality plotting suite for CS-368 RL Assignment 3.

Generates all 6 report figures in both high-resolution PNG (300 DPI) and vector PDF:
    - fig1_algo_learning_curves    : Component A (PPO vs SAC [vs DQN]) shaded mean +/- std
    - fig2_ablation_learning_curves: Component B (B0 vs single-factor M1/M2/M3 vs Combined)
    - fig3_ablation_metrics        : 3-panel bar comparison (Score, Speed, Success Rate)
    - fig4_failure_taxonomy        : Stacked bar chart (Success, Flip, Stuck, Timeout)
    - fig5_spatial_failures        : Failure x-position distribution vs terrain steepness ramp
    - fig6_terrain_snapshots       : Actual Perlin terrain profiles + pitch-colored crash paths
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Colorblind-safe Okabe-Ito inspired palette
PALETTE = [
    "#0072B2",  # Blue
    "#D55E00",  # Vermilion
    "#009E73",  # Bluish green
    "#CC79A7",  # Reddish purple
    "#E69F00",  # Orange
    "#56B4E9",  # Sky blue
    "#332288",  # Indigo
]

DISPLAY_LABELS = {
    "exp_a1_ppo_baseline": "PPO Baseline (Cont)",
    "exp_a2_sac_baseline": "SAC Baseline (Cont)",
    "exp_a3_dqn_discrete": "DQN Baseline (Disc)",
    "exp_b1_m1_obs": "B0 + M1 (Obs+Terrain)",
    "exp_b2_m2_reward": "B0 + M2 (Shaped Rew)",
    "exp_b3_m3_curriculum": "B0 + M3 (Curriculum)",
    "exp_b4_combined_m1_m2": "Combined (M1 + M2)",
    "exp_b5_combined_full": "Full (M1 + M2 + M3)",
    "ref_repo_ppo_1m": "Repo PPO (1M, Ref)",
}


def pretty_name(exp_name: str) -> str:
    return DISPLAY_LABELS.get(exp_name, exp_name.replace("_", " ").title())


def apply_paper_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "legend.fontsize": 8.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "axes.grid": True,
            "grid.alpha": 0.28,
            "grid.linestyle": "--",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
        }
    )


def save_dual(fig: plt.Figure, out_stem: Path) -> None:
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_stem.with_suffix(".png"))
    fig.savefig(out_stem.with_suffix(".pdf"))
    plt.close(fig)


def load_learning_curves(runs_dir: Path) -> pd.DataFrame:
    """Aggregate all per-seed `eval_history.csv` files into a single DataFrame."""
    frames: List[pd.DataFrame] = []
    if not runs_dir.exists():
        return pd.DataFrame()
    for exp_dir in sorted(d for d in runs_dir.iterdir() if d.is_dir()):
        for seed_dir in sorted(d for d in exp_dir.iterdir() if d.is_dir() and d.name.startswith("seed_")):
            csv_path = seed_dir / "eval_history.csv"
            if not csv_path.exists():
                continue
            df = pd.read_csv(csv_path)
            df["experiment_name"] = exp_dir.name
            df["train_seed"] = int(seed_dir.name.replace("seed_", ""))
            frames.append(df)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def _plot_curve_group(
    curves_df: pd.DataFrame,
    exp_names: Sequence[str],
    title: str,
    out_stem: Path,
    primary_baseline: Optional[str] = None,
) -> None:
    apply_paper_style()
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    plotted = 0

    for idx, exp in enumerate(exp_names):
        sub = curves_df[curves_df["experiment_name"] == exp]
        if sub.empty:
            continue
        # Interpolate all seeds onto a shared uniform timestep grid for clean mean +/- std bands
        max_t = int(sub["timesteps"].max())
        grid = np.linspace(0, max_t, num=41)
        seed_curves = []
        for _, s_df in sub.groupby("train_seed"):
            s_df = s_df.sort_values("timesteps")
            interp_scores = np.interp(grid, s_df["timesteps"].to_numpy(), s_df["mean_score"].to_numpy())
            seed_curves.append(interp_scores)

        mat = np.vstack(seed_curves)
        mean_y = np.mean(mat, axis=0)
        std_y = np.std(mat, axis=0, ddof=1) if mat.shape[0] > 1 else np.zeros_like(mean_y)

        color = PALETTE[idx % len(PALETTE)]
        label = pretty_name(exp)
        if primary_baseline and exp == primary_baseline:
            label = f"{label} [B0]"
        ls = "--" if (primary_baseline and exp == primary_baseline) else "-"
        lw = 2.2 if "combined" in exp or exp == primary_baseline else 1.8

        ax.plot(grid / 1000.0, mean_y, label=label, color=color, linestyle=ls, linewidth=lw)
        ax.fill_between(
            grid / 1000.0,
            np.clip(mean_y - std_y, 0.0, 1000.0),
            np.clip(mean_y + std_y, 0.0, 1000.0),
            color=color,
            alpha=0.16,
        )
        plotted += 1

    if plotted == 0:
        plt.close(fig)
        return

    ax.set_xlabel("Training Environment Timesteps (thousands)")
    ax.set_ylabel("Validation Distance Score (0–1000)")
    ax.set_title(title)
    ax.set_ylim(-15, 1030)
    ax.legend(frameon=True, facecolor="white", framealpha=0.9, loc="best")
    save_dual(fig, out_stem)


def plot_ablation_metrics(summary_df: pd.DataFrame, out_stem: Path) -> None:
    """3-panel bar comparison: Mean Score, Driving Speed, and Success Rate (+/- std)."""
    apply_paper_style()
    df = summary_df.copy()
    if df.empty:
        return

    labels = [pretty_name(e) for e in df["experiment_name"]]
    x = np.arange(len(df))

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.2))
    panels = [
        ("score_mean", "score_std", "Mean Distance Score (0–1000)", 1.0, (0, 1050)),
        ("speed_mean", "speed_std", "Driving Speed (Score / Step)", 1.0, None),
        ("success_mean", "success_std", "Success Rate (% Reaching 1000)", 100.0, (0, 105)),
    ]

    for ax, (m_col, s_col, ylabel, scale, ylim) in zip(axes, panels):
        means = df[m_col].to_numpy(dtype=float) * scale
        stds = df[s_col].to_numpy(dtype=float) * scale
        colors = [
            "#7F7F7F" if str(e).startswith("ref_") else PALETTE[i % len(PALETTE)]
            for i, e in enumerate(df["experiment_name"])
        ]
        bars = ax.bar(x, means, yerr=stds, capsize=3.5, color=colors, edgecolor="#222222", linewidth=0.6)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=32, ha="right")
        ax.set_ylabel(ylabel)
        if ylim is not None:
            ax.set_ylim(*ylim)
        for bar, val in zip(bars, means):
            fmt = f"{val:.3f}" if scale == 1.0 and val < 2.0 else f"{val:.1f}"
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + (0.02 * (ylim[1] if ylim else max(means.max(), 0.1))),
                fmt,
                ha="center",
                va="bottom",
                fontsize=7.5,
            )

    fig.suptitle("Held-Out Test Performance Across Configurations (100 Unseen Terrains × 3 Seeds)", fontweight="bold")
    fig.tight_layout()
    save_dual(fig, out_stem)


def plot_failure_taxonomy(taxonomy_df: pd.DataFrame, out_stem: Path) -> None:
    """Stacked bar chart showing Success / Flip / Stuck / Timeout distribution."""
    apply_paper_style()
    if taxonomy_df.empty:
        return

    labels = [pretty_name(e) for e in taxonomy_df["experiment_name"]]
    x = np.arange(len(taxonomy_df))

    succ = taxonomy_df["success_pct"].to_numpy(dtype=float)
    flip = taxonomy_df["flip_pct"].to_numpy(dtype=float)
    stuck = taxonomy_df["stuck_pct"].to_numpy(dtype=float)
    timeout = taxonomy_df["timeout_pct"].to_numpy(dtype=float)

    fig, ax = plt.subplots(figsize=(8.4, 4.3))
    ax.bar(x, succ, label="Success (1000m)", color="#009E73", edgecolor="white", linewidth=0.6)
    ax.bar(x, flip, bottom=succ, label="Flip / Head Crash", color="#D55E00", edgecolor="white", linewidth=0.6)
    ax.bar(x, stuck, bottom=succ + flip, label="Stuck (No Progress)", color="#E69F00", edgecolor="white", linewidth=0.6)
    ax.bar(x, timeout, bottom=succ + flip + stuck, label="Timeout (8000 steps)", color="#56B4E9", edgecolor="white", linewidth=0.6)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=28, ha="right")
    ax.set_ylabel("Percentage of Held-Out Test Episodes (%)")
    ax.set_ylim(0, 105)
    ax.set_title("Quantitative Episode Outcome Taxonomy (300 Held-Out Episodes / Config)")
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.22), frameon=True)
    fig.tight_layout()
    save_dual(fig, out_stem)


def plot_spatial_failures(
    episodes_df: pd.DataFrame,
    out_stem: Path,
    selected_exps: Optional[Sequence[str]] = None,
) -> None:
    """Overlay failure x-positions with ground.py's analytical Perlin steepness ramp."""
    apply_paper_style()
    fails = episodes_df[episodes_df["outcome_4way"] != "success"].copy()
    if fails.empty:
        return

    if selected_exps is None:
        all_exps = [e for e in episodes_df["experiment_name"].unique() if not e.startswith("ref_")]
        # Pick up to 3 informative configs: baseline, best single ablation, and best overall
        selected_exps = all_exps[:1] + all_exps[-2:] if len(all_exps) >= 3 else all_exps
        selected_exps = list(dict.fromkeys(selected_exps))

    fig, ax1 = plt.subplots(figsize=(8.2, 4.2))
    bins = np.linspace(0, 1000, 21)  # 50m bins

    for idx, exp in enumerate(selected_exps):
        sub = fails[fails["experiment_name"] == exp]
        if sub.empty:
            continue
        ax1.hist(
            sub["final_x"].clip(0, 1000),
            bins=bins,
            alpha=0.45,
            label=f"{pretty_name(exp)} (n={len(sub)} fails)",
            color=PALETTE[idx % len(PALETTE)],
            edgecolor="#222222",
            linewidth=0.5,
        )

    ax1.set_xlabel("Track Distance x at Failure (meters)")
    ax1.set_ylabel("Failure Count (across 300 Held-Out Episodes)")
    ax1.set_xlim(0, 1000)

    # Secondary y-axis: ground.py analytical hill amplitude ramp (steepness_Level 130 -> 250)
    ax2 = ax1.twinx()
    ax2.spines["top"].set_visible(False)
    xs_m = np.linspace(0, 1000, 200)
    steepness = np.interp(xs_m * 30.0, [0.0, 30200.0], [130.0, 250.0])
    # From ground.py L293: max_height = -150 + interp(steepness_Level, [0, 200], [0, 320])
    max_height_px = -150.0 + np.interp(steepness, [0.0, 200.0], [0.0, 320.0])
    ax2.plot(
        xs_m,
        max_height_px,
        color="#222222",
        linestyle=":",
        linewidth=2.0,
        label="Terrain Max Amplitude (ground.py)",
    )
    ax2.set_ylabel("Terrain Max Amplitude Parameter (px)", color="#222222")

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right", frameon=True, facecolor="white")
    ax1.set_title("Spatial Distribution of Failures vs. Procedural Terrain Steepness Ramp")
    fig.tight_layout()
    save_dual(fig, out_stem)


def plot_terrain_failure_snapshots(traces: List[Dict[str, Any]], out_stem: Path) -> None:
    """Plot actual terrain elevation profiles and pitch-colored trajectories around failures."""
    if not traces:
        return
    apply_paper_style()
    n = len(traces)
    fig, axes = plt.subplots(1, n, figsize=(5.0 * n, 4.0), squeeze=False)
    axes_flat = axes[0]

    for ax, tr in zip(axes_flat, traces):
        tx = np.asarray(tr["terrain_window_x"], dtype=float)
        # Invert y from Pygame screen coords (y down) to intuitive elevation (up = higher)
        ty_elev = 24.0 - np.asarray(tr["terrain_window_y"], dtype=float)
        ax.fill_between(tx, ty_elev.min() - 1.5, ty_elev, color="#C8B294", alpha=0.55)
        ax.plot(tx, ty_elev, color="#2E7D32", linewidth=2.0, label="Ground Surface")

        tail = tr.get("trace_tail", [])
        if tail:
            px = np.array([pt["x"] for pt in tail], dtype=float)
            py_elev = 24.0 - np.array([pt["y"] for pt in tail], dtype=float)
            abs_ang = np.abs(np.array([pt["angle_deg"] for pt in tail], dtype=float))
            sc = ax.scatter(
                px, py_elev, c=abs_ang, cmap="inferno_r", vmin=0, vmax=120, s=12, zorder=4
            )
            ax.scatter(
                [px[-1]],
                [py_elev[-1]],
                color="#D55E00",
                marker="X",
                s=90,
                edgecolor="black",
                zorder=5,
                label=f"End: {tr['summary']['outcome']}",
            )
            cbar = fig.colorbar(sc, ax=ax, pad=0.02, fraction=0.046)
            cbar.set_label("|Pitch| (deg)", fontsize=8)

        s = tr["summary"]
        title = (
            f"{tr.get('case_label', tr['experiment_name'])}\n"
            f"Seed {tr['terrain_seed']} | x={s['final_x']:.1f}m | "
            f"Angle={s['final_angle_deg']:+.0f}° | Slope={s['local_slope_deg']:+.0f}°"
        )
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("Track Position x (m)")
        ax.set_ylabel("Elevation (m, upright coords)")
        ax.legend(loc="lower left", fontsize=7.5, frameon=True)

    fig.suptitle("Terrain-Level Failure Snapshots (Car Path Colored by Chassis Pitch)", fontweight="bold")
    fig.tight_layout()
    save_dual(fig, out_stem)


def generate_all_plots(
    output_root: str | Path,
    primary_baseline: Optional[str] = None,
) -> List[Path]:
    """Generate all 6 report figures from saved logs, CSVs, and failure traces."""
    root = Path(output_root)
    runs_dir = root / "runs"
    tables_dir = root / "tables"
    figs_dir = root / "figures"
    figs_dir.mkdir(parents=True, exist_ok=True)

    curves_df = load_learning_curves(runs_dir)
    if not curves_df.empty:
        curves_df.to_csv(tables_dir / "learning_curves_all.csv", index=False)

    summary_path = tables_dir / "eval_summary.csv"
    episodes_path = tables_dir / "episode_records.csv"
    taxonomy_path = tables_dir / "failure_taxonomy.csv"
    traces_path = tables_dir / "failure_traces.json"

    summary_df = pd.read_csv(summary_path) if summary_path.exists() else pd.DataFrame()
    episodes_df = pd.read_csv(episodes_path) if episodes_path.exists() else pd.DataFrame()
    taxonomy_df = pd.read_csv(taxonomy_path) if taxonomy_path.exists() else pd.DataFrame()
    traces = json.loads(traces_path.read_text(encoding="utf-8")) if traces_path.exists() else []

    # Auto-detect primary baseline from outputs/primary_algo.json if present
    prim_file = root / "primary_algo.json"
    if primary_baseline is None and prim_file.exists():
        info = json.loads(prim_file.read_text(encoding="utf-8"))
        primary_baseline = info.get("primary_baseline_exp")

    all_curve_exps = curves_df["experiment_name"].unique().tolist() if not curves_df.empty else []
    comp_a_exps = [e for e in all_curve_exps if e.startswith("exp_a")]
    comp_b_exps = ([primary_baseline] if primary_baseline in all_curve_exps else []) + [
        e for e in all_curve_exps if e.startswith("exp_b")
    ]

    if comp_a_exps:
        _plot_curve_group(
            curves_df,
            comp_a_exps,
            "Component A: Algorithm Comparison Learning Curves (Mean ± Std, 3 Seeds)",
            figs_dir / "fig1_algo_learning_curves",
            primary_baseline=primary_baseline,
        )
    if comp_b_exps:
        _plot_curve_group(
            curves_df,
            comp_b_exps,
            "Component B: Single-Factor Ablations & Combined Learning Curves (Mean ± Std)",
            figs_dir / "fig2_ablation_learning_curves",
            primary_baseline=primary_baseline,
        )
    if not summary_df.empty:
        plot_ablation_metrics(summary_df, figs_dir / "fig3_ablation_metrics")
    if not taxonomy_df.empty:
        plot_failure_taxonomy(taxonomy_df, figs_dir / "fig4_failure_taxonomy")
    if not episodes_df.empty:
        plot_spatial_failures(episodes_df, figs_dir / "fig5_spatial_failures")
    if traces:
        plot_terrain_failure_snapshots(traces, figs_dir / "fig6_terrain_snapshots")

    generated = sorted(figs_dir.glob("*.png"))
    print(f"[plotting] Generated {len(generated)} figures in {figs_dir}:")
    for p in generated:
        print(f"           - {p.name}")
    return generated


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate all publication figures for Assignment 3.")
    parser.add_argument("--output-dir", type=str, default="outputs")
    parser.add_argument("--primary-baseline", type=str, default=None)
    args = parser.parse_args()
    generate_all_plots(output_root=args.output_dir, primary_baseline=args.primary_baseline)


if __name__ == "__main__":
    main()
