"""Generate publication-ready Stage 3 figures from saved outputs/stage3/ files.

Reads strictly from outputs/stage3/ (no model refitting or LLM calls).

Usage:
    .venv/bin/python src/stage3/plot_stage3.py --stage3-root outputs/stage3 --out outputs/stage3/figures
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SCENARIOS = ["shared_effects", "ancestry_dependent", "locus_varying", "nonlinear_link"]
SCENARIO_LABELS = {
    "pooled": "Pooled\n(n=40)",
    "shared_effects": "Shared\neffects",
    "ancestry_dependent": "Ancestry\ndependent",
    "locus_varying": "Locus\nvarying",
    "nonlinear_link": "Nonlinear\nlink",
}


def _load_pre_post_df(stage3_root: Path) -> pd.DataFrame:
    rows = []
    for sc in SCENARIOS:
        for r in range(10):
            for ctrl in ["qwen_agent", "random_search"]:
                cv = json.loads((stage3_root / sc / f"rep_{r}" / ctrl / "cv_results.json").read_text())
                base = cv["baseline_name"]
                prop = cv["proposed"]
                sel = cv["selected"]
                bm = cv["confirmation"][base]
                pm = cv["confirmation"][prop]
                sm = cv["confirmation"][sel]
                rows.append(
                    {
                        "scenario": sc,
                        "replicate": r,
                        "is_dev": r == 0,
                        "controller": ctrl,
                        "prop_dr2": pm["validation_incremental_r2"] - bm["validation_incremental_r2"],
                        "sel_dr2": sm["validation_incremental_r2"] - bm["validation_incremental_r2"],
                        "prop_dmse_gain": bm["validation_mse"] - pm["validation_mse"],
                        "sel_dmse_gain": bm["validation_mse"] - sm["validation_mse"],
                        "oof_mse_gain": bm["oof_mse"] - pm["oof_mse"],
                        "confirmed": bool(cv["confirmed_on_validation"]),
                        "changed_prop": prop != base,
                        "sel_name": sel,
                    }
                )
    return pd.DataFrame(rows)


def _family_category(name: str) -> str:
    if name == "pc10_l20.01_linear_identity":
        return "Retained Stage 2"
    parts = name.split("_")
    gate = parts[2]
    link = "_".join(parts[3:])
    if link == "monotone_spline":
        return "Monotone spline"
    if link == "power":
        return "Power link"
    if gate == "quadratic":
        return "Quadratic gate"
    return "Linear gate (PC/L2)"


def plot_paired_contrasts(df: pd.DataFrame, out_dir: Path) -> Path:
    """Two-panel paired ΔR² plot: (a) Pre- vs post-confirmation vs Stage 2; (b) Qwen - Random."""
    groups = ["pooled"] + SCENARIOS
    x = np.arange(len(groups))

    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.4), constrained_layout=True)

    # Panel A: Pre-confirmation (proposed) vs post-confirmation (selected) gains over Stage 2
    ax = axes[0]
    w = 0.19
    specs = [
        ("qwen_agent", "prop_dr2", "Qwen (pre-confirm)", "#2f855a", 0.45, "//"),
        ("qwen_agent", "sel_dr2", "Qwen (confirmed)", "#2f855a", 0.92, None),
        ("random_search", "prop_dr2", "Random (pre-confirm)", "#2b6cb0", 0.45, "//"),
        ("random_search", "sel_dr2", "Random (confirmed)", "#2b6cb0", 0.92, None),
    ]
    for idx, (ctrl, col, label, color, alpha, hatch) in enumerate(specs):
        means, ses = [], []
        for g in groups:
            sub = df[df["controller"] == ctrl] if g == "pooled" else df[(df["controller"] == ctrl) & (df["scenario"] == g)]
            means.append(sub[col].mean())
            ses.append(sub[col].std(ddof=1) / np.sqrt(len(sub)))
        ax.bar(
            x + (idx - 1.5) * w,
            means,
            w,
            yerr=ses,
            capsize=2.5,
            label=label,
            color=color,
            alpha=alpha,
            hatch=hatch,
            edgecolor="#1a202c" if hatch else None,
            linewidth=0.6 if hatch else 0.0,
        )
    ax.axhline(0.0, color="#222222", linewidth=0.9, linestyle="--")
    ax.set_xticks(x)
    ax.set_xticklabels([SCENARIO_LABELS[g] for g in groups], fontsize=8.8)
    ax.set_ylabel("Paired $\\Delta$ validation incremental $R^2$ vs. Stage 2", fontsize=9.2)
    ax.set_title("(a) Gains over Stage 2: Pre-confirmation vs. Confirmed", fontsize=10.2, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8.0, ncol=2, frameon=True)

    # Panel B: Direct Qwen - Random Search paired difference
    ax = axes[1]
    q_idx = df[df["controller"] == "qwen_agent"].set_index(["scenario", "replicate"])
    r_idx = df[df["controller"] == "random_search"].set_index(["scenario", "replicate"])
    w2 = 0.30
    for idx, (col, label, color, alpha, hatch) in enumerate(
        [
            ("prop_dr2", "Pre-confirmation (proposed)", "#805ad5", 0.50, "//"),
            ("sel_dr2", "Post-confirmation (selected)", "#805ad5", 0.92, None),
        ]
    ):
        means, ses = [], []
        diff_all = q_idx[col] - r_idx[col]
        for g in groups:
            d = diff_all if g == "pooled" else diff_all.loc[g]
            means.append(d.mean())
            ses.append(d.std(ddof=1) / np.sqrt(len(d)))
        ax.bar(
            x + (idx - 0.5) * w2,
            means,
            w2,
            yerr=ses,
            capsize=3,
            label=label,
            color=color,
            alpha=alpha,
            hatch=hatch,
            edgecolor="#1a202c" if hatch else None,
            linewidth=0.6 if hatch else 0.0,
        )
    ax.axhline(0.0, color="#222222", linewidth=0.9, linestyle="--")
    ax.set_xticks(x)
    ax.set_xticklabels([SCENARIO_LABELS[g] for g in groups], fontsize=8.8)
    ax.set_ylabel("Paired $\\Delta$ validation $R^2$ (Qwen − Random)", fontsize=9.2)
    ax.set_title("(b) Direct Controller Contrast: Qwen Agent − Random Search", fontsize=10.2, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8.2, frameon=True)

    out_path = out_dir / "stage3_paired_contrasts.png"
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_efficiency_and_families(stage3_root: Path, df: pd.DataFrame, out_dir: Path) -> Path:
    """Two-panel plot: (a) evaluation/fit/runtime efficiency; (b) selected model families."""
    res = pd.read_csv(stage3_root / "summary" / "stage3_results_all.csv")

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.3), constrained_layout=True)

    # Panel A: Budget & fit efficiency
    ax = axes[0]
    metrics = [
        ("candidate_evaluations", "Candidate\nevals (/12)"),
        ("search_outer_fold_fits", "Outer CV\nfits (/36)"),
        ("search_inner_spline_fits", "Inner spline\nfits"),
        ("wall_clock_seconds", "Wall time\n(sec)"),
    ]
    x = np.arange(len(metrics))
    w = 0.35
    for idx, (m, label, color) in enumerate(
        [
            ("qwen_agent", "Qwen agent (qwen3:8b)", "#2f855a"),
            ("random_search", "Seeded random search", "#2b6cb0"),
        ]
    ):
        sub = res[res["method"] == m]
        means = [sub[col].mean() for col, _ in metrics]
        ses = [sub[col].std(ddof=1) / np.sqrt(len(sub)) for col, _ in metrics]
        bars = ax.bar(x + (idx - 0.5) * w, means, w, yerr=ses, capsize=3, label=label, color=color, alpha=0.9)
        for b, mv, sv in zip(bars, means, ses):
            ax.text(b.get_x() + b.get_width() / 2, mv + sv + 0.7, f"{mv:.1f}", ha="center", va="bottom", fontsize=8.0)

    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in metrics], fontsize=9)
    ax.set_ylabel("Mean per dataset (± SE, 40 datasets)", fontsize=9.2)
    ax.set_title("(a) Evaluation & Fit Efficiency vs. Wall-Clock Time", fontsize=10.2, fontweight="bold")
    ax.set_ylim(0, 42)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8.5, frameon=True)

    # Panel B: Selected model families across 40 datasets
    ax = axes[1]
    cats = ["Retained Stage 2", "Linear gate (PC/L2)", "Monotone spline", "Quadratic gate", "Power link"]
    x2 = np.arange(len(cats))
    for idx, (ctrl, label, color) in enumerate(
        [
            ("qwen_agent", "Qwen agent", "#2f855a"),
            ("random_search", "Seeded random search", "#2b6cb0"),
        ]
    ):
        counts = df[df["controller"] == ctrl]["sel_name"].map(_family_category).value_counts()
        vals = [int(counts.get(c, 0)) for c in cats]
        bars = ax.bar(x2 + (idx - 0.5) * w, vals, w, label=label, color=color, alpha=0.9)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.4, str(v), ha="center", va="bottom", fontsize=8.3)

    ax.set_xticks(x2)
    ax.set_xticklabels([c.replace(" (", "\n(") for c in cats], fontsize=8.6)
    ax.set_ylabel("Count across 40 datasets", fontsize=9.2)
    ax.set_title("(b) Final Selected Model Families (Post-Confirmation)", fontsize=10.2, fontweight="bold")
    ax.set_ylim(0, 28)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8.5, frameon=True)

    out_path = out_dir / "stage3_efficiency_and_families.png"
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_cv_vs_val_and_traces(stage3_root: Path, df: pd.DataFrame, out_dir: Path) -> Path:
    """Two-panel plot: (a) CV OOF MSE gain vs Val MSE gain; (b) Qwen trajectory examples."""
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.3), constrained_layout=True)

    # Panel A: CV OOF MSE gain vs Validation MSE gain for proposed non-baseline candidates
    ax = axes[0]
    prop_df = df[df["changed_prop"]].copy()
    for ctrl, marker, color in [
        ("qwen_agent", "o", "#2f855a"),
        ("random_search", "s", "#2b6cb0"),
    ]:
        sub = prop_df[prop_df["controller"] == ctrl]
        conf = sub[sub["confirmed"]]
        fb = sub[~sub["confirmed"]]
        ax.scatter(conf["oof_mse_gain"], conf["prop_dmse_gain"], marker=marker, c=color, s=36, alpha=0.88,
                   label=f"{ctrl.replace('_', ' ').title()} — confirmed ({len(conf)})")
        ax.scatter(fb["oof_mse_gain"], fb["prop_dmse_gain"], marker=marker, facecolors="none", edgecolors=color,
                   linewidths=1.3, s=36, alpha=0.85,
                   label=f"{ctrl.replace('_', ' ').title()} — fell back ({len(fb)})")
    ax.axhline(0.0, color="#222222", linewidth=0.9, linestyle="--")
    ax.axvline(0.0, color="#888888", linewidth=0.8, linestyle=":")
    ax.set_xlabel("3-Fold Training OOF MSE Gain vs. Stage 2 (positive = better)", fontsize=9.0)
    ax.set_ylabel("Validation MSE Gain vs. Stage 2 (positive = better)", fontsize=9.0)
    ax.set_title("(a) CV-to-Validation Generalization of Proposed Changes", fontsize=10.2, fontweight="bold")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.8, frameon=True)

    # Panel B: Two representative Qwen agent trajectories (paired OOF MSE gain across eval steps)
    ax = axes[1]
    examples = [
        ("shared_effects", 2, "Shared effects rep 2 → pc5_l20.01_linear_identity (confirmed)", "#2f855a", "o"),
        ("nonlinear_link", 9, "Nonlinear link rep 9 → pc10_l20.01_linear_monotone_spline (confirmed)", "#dd6b20", "s"),
        ("ancestry_dependent", 1, "Ancestry-dep rep 1 → proposed step 5, fell back to Stage 2", "#805ad5", "^"),
    ]
    for sc, rep, label, color, marker in examples:
        cv = json.loads((stage3_root / sc / f"rep_{rep}" / "qwen_agent" / "cv_results.json").read_text())
        exps = cv["experiments"]
        steps = np.arange(1, len(exps) + 1)
        gains = [e["paired_mse_gain"] for e in exps]
        ax.plot(steps, gains, marker=marker, linewidth=1.7, color=color, label=label)
        # Highlight proposed candidate
        prop_idx = next(i for i, e in enumerate(exps) if e["name"] == cv["proposed"])
        ax.scatter([steps[prop_idx]], [gains[prop_idx]], s=95, facecolors="none", edgecolors=color, linewidths=2.0)

    ax.axhline(0.0, color="#222222", linewidth=0.9, linestyle="--")
    ax.set_xlabel("Evaluation step (1 = Stage 2 baseline)", fontsize=9.2)
    ax.set_ylabel("Paired OOF MSE gain vs. Stage 2", fontsize=9.2)
    ax.set_title("(b) Example Qwen Agent Search Trajectories (circled = proposed)", fontsize=10.2, fontweight="bold")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.8, frameon=True, loc="lower left")

    out_path = out_dir / "stage3_cv_vs_val_and_traces.png"
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage3-root", default="outputs/stage3")
    ap.add_argument("--out", default="outputs/stage3/figures")
    args = ap.parse_args()

    stage3_root = Path(args.stage3_root)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = _load_pre_post_df(stage3_root)
    paths = [
        plot_paired_contrasts(df, out_dir),
        plot_efficiency_and_families(stage3_root, df, out_dir),
        plot_cv_vs_val_and_traces(stage3_root, df, out_dir),
    ]
    for p in paths:
        print("Saved:", p)


if __name__ == "__main__":
    main()
