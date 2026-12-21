"""Generate publication-ready Stage 2 figures from saved outputs/stage2/ files.

Reads strictly from outputs/stage2/ (no model refitting).

Usage:
    .venv/bin/python src/stage2/plot_stage2.py --stage2-root outputs/stage2 --out outputs/stage2/figures
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SCENARIOS = ["shared_effects", "ancestry_dependent", "locus_varying", "nonlinear_link"]
SCENARIO_TITLES = {
    "shared_effects": "Shared effects ($r_g = 1.0$)",
    "ancestry_dependent": "Ancestry-dependent ($r_g = 0.25$)",
    "locus_varying": "Locus-varying ($r_g = 0.97 / 0.10$)",
    "nonlinear_link": "Non-linear link ($r_g = 0.95$)",
}
EXPERTS = ["EUR_viprs", "AFR_viprs", "EAS_viprs", "SAS_viprs", "AMR_viprs"]
METHODS = ["best_single", "multiprs", "genotype_ridge", "stage2_moe"]
METHOD_LABELS = {
    "best_single": "Best single PRS",
    "multiprs": "MultiPRS",
    "genotype_ridge": "Genotype ridge",
    "stage2_moe": "Stage 2 MoEPRS",
}
METHOD_COLORS = {
    "best_single": "#718096",
    "multiprs": "#2b6cb0",
    "genotype_ridge": "#c53030",
    "stage2_moe": "#2f855a",
}


def plot_gate_weights_pc1_pc2(stage2_root: Path, out_dir: Path, replicate: int = 0) -> Path:
    """Plot fitted validation gate weights in PC1-PC2 space for shared & ancestry-dependent."""
    scenarios = ["shared_effects", "ancestry_dependent"]
    fig, axes = plt.subplots(2, 5, figsize=(14.0, 5.6), sharex=True, sharey=True, constrained_layout=True)

    scatters = []
    for row_idx, sc in enumerate(scenarios):
        gw = pd.read_csv(stage2_root / sc / f"rep_{replicate}" / "validation_gate_weights.csv")
        W = gw[EXPERTS].to_numpy()
        vmax = max(0.65, float(np.quantile(W, 0.995)))
        for col_idx, exp in enumerate(EXPERTS):
            ax = axes[row_idx, col_idx]
            w = gw[exp].to_numpy()
            order = np.argsort(w)
            sc_plot = ax.scatter(
                gw["PC1"].to_numpy()[order],
                gw["PC2"].to_numpy()[order],
                c=w[order],
                cmap="viridis",
                vmin=0.0,
                vmax=0.65,
                s=10,
                alpha=0.85,
                edgecolors="none",
            )
            scatters.append(sc_plot)
            if row_idx == 0:
                ax.set_title(exp.replace("_viprs", " expert"), fontsize=10, fontweight="bold")
            if col_idx == 0:
                ax.set_ylabel(f"{SCENARIO_TITLES[sc]}\nPC2", fontsize=8.8)
            if row_idx == 1:
                ax.set_xlabel("PC1", fontsize=9)
            ax.text(
                0.03,
                0.95,
                f"mean={w.mean():.2f}\nmax={w.max():.2f}",
                transform=ax.transAxes,
                va="top",
                ha="left",
                fontsize=7.6,
                bbox={"boxstyle": "round,pad=0.2", "facecolor": "white", "alpha": 0.78, "edgecolor": "none"},
            )
            ax.grid(alpha=0.2)

    cbar = fig.colorbar(scatters[-1], ax=axes, shrink=0.9, pad=0.015)
    cbar.set_label("Validation gate weight $\\pi_k(\\mathrm{PC})$", fontsize=9.5)
    fig.suptitle(
        f"Stage 2 MoEPRS Fitted Gate Weights in PC1–PC2 Space (Validation Split, Replicate {replicate})",
        fontsize=11.5,
        fontweight="bold",
    )
    out_path = out_dir / "gate_weights_pc1_pc2.png"
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_baselines_n2000(summary_dir: Path, out_dir: Path) -> Path:
    """Two-panel n=2000 baseline summary: absolute Val R^2 and paired contrasts."""
    bs = pd.read_csv(summary_dir / "baseline_summary_n2000.csv")
    bs = bs[bs["replicate_subset"] == "all_replicates"]
    pc = pd.read_csv(summary_dir / "paired_contrasts_n2000.csv")
    pc = pc[(pc["replicate_subset"] == "all_replicates") & (pc["metric"] == "val_incremental_r2")]

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.4), constrained_layout=True)

    # Panel A: Val incremental R^2 per method
    ax = axes[0]
    x = np.arange(len(SCENARIOS))
    w = 0.19
    for idx, m in enumerate(METHODS):
        sub = bs[bs["method"] == m].set_index("scenario").loc[SCENARIOS]
        offset = (idx - 1.5) * w
        ax.bar(
            x + offset,
            sub["val_incremental_r2_mean"],
            w,
            yerr=sub["val_incremental_r2_se"],
            capsize=2.5,
            label=METHOD_LABELS[m],
            color=METHOD_COLORS[m],
            alpha=0.92,
        )
    ax.set_xticks(x)
    ax.set_xticklabels([s.replace("_", "\n") for s in SCENARIOS], fontsize=9)
    ax.set_ylabel("Validation incremental $R^2$ (mean ± SE)", fontsize=9.5)
    ax.set_title("(a) Validation incremental $R^2$ ($n = 2{,}000$, 10 replicates)", fontsize=10.5, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8.3, frameon=True)

    # Panel B: Paired contrasts (MoE - Single, MoE - MultiPRS, MoE - Ridge)
    ax = axes[1]
    contrasts = [
        ("stage2_moe_minus_best_single", "MoE − Best single", "#718096"),
        ("stage2_moe_minus_multiprs", "MoE − MultiPRS (personalization)", "#2b6cb0"),
        ("stage2_moe_minus_genotype_ridge", "MoE − Genotype ridge (reuse)", "#c53030"),
    ]
    w2 = 0.25
    for idx, (ckey, label, color) in enumerate(contrasts):
        sub = pc[pc["contrast"] == ckey].set_index("scenario").loc[SCENARIOS]
        offset = (idx - 1.0) * w2
        ax.bar(
            x + offset,
            sub["mean_diff"],
            w2,
            yerr=sub["se"],
            capsize=3,
            label=label,
            color=color,
            alpha=0.9,
        )
    ax.axhline(0.0, color="#222222", linewidth=0.9, linestyle="--")
    ax.set_xticks(x)
    ax.set_xticklabels([s.replace("_", "\n") for s in SCENARIOS], fontsize=9)
    ax.set_ylabel("Paired $\\Delta$ validation incremental $R^2$ (mean ± SE)", fontsize=9.5)
    ax.set_title("(b) Paired gains of Stage 2 MoEPRS ($n = 2{,}000$, 10 replicates)", fontsize=10.5, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8.1, frameon=True)

    out_path = out_dir / "baseline_paired_contrasts_n2000.png"
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_learning_curves(summary_dir: Path, out_dir: Path) -> tuple[Path, Path]:
    """Generate (1) absolute R^2 learning curves and (2) paired contrast learning curves."""
    lc = pd.read_csv(summary_dir / "learning_curves_summary.csv")
    lc = lc[lc["replicate_subset"] == "all_replicates"]
    lcp = pd.read_csv(summary_dir / "learning_curves_paired_contrasts.csv")
    lcp = lcp[(lcp["replicate_subset"] == "all_replicates") & (lcp["metric"] == "val_incremental_r2")]

    sizes = sorted(lc["train_size"].unique())

    # 1. Absolute R^2 across train sizes
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.6), sharex=True, constrained_layout=True)
    for ax, sc in zip(axes.flat, SCENARIOS):
        for m in METHODS:
            sub = lc[(lc["scenario"] == sc) & (lc["method"] == m)].sort_values("train_size")
            ax.errorbar(
                sub["train_size"],
                sub["val_incremental_r2_mean"],
                yerr=sub["val_incremental_r2_se"],
                marker="o",
                capsize=3,
                linewidth=1.8,
                label=METHOD_LABELS[m],
                color=METHOD_COLORS[m],
            )
        ax.set_title(SCENARIO_TITLES[sc], fontsize=10.5, fontweight="bold")
        ax.set_xticks(sizes)
        ax.grid(alpha=0.25)
    axes[0, 0].set_ylabel("Validation incremental $R^2$ (mean ± SE)")
    axes[1, 0].set_ylabel("Validation incremental $R^2$ (mean ± SE)")
    axes[1, 0].set_xlabel("Nested training subset size ($n_{\\mathrm{train}}$)")
    axes[1, 1].set_xlabel("Nested training subset size ($n_{\\mathrm{train}}$)")
    axes[0, 0].legend(fontsize=8.5, frameon=True)
    fig.suptitle("Stage 2 Nested Sample-Size Learning Curves (10 Replicates, Fixed Validation Split)",
                 fontsize=11.5, fontweight="bold")
    out_abs = out_dir / "learning_curves_sample_size.png"
    fig.savefig(out_abs, dpi=220, bbox_inches="tight")
    plt.close(fig)

    # 2. Paired contrast learning curves (personalization & reuse)
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.6), sharex=True, constrained_layout=True)
    contrast_specs = [
        ("stage2_moe_minus_multiprs", "MoE − MultiPRS (personalization)", "#2b6cb0", "o"),
        ("stage2_moe_minus_genotype_ridge", "MoE − Genotype ridge (reuse)", "#c53030", "s"),
        ("multiprs_minus_genotype_ridge", "MultiPRS − Genotype ridge", "#d69e2e", "^"),
    ]
    for ax, sc in zip(axes.flat, SCENARIOS):
        for ckey, label, color, marker in contrast_specs:
            sub = lcp[(lcp["scenario"] == sc) & (lcp["contrast"] == ckey)].sort_values("train_size")
            ax.errorbar(
                sub["train_size"],
                sub["mean_diff"],
                yerr=sub["se"],
                marker=marker,
                capsize=3,
                linewidth=1.8,
                label=label,
                color=color,
            )
        ax.axhline(0.0, color="#222222", linewidth=0.9, linestyle="--")
        ax.set_title(SCENARIO_TITLES[sc], fontsize=10.5, fontweight="bold")
        ax.set_xticks(sizes)
        ax.grid(alpha=0.25)
    axes[0, 0].set_ylabel("Paired $\\Delta$ validation incremental $R^2$ (mean ± SE)")
    axes[1, 0].set_ylabel("Paired $\\Delta$ validation incremental $R^2$ (mean ± SE)")
    axes[1, 0].set_xlabel("Nested training subset size ($n_{\\mathrm{train}}$)")
    axes[1, 1].set_xlabel("Nested training subset size ($n_{\\mathrm{train}}$)")
    axes[0, 0].legend(fontsize=8.3, frameon=True)
    fig.suptitle("Stage 2 Paired Learning Curves: Where Personalization & Score Reuse Pay Off",
                 fontsize=11.5, fontweight="bold")
    out_paired = out_dir / "learning_curves_paired_contrasts.png"
    fig.savefig(out_paired, dpi=220, bbox_inches="tight")
    plt.close(fig)

    return out_abs, out_paired


def plot_em_diagnostics(stage2_root: Path, out_dir: Path) -> Path:
    """Plot unpenalized EM log-likelihood traces and validation gate entropy across replicates."""
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.1), constrained_layout=True)

    # Panel A: Relative log-likelihood gain (LL_t - LL_0) across 10 replicates at n=2000
    ax = axes[0]
    for sc, color in [
        ("shared_effects", "#2b6cb0"),
        ("ancestry_dependent", "#dd6b20"),
        ("locus_varying", "#2f855a"),
        ("nonlinear_link", "#805ad5"),
    ]:
        curves = []
        for r in range(10):
            ll = pd.read_csv(stage2_root / sc / f"rep_{r}" / "moe_training_loglik.csv")["training_log_likelihood"].to_numpy()
            curves.append(ll - ll[0])
        max_len = max(len(c) for c in curves)
        mat = np.full((len(curves), max_len), np.nan)
        for i, c in enumerate(curves):
            mat[i, : len(c)] = c
            mat[i, len(c) :] = c[-1]
        mean_c = np.nanmean(mat, axis=0)
        se_c = np.nanstd(mat, axis=0, ddof=1) / np.sqrt(len(curves))
        iters = np.arange(max_len)
        ax.plot(iters, mean_c, label=SCENARIO_TITLES[sc], color=color, linewidth=1.8)
        ax.fill_between(iters, mean_c - se_c, mean_c + se_c, color=color, alpha=0.15)
    ax.set_xlabel("EM iteration")
    ax.set_ylabel("Unpenalized training log-likelihood gain ($\\ell_t - \\ell_0$)")
    ax.set_title("(a) EM training log-likelihood traces ($n=2{,}000$, mean ± SE)", fontsize=10, fontweight="bold")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.2, frameon=True)

    # Panel B: Validation gate entropy across scenarios and train sizes
    ax = axes[1]
    diags = pd.read_csv(stage2_root / "summary" / "moe_fitting_diagnostics_all.csv")
    for sc, color in [
        ("shared_effects", "#2b6cb0"),
        ("ancestry_dependent", "#dd6b20"),
        ("locus_varying", "#2f855a"),
        ("nonlinear_link", "#805ad5"),
    ]:
        grp = diags[diags["scenario"] == sc].groupby("train_size")["gate_val_mean_entropy"]
        sizes = grp.mean().index.to_numpy()
        means = grp.mean().to_numpy()
        ses = (grp.std(ddof=1) / np.sqrt(grp.count())).to_numpy()
        ax.errorbar(sizes, means, yerr=ses, marker="o", capsize=3, linewidth=1.8, label=SCENARIO_TITLES[sc], color=color)
    ax.axhline(np.log(5.0), color="#444444", linestyle=":", linewidth=1.0, label="Uniform mixture ($\\ln 5 = 1.61$)")
    ax.set_xlabel("Training subset size ($n_{\\mathrm{train}}$)")
    ax.set_ylabel("Mean validation gate entropy (nats)")
    ax.set_title("(b) Gate mixture diversity across sample sizes", fontsize=10, fontweight="bold")
    ax.set_xticks(sorted(diags["train_size"].unique()))
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.0, frameon=True)

    out_path = out_dir / "em_loglik_and_diagnostics.png"
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage2-root", default="outputs/stage2")
    ap.add_argument("--out", default="outputs/stage2/figures")
    ap.add_argument("--gate-replicate", type=int, default=0)
    args = ap.parse_args()

    stage2_root = Path(args.stage2_root)
    summary_dir = stage2_root / "summary"
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    paths = [
        plot_gate_weights_pc1_pc2(stage2_root, out_dir, replicate=args.gate_replicate),
        plot_baselines_n2000(summary_dir, out_dir),
        *plot_learning_curves(summary_dir, out_dir),
        plot_em_diagnostics(stage2_root, out_dir),
    ]
    for p in paths:
        print("Saved:", p)


if __name__ == "__main__":
    main()
