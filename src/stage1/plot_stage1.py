"""Generate publication-ready Stage 1 portability figures from saved summaries.

Reads strictly from outputs/stage1/summary/ (no model refitting).

Usage:
    .venv/bin/python src/stage1/plot_stage1.py --summary outputs/stage1/summary --out outputs/stage1/figures
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SOURCES = ["EUR", "AFR", "EAS", "SAS", "AMR"]
SCENARIOS = ["shared_effects", "ancestry_dependent", "locus_varying", "nonlinear_link"]
SCENARIO_TITLES = {
    "shared_effects": "Shared effects ($r_g = 1.0$)",
    "ancestry_dependent": "Ancestry-dependent ($r_g = 0.25$)",
    "locus_varying": "Locus-varying ($r_g = 0.97 / 0.10$)",
    "nonlinear_link": "Non-linear link ($r_g = 0.95$)",
}
COHORT_N = {"EUR": "20k", "AFR": "5k", "EAS": "5k", "SAS": "3k", "AMR": "1k"}


def _draw_heatmap(ax, mean_df: pd.DataFrame, se_df: pd.DataFrame, title: str, vmax: float):
    vals = mean_df.to_numpy(dtype=float)
    ses = se_df.to_numpy(dtype=float)
    im = ax.imshow(vals, cmap="YlGnBu", vmin=0.0, vmax=vmax, aspect="auto")

    ax.set_xticks(np.arange(len(mean_df.columns)))
    ax.set_xticklabels(mean_df.columns, fontsize=9)
    ax.set_yticks(np.arange(len(mean_df.index)))
    ax.set_yticklabels([f"{p} ({COHORT_N[p]})" for p in mean_df.index], fontsize=9)
    ax.set_title(title, fontsize=10.5, fontweight="bold", pad=8)
    ax.set_xlabel("Evaluation transfer cohort", fontsize=9.5)
    ax.set_ylabel("Discovery source PRS (n)", fontsize=9.5)

    for i in range(vals.shape[0]):
        for j in range(vals.shape[1]):
            v = vals[i, j]
            s = ses[i, j]
            color = "white" if v > 0.55 * vmax else "#111111"
            weight = "bold" if mean_df.index[i] == mean_df.columns[j] else "normal"
            ax.text(
                j,
                i,
                f"{v:.3f}\n±{s:.3f}",
                ha="center",
                va="center",
                color=color,
                fontsize=7.8,
                fontweight=weight,
            )
    return im


def plot_shared_vs_ancestry(summary_dir: Path, out_dir: Path) -> Path:
    """Side-by-side 5x6 transfer matrices for shared_effects vs ancestry_dependent."""
    pairs = []
    vmax = 0.0
    for sc in ["shared_effects", "ancestry_dependent"]:
        m = pd.read_csv(summary_dir / f"transfer_all_mean_{sc}.csv", index_col=0)
        s = pd.read_csv(summary_dir / f"transfer_all_se_{sc}.csv", index_col=0)
        pairs.append((sc, m, s))
        vmax = max(vmax, float(m.to_numpy().max()))

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3), constrained_layout=True)
    for ax, (sc, m, s) in zip(axes, pairs):
        im = _draw_heatmap(ax, m, s, SCENARIO_TITLES[sc], vmax=vmax)
    axes[1].set_ylabel("")

    cbar = fig.colorbar(im, ax=axes, shrink=0.88, pad=0.02)
    cbar.set_label("Incremental $R^2$ above age & sex (mean ± SE, 10 replicates)", fontsize=9)
    fig.suptitle("Stage 1 Cross-Ancestry PRS Portability: Shared Effects vs. Ancestry-Dependent Effects",
                 fontsize=11.5, fontweight="bold")

    out_path = out_dir / "transfer_heatmaps_shared_vs_ancestry.png"
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_all_scenarios(summary_dir: Path, out_dir: Path) -> Path:
    """2x2 grid of 5x6 transfer matrices across all four scenarios."""
    data = []
    vmax = 0.0
    for sc in SCENARIOS:
        m = pd.read_csv(summary_dir / f"transfer_all_mean_{sc}.csv", index_col=0)
        s = pd.read_csv(summary_dir / f"transfer_all_se_{sc}.csv", index_col=0)
        data.append((sc, m, s))
        vmax = max(vmax, float(m.to_numpy().max()))

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.2), constrained_layout=True)
    for idx, (ax, (sc, m, s)) in enumerate(zip(axes.flat, data)):
        im = _draw_heatmap(ax, m, s, SCENARIO_TITLES[sc], vmax=vmax)
        if idx % 2 == 1:
            ax.set_ylabel("")
        if idx < 2:
            ax.set_xlabel("")

    cbar = fig.colorbar(im, ax=axes, shrink=0.9, pad=0.02)
    cbar.set_label("Incremental $R^2$ above age & sex (mean ± SE, 10 replicates)", fontsize=9.5)
    fig.suptitle("Stage 1 Transfer Matrices Across All Four Scenarios",
                 fontsize=12, fontweight="bold")

    out_path = out_dir / "transfer_heatmaps_all_scenarios.png"
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_portability_summary(summary_dir: Path, out_dir: Path) -> Path:
    """Two-panel summary: (a) key portability contrasts; (b) AMR & NAT transfer by source."""
    contrasts = pd.read_csv(summary_dir / "portability_contrasts.csv")
    sub = contrasts[contrasts["replicate_subset"] == "all_replicates"]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2), constrained_layout=True)

    # Panel A: shared_effects vs ancestry_dependent key metrics
    ax = axes[0]
    metrics = [
        ("diag_EUR_in_EUR", "EUR → EUR"),
        ("EUR_in_AFR", "EUR → AFR"),
        ("mean_diagonal_5pops", "Mean\ndiagonal"),
        ("mean_offdiagonal_all", "Mean\noff-diag"),
        ("best_source_in_NAT", "Best → NAT"),
    ]
    x = np.arange(len(metrics))
    width = 0.36
    for offset, sc, label, color in [
        (-width / 2, "shared_effects", "Shared effects ($r_g=1$)", "#2b6cb0"),
        (width / 2, "ancestry_dependent", "Ancestry-dependent ($r_g=0.25$)", "#dd6b20"),
    ]:
        means, ses = [], []
        for m_key, _ in metrics:
            row = sub[(sub["scenario"] == sc) & (sub["metric"] == m_key)].iloc[0]
            means.append(row["mean"])
            ses.append(row["se"])
        ax.bar(x + offset, means, width, yerr=ses, capsize=3, label=label, color=color, alpha=0.9)

    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in metrics], fontsize=9)
    ax.set_ylabel("Incremental $R^2$ (mean ± SE, 10 replicates)", fontsize=9.5)
    ax.set_title("(a) LD/MAF mismatch vs. effect divergence", fontsize=10.5, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8.5, frameon=True)

    # Panel B: Admixed AMR and missing NAT transfer by source PRS
    ax = axes[1]
    m_sh = pd.read_csv(summary_dir / "transfer_all_mean_shared_effects.csv", index_col=0)
    s_sh = pd.read_csv(summary_dir / "transfer_all_se_shared_effects.csv", index_col=0)
    m_ad = pd.read_csv(summary_dir / "transfer_all_mean_ancestry_dependent.csv", index_col=0)
    s_ad = pd.read_csv(summary_dir / "transfer_all_se_ancestry_dependent.csv", index_col=0)

    x2 = np.arange(len(SOURCES))
    w2 = 0.2
    specs = [
        (-1.5 * w2, m_sh["AMR"], s_sh["AMR"], "AMR cohort (shared)", "#2b6cb0"),
        (-0.5 * w2, m_ad["AMR"], s_ad["AMR"], "AMR cohort (anc-dep)", "#dd6b20"),
        (0.5 * w2, m_sh["NAT"], s_sh["NAT"], "NAT cohort (shared)", "#63b3ed"),
        (1.5 * w2, m_ad["NAT"], s_ad["NAT"], "NAT cohort (anc-dep)", "#f6ad55"),
    ]
    for off, mv, sv, label, color in specs:
        ax.bar(
            x2 + off,
            [mv.loc[p] for p in SOURCES],
            w2,
            yerr=[sv.loc[p] for p in SOURCES],
            capsize=2.5,
            label=label,
            color=color,
            alpha=0.92,
        )
    ax.set_xticks(x2)
    ax.set_xticklabels([f"{p}\n({COHORT_N[p]})" for p in SOURCES], fontsize=9)
    ax.set_xlabel("Discovery source PRS (n)", fontsize=9.5)
    ax.set_ylabel("Incremental $R^2$ (mean ± SE, 10 replicates)", fontsize=9.5)
    ax.set_title("(b) Discovery size vs. ancestry match (AMR & NAT)", fontsize=10.5, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8, ncol=2, frameon=True)

    out_path = out_dir / "portability_summary.png"
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--summary", default="outputs/stage1/summary", help="Stage 1 summary directory.")
    ap.add_argument("--out", default="outputs/stage1/figures", help="Output directory for figures.")
    args = ap.parse_args()

    summary_dir = Path(args.summary)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    paths = [
        plot_shared_vs_ancestry(summary_dir, out_dir),
        plot_all_scenarios(summary_dir, out_dir),
        plot_portability_summary(summary_dir, out_dir),
    ]
    for p in paths:
        print("Saved:", p)


if __name__ == "__main__":
    main()
