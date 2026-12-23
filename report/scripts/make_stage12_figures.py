"""Stage 1 and Stage 2 figures for report/report.tex, in the same style as the Stage 3 figures.

Reads only frozen outputs (outputs/stage1, outputs/stage2). Writes report/figures/.
Run:  .venv/bin/python report/scripts/make_stage12_figures.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parents[1] / "figures"
OUT.mkdir(exist_ok=True)

SCEN = ["shared_effects", "ancestry_dependent", "locus_varying", "nonlinear_link"]
LABEL = {"shared_effects": "Shared effects", "ancestry_dependent": "Ancestry-dependent",
         "locus_varying": "Locus-varying", "nonlinear_link": "Nonlinear link"}
SOURCES = ["EUR", "AFR", "EAS", "SAS", "AMR"]
N_DISC = {"EUR": "20k", "AFR": "5k", "EAS": "5k", "SAS": "3k", "AMR": "1k"}
COHORTS = ["EUR", "AFR", "EAS", "SAS", "AMR", "NAT"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
C_MULTI, C_RIDGE = "#6a4ce2", "#00b894"  # MoE - MultiPRS, MoE - genotype ridge
SEQ = LinearSegmentedColormap.from_list("seq_blue", ["#f4f8fd", "#9cc3ec", "#257de0", "#0b3d7a"])

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5, "legend.fontsize": 7.5, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK, "text.color": INK, "axes.spines.top": False,
    "axes.spines.right": False, "savefig.bbox": "tight", "savefig.dpi": 300, "pdf.fonttype": 42,
})


def fig_transfer():
    d = pd.read_csv(ROOT / "outputs/stage1/summary/transfer_all_replicates.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.05), gridspec_kw={"wspace": 0.12})
    vmax = 0.24
    for ax, sc in zip(axes, ["shared_effects", "ancestry_dependent"]):
        s = d[d.scenario == sc]
        g = s.groupby(["source_pop", "eval_cohort"]).incremental_r2
        mean = g.mean().unstack().loc[SOURCES, COHORTS]
        se = (g.std(ddof=1) / np.sqrt(g.count())).unstack().loc[SOURCES, COHORTS]
        ax.imshow(mean.values, cmap=SEQ, vmin=0, vmax=vmax, aspect="auto")
        for i in range(len(SOURCES)):
            for j in range(len(COHORTS)):
                v = mean.values[i, j]
                col = "white" if v > 0.11 else INK
                ax.text(j, i, f"{v:.3f}\n±{se.values[i, j]:.3f}", ha="center", va="center",
                        fontsize=6.4, color=col, linespacing=1.05,
                        fontweight="bold" if SOURCES[i] == COHORTS[j] else "normal")
        ax.set_xticks(range(len(COHORTS)), COHORTS)
        ax.set_yticks(range(len(SOURCES)), [f"{p} ({N_DISC[p]})" for p in SOURCES])
        ax.tick_params(length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_xlabel("Transfer cohort")
        ax.set_title(f"({'a' if sc == 'shared_effects' else 'b'}) {LABEL[sc]}", loc="left")
    axes[0].set_ylabel("Source score (discovery $n$)")
    axes[1].set_yticklabels([])
    fig.savefig(OUT / "fig_stage1_transfer.pdf")
    fig.savefig(OUT / "fig_stage1_transfer.png")
    plt.close(fig)


def fig_gate():
    """Gate weights vs PC1/PC2, ancestry_dependent replicate 0, validation individuals."""
    g = pd.read_csv(ROOT / "outputs/stage2/ancestry_dependent/rep_0/validation_gate_weights.csv")
    fig, axa = plt.subplots(1, 5, figsize=(7.1, 1.5), sharex=True, sharey=True,
                            gridspec_kw={"wspace": 0.08})
    for ax, p in zip(axa, SOURCES):
        o = np.argsort(g[f"{p}_viprs"].values)
        sc = ax.scatter(g.PC1.values[o], g.PC2.values[o], c=g[f"{p}_viprs"].values[o], cmap=SEQ,
                        vmin=0, vmax=0.6, s=3.5, linewidths=0)
        ax.set_title(f"{p} expert", fontsize=8)
        ax.set_xlabel("PC1")
        ax.set_xticks([-2, 0, 2])
        ax.tick_params(length=2)
    axa[0].set_ylabel("PC2")
    cb = fig.colorbar(sc, ax=axa, fraction=0.02, pad=0.01)
    cb.set_label("Gate weight", fontsize=7.5)
    cb.outline.set_visible(False)
    fig.savefig(OUT / "fig_stage2_gate.pdf")
    fig.savefig(OUT / "fig_stage2_gate.png")
    plt.close(fig)


def fig_sweep():
    """Nested sample-size sweep: paired validation contrasts MoE - MultiPRS and MoE - ridge."""
    m = pd.read_csv(ROOT / "outputs/stage2/summary/metrics_all_runs.csv")
    sizes = [250, 500, 1000, 2000]
    fig, axb = plt.subplots(1, 4, figsize=(7.1, 1.65), gridspec_kw={"wspace": 0.38})
    for ax, scn in zip(axb, SCEN):
        for base, col, lab in [("multiprs", C_MULTI, "MoE $-$ MultiPRS (personalization)"),
                               ("genotype_ridge", C_RIDGE, "MoE $-$ genotype ridge (reuse vs. refitting)")]:
            mu, se = [], []
            for n in sizes:
                s = m[(m.scenario == scn) & (m.train_size == n)]
                a = s[s.method == "stage2_moe"].set_index("replicate").val_incremental_r2
                b = s[s.method == base].set_index("replicate").val_incremental_r2
                dlt = (a - b.loc[a.index]).values
                mu.append(dlt.mean())
                se.append(dlt.std(ddof=1) / np.sqrt(len(dlt)))
            mu, se = np.array(mu), np.array(se)
            ax.plot(sizes, mu, "-o", color=col, lw=1.8, ms=3.5, label=lab)
            ax.fill_between(sizes, mu - se, mu + se, color=col, alpha=0.15, lw=0)
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_xscale("log")
        ax.set_xticks(sizes, ["250", "500", "1k", "2k"])
        ax.minorticks_off()
        ax.grid(color=GRID, lw=0.6)
        ax.set_title(LABEL[scn], fontsize=8)
        ax.set_xlabel("Training size")
    axb[0].set_ylabel(r"Validation $\Delta R^2$")
    h, l = axb[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False)
    fig.savefig(OUT / "fig_stage2_sweep.pdf")
    fig.savefig(OUT / "fig_stage2_sweep.png")
    plt.close(fig)


if __name__ == "__main__":
    fig_transfer()
    fig_gate()
    fig_sweep()
    print("written to", OUT)
