"""Stage 3 figures and headline numbers for report/report.tex.

Reads only the frozen Stage 3 outputs (outputs/stage3/<scenario>/rep_<r>/<controller>/cv_results.json).
Headline subset: the 36 non-development replicates (reps 1-9), scored on the candidate each
controller *proposed* from training CV, before the validation confirmation step.

Run:  .venv/bin/python report/scripts/make_stage3_figures.py
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
S3 = ROOT / "outputs" / "stage3"
OUT = Path(__file__).resolve().parents[1] / "figures"
OUT.mkdir(exist_ok=True)

SCEN = ["shared_effects", "ancestry_dependent", "locus_varying", "nonlinear_link"]
LABEL = {"pooled": "All scenarios", "shared_effects": "Shared effects",
         "ancestry_dependent": "Ancestry-dependent", "locus_varying": "Locus-varying",
         "nonlinear_link": "Nonlinear link"}
CTRL = ["qwen_agent", "random_search"]
NAME = {"qwen_agent": "Qwen agent", "random_search": "Random search"}
COLOR = {"qwen_agent": "#257de0", "random_search": "#f47230"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
BUDGET = 12

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5, "legend.fontsize": 7.5, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK, "text.color": INK, "axes.spines.top": False,
    "axes.spines.right": False, "savefig.bbox": "tight", "savefig.dpi": 300, "pdf.fonttype": 42,
})


def load():
    rows, curves = [], {}
    for sc in SCEN:
        for r in range(10):
            for c in CTRL:
                cv = json.loads((S3 / sc / f"rep_{r}" / c / "cv_results.json").read_text())
                base, prop, sel = cv["baseline_name"], cv["proposed"], cv["selected"]
                conf = cv["confirmation"]
                ex = [e for e in cv["experiments"] if e.get("ok") and not e.get("cached")]
                b_oof = next(e for e in ex if e["name"] == base)["oof_incremental_r2"]
                p_oof = next(e for e in ex if e["name"] == prop)["oof_incremental_r2"]
                gains = np.array([e["oof_incremental_r2"] - b_oof for e in ex])
                best = np.maximum.accumulate(gains)
                curves[(sc, r, c)] = np.concatenate([best, np.full(BUDGET - len(best), best[-1])])
                rows.append(dict(
                    scenario=sc, rep=r, ctrl=c, dev=(r == 0), proposed=prop, selected=sel,
                    val_gain=conf[prop]["validation_incremental_r2"] - conf[base]["validation_incremental_r2"],
                    val_gain_post=conf[sel]["validation_incremental_r2"] - conf[base]["validation_incremental_r2"],
                    cv_gain=p_oof - b_oof, n_evals=len(ex),
                    spline_proposed="monotone_spline" in prop, kept_stage2=(prop == base),
                ))
    return pd.DataFrame(rows), curves


def mse(x):
    x = np.asarray(x, float)
    return x.mean(), x.std(ddof=1) / np.sqrt(len(x))


def paired(df, col, a, b):
    A = df[df.ctrl == a].set_index(["scenario", "rep"])[col]
    B = df[df.ctrl == b].set_index(["scenario", "rep"])[col]
    return A - B.loc[A.index]


def subsets(df):
    yield "pooled", df
    for sc in SCEN:
        yield sc, df[df.scenario == sc]


def fig_gains(df):
    groups = list(subsets(df))
    y = np.arange(len(groups))[::-1].astype(float)
    y[0] += 0.35  # small gap under the pooled row
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.1, 2.45), sharey=True,
                                   gridspec_kw={"width_ratios": [1.35, 1], "wspace": 0.08})
    for i, (key, sub) in enumerate(groups):
        for j, c in enumerate(CTRL):
            yy = y[i] + (0.14 if j == 0 else -0.14)
            m, s = mse(sub[sub.ctrl == c].val_gain)
            mcv, _ = mse(sub[sub.ctrl == c].cv_gain)
            ax1.errorbar(m, yy, xerr=s, fmt="o", ms=5, color=COLOR[c], elinewidth=1.4, capsize=0,
                         label=f"{NAME[c]} (validation)" if i == 0 else None, zorder=3)
            ax1.plot(mcv, yy, "o", ms=5, mfc="white", mec=COLOR[c], mew=1.3, zorder=2,
                     label=f"{NAME[c]} (training CV)" if i == 0 else None)
        m, s = mse(paired(sub, "val_gain", "qwen_agent", "random_search"))
        ax2.errorbar(m, y[i], xerr=s, fmt="o", ms=5, color=INK, elinewidth=1.4, capsize=0, zorder=3)
    for ax in (ax1, ax2):
        ax.axvline(0, color=INK2, lw=0.8)
        ax.grid(axis="x", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
    ax2.set_xticks([0, 0.002, 0.004, 0.006])
    ax1.set_yticks(y, [LABEL[k] + (" (n=36)" if k == "pooled" else " (n=9)") for k, _ in groups])
    ax1.set_xlabel(r"Gain in incremental $R^2$ over Stage 2")
    ax2.set_xlabel(r"Qwen $-$ random search, validation $\Delta R^2$")
    ax1.set_title("(a) Each controller vs. the Stage 2 incumbent", loc="left")
    ax2.set_title("(b) Head-to-head", loc="left")
    h, l = ax1.get_legend_handles_labels()
    order = [l.index(f"{NAME[c]} ({kind})") for kind in ("validation", "training CV") for c in CTRL]
    ax1.legend([h[i] for i in order], [l[i] for i in order], loc="lower center",
               bbox_to_anchor=(0.5, 1.13), ncol=2, frameon=False, handletextpad=0.3, columnspacing=1.0)
    fig.savefig(OUT / "fig_stage3_gains.pdf")
    fig.savefig(OUT / "fig_stage3_gains.png")
    plt.close(fig)


def fig_search(df, curves):
    nd = df[~df.dev]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.1, 2.35),
                                   gridspec_kw={"width_ratios": [1.1, 1], "wspace": 0.32})
    k = np.arange(1, BUDGET + 1)
    for c in CTRL:
        M = np.array([curves[(sc, r, c)] for sc, r in nd[nd.ctrl == c][["scenario", "rep"]].values])
        m, s = M.mean(0), M.std(0, ddof=1) / np.sqrt(len(M))
        ax1.plot(k, m, color=COLOR[c], lw=2)
        ax1.text(11.8, m[-1] + 0.00025, NAME[c], color=INK, fontsize=7.5, ha="right", va="bottom")
        ax1.fill_between(k, m - s, m + s, color=COLOR[c], alpha=0.15, lw=0)
    stop = nd[nd.ctrl == "qwen_agent"].n_evals.mean()
    ax1.axvline(stop, color=COLOR["qwen_agent"], lw=0.8, ls=":")
    ax1.text(stop + 0.15, 0.0002, f"Qwen stops here\non average ({stop:.1f})", color=INK2, fontsize=7, va="bottom")
    ax1.set_xlabel("Candidates evaluated (1 = Stage 2 baseline)")
    ax1.set_ylabel(r"Best training-CV $\Delta R^2$ so far")
    ax1.set_xticks([1, 3, 6, 9, 12])
    ax1.set_xlim(1, 12)
    ax1.set_ylim(bottom=0)
    ax1.grid(color=GRID, lw=0.6)
    ax1.set_title("(a) Search progress on 3-fold training CV", loc="left")

    x = np.arange(len(SCEN))
    w = 0.36
    for j, c in enumerate(CTRL):
        cnt = [nd[(nd.ctrl == c) & (nd.scenario == sc)].spline_proposed.sum() for sc in SCEN]
        bars = ax2.bar(x + (j - 0.5) * (w + 0.02), cnt, w, color=COLOR[c], label=NAME[c])
        ax2.bar_label(bars, padding=1.5, fontsize=7, color=INK)
    ax2.set_xticks(x, ["Shared\neffects", "Ancestry-\ndependent", "Locus-\nvarying", "Nonlinear\nlink"])
    ax2.set_ylim(0, 9.8)
    ax2.set_yticks([0, 3, 6, 9])
    ax2.set_ylabel("Runs proposing a monotone spline (of 9)")
    ax2.grid(axis="y", color=GRID, lw=0.6)
    ax2.set_axisbelow(True)
    ax2.tick_params(axis="x", length=0)
    ax2.legend(frameon=False, loc="upper left")
    ax2.set_title("(b) Which link each controller proposed", loc="left")
    fig.savefig(OUT / "fig_stage3_search.pdf")
    fig.savefig(OUT / "fig_stage3_search.png")
    plt.close(fig)


def numbers(df):
    nd = df[~df.dev]
    out = {}
    for key, sub in subsets(nd):
        d = {}
        for c in CTRL:
            s = sub[sub.ctrl == c]
            d[c] = {"val_gain": mse(s.val_gain), "val_gain_post": mse(s.val_gain_post),
                    "cv_gain": mse(s.cv_gain), "spline_proposed": int(s.spline_proposed.sum()),
                    "kept_stage2": int(s.kept_stage2.sum()),
                    "fell_back": int((s.proposed != s.selected).sum()), "n_evals": mse(s.n_evals)}
        q_r = paired(sub, "val_gain", "qwen_agent", "random_search")
        d["qwen_minus_random"] = {"mean_se": mse(q_r), "wins": int((q_r > 1e-9).sum()),
                                  "losses": int((q_r < -1e-9).sum()), "n": int(len(q_r))}
        d["qwen_minus_random_post"] = mse(paired(sub, "val_gain_post", "qwen_agent", "random_search"))
        out[key] = d
    (OUT / "stage3_numbers.json").write_text(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    df, curves = load()
    fig_gains(df[~df.dev])
    fig_search(df, curves)
    nums = numbers(df)
    p = nums["pooled"]
    print(json.dumps(p, indent=1))
    for sc in SCEN:
        print(sc, nums[sc]["qwen_minus_random"])
