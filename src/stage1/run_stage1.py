"""Stage 1 batch runner: frozen block-LD VIPRS fitting, scoring, and transfer analysis.

Fits the five discovery source PRS (EUR, AFR, EAS, SAS, AMR) strictly from
discovery summary statistics and ancestry-specific LD matrices (never touching
target training, validation, or test phenotypes).

Target cohort standardization (genotypes and resulting scores) is learned on
target TRAINING individuals only (split == 0) and reused unchanged on
validation (split == 1) and test (split == 2).

Transfer assessment evaluates each source PRS on the six separate Stage 1
transfer cohorts (AFR, EUR, SAS, EAS, NAT, admixed AMR; 1,500 individuals each)
using incremental R^2 above ONLY the covariates provided in eval_genotypes.npz
(age and sex; never target-cohort covariates).

Usage:
    .venv/bin/python src/stage1/run_stage1.py
    .venv/bin/python src/stage1/run_stage1.py --scenarios shared_effects ancestry_dependent --out outputs/stage1
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from harness import Dataset, SCENARIOS
from models import incremental_r2
from prsdata import n_replicates
from src.stage1.viprs import VIPRSResult, fit_viprs

SOURCES = ["EUR", "AFR", "EAS", "SAS", "AMR"]
EVAL_COVARIATES = ["age", "sex"]

FROZEN_VIPRS_CONFIG = {
    "estimator": "block_ld_viprs_precision",
    "h2": 0.6,
    "pi_init": 0.01,
    "max_iter": 200,
    "tol": 1e-7,
    "pi_bounds": [1e-4, 0.5],
    "min_sigma_b2": 1e-8,
    "track_elbo": True,
}


def _check_alignment(d: Dataset) -> None:
    """Verify variant count, block map, and LD shapes/diagonals before fitting."""
    m = d.dosage.shape[1]
    if len(d.block_of_snp) != m:
        raise ValueError(f"block_of_snp length {len(d.block_of_snp)} != dosage variants {m}")
    for pop in SOURCES:
        s = d.sumstats(pop)
        R = d.ld(pop)
        if len(s["beta"]) != m or R.shape != (m, m):
            raise ValueError(f"{pop}: shape mismatch beta={len(s['beta'])}, R={R.shape}, M={m}")
        if not np.all(np.isfinite(s["beta"])) or not np.all(np.isfinite(R)):
            raise ValueError(f"{pop}: non-finite values in summary stats or LD")
        if not np.allclose(np.diag(R), 1.0, atol=1e-5):
            raise ValueError(f"{pop}: LD diagonal deviates from 1.0")


def fit_sources_replicate(d: Dataset) -> tuple[dict[str, VIPRSResult], dict[str, float]]:
    """Fit all five source VIPRS models for a single scenario/replicate."""
    _check_alignment(d)
    results: dict[str, VIPRSResult] = {}
    runtimes_ms: dict[str, float] = {}
    for pop in SOURCES:
        s = d.sumstats(pop)
        R = d.ld(pop)
        t0 = time.perf_counter()
        res = fit_viprs(
            beta_marginal=s["beta"],
            R=R,
            n=s["n"],
            block_of_snp=s["block_of_snp"],
            h2=FROZEN_VIPRS_CONFIG["h2"],
            pi_init=FROZEN_VIPRS_CONFIG["pi_init"],
            max_iter=FROZEN_VIPRS_CONFIG["max_iter"],
            tol=FROZEN_VIPRS_CONFIG["tol"],
            pi_bounds=tuple(FROZEN_VIPRS_CONFIG["pi_bounds"]),
            min_sigma_b2=FROZEN_VIPRS_CONFIG["min_sigma_b2"],
            track_elbo=FROZEN_VIPRS_CONFIG["track_elbo"],
        )
        runtimes_ms[pop] = (time.perf_counter() - t0) * 1000.0
        results[pop] = res
    return results, runtimes_ms


def score_target_cohort(
    d: Dataset, results: dict[str, VIPRSResult]
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Score target individuals using training-only genotype and score scaling."""
    x = d.dosage.astype(np.float64)
    train_idx = d.idx_train

    geno_mean = x[train_idx].mean(axis=0)
    geno_sd = x[train_idx].std(axis=0)
    geno_sd[geno_sd < 1e-8] = 1.0
    x_std = (x - geno_mean) / geno_sd

    W = np.vstack([results[pop].weights for pop in SOURCES])  # (5, M)
    raw_scores = x_std @ W.T  # (N, 5)

    score_mean = raw_scores[train_idx].mean(axis=0)
    score_sd = raw_scores[train_idx].std(axis=0)
    score_sd[score_sd < 1e-8] = 1.0
    std_scores = (raw_scores - score_mean) / score_sd

    if not np.all(np.isfinite(std_scores)):
        raise ValueError(f"Non-finite target scores for {d.scenario} rep {d.replicate}")

    frame = pd.DataFrame(std_scores, columns=[f"{pop}_viprs" for pop in SOURCES])
    frame.insert(0, "iid", np.arange(len(std_scores), dtype=np.int64))
    norm_params = {
        "genotype_mean": geno_mean,
        "genotype_sd": geno_sd,
        "score_mean": score_mean,
        "score_sd": score_sd,
    }
    return frame, norm_params


def evaluate_transfer_matrix(d: Dataset, results: dict[str, VIPRSResult]) -> pd.DataFrame:
    """Compute 5x6 transfer incremental R^2 above transfer-cohort age & sex only."""
    eval_pops = d.eval_populations
    table = pd.DataFrame(index=SOURCES, columns=eval_pops, dtype=np.float64)
    for ep in eval_pops:
        ev = d.eval_cohort(ep)
        # eval_cohort provides exactly two covariates: age and sex.
        if ev["covariates"].shape[1] != 2:
            raise ValueError(f"Expected 2 transfer covariates (age, sex), got {ev['covariates'].shape}")
        X = ev["dosage"].astype(np.float64)
        X = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-9)
        y = ev["y"]
        C = ev["covariates"]
        for sp in SOURCES:
            table.loc[sp, ep] = float(incremental_r2(y, X @ results[sp].weights, C))
    return table


def export_replicate(
    d: Dataset,
    results: dict[str, VIPRSResult],
    runtimes_ms: dict[str, float],
    target_scores: pd.DataFrame,
    norm_params: dict[str, np.ndarray],
    transfer_df: pd.DataFrame,
    rep_dir: Path,
) -> list[dict]:
    """Write per-replicate weights, posterior parameters, scores, transfer table, diagnostics."""
    rep_dir.mkdir(parents=True, exist_ok=True)

    target_scores.to_csv(rep_dir / "target_scores.csv", index=False)
    transfer_df.to_csv(rep_dir / "transfer_matrix.csv")

    np.savez_compressed(
        rep_dir / "source_weights.npz",
        populations=np.array(SOURCES),
        weights=np.vstack([results[p].weights for p in SOURCES]),
        mu=np.vstack([results[p].mu for p in SOURCES]),
        tau_star=np.vstack([results[p].tau_star for p in SOURCES]),
        gamma=np.vstack([results[p].gamma for p in SOURCES]),
        tau_eps=np.array([results[p].tau_eps for p in SOURCES], dtype=np.float64),
        tau_beta=np.array([results[p].tau_beta for p in SOURCES], dtype=np.float64),
        pi=np.array([results[p].pi for p in SOURCES], dtype=np.float64),
        n_iter=np.array([results[p].n_iter for p in SOURCES], dtype=np.int32),
        converged=np.array([results[p].converged for p in SOURCES], dtype=bool),
        max_delta=np.array([results[p].max_delta for p in SOURCES], dtype=np.float64),
        elbo_monotonic=np.array([results[p].elbo_monotonic for p in SOURCES], dtype=bool),
        genotype_mean=norm_params["genotype_mean"],
        genotype_sd=norm_params["genotype_sd"],
        score_mean=norm_params["score_mean"],
        score_sd=norm_params["score_sd"],
    )

    diag_rows: list[dict] = []
    pi_hi = FROZEN_VIPRS_CONFIG["pi_bounds"][1]
    pi_lo = FROZEN_VIPRS_CONFIG["pi_bounds"][0]
    for p in SOURCES:
        res = results[p]
        row = {
            "scenario": d.scenario,
            "replicate": int(d.replicate),
            "pop": p,
            "n_discovery": int(d.sumstats(p)["n"]),
            "n_iter": int(res.n_iter),
            "converged": bool(res.converged),
            "max_delta": float(res.max_delta),
            "elbo_monotonic": bool(res.elbo_monotonic),
            "elbo_initial": float(res.elbo_trace[0]) if len(res.elbo_trace) else float("nan"),
            "elbo_final": float(res.elbo_trace[-1]) if len(res.elbo_trace) else float("nan"),
            "pi": float(res.pi),
            "tau_beta": float(res.tau_beta),
            "sigma_b2": float(1.0 / res.tau_beta),
            "pi_upper_bound_active": bool(abs(res.pi - pi_hi) <= 1e-12),
            "pi_lower_bound_active": bool(abs(res.pi - pi_lo) <= 1e-12),
            "runtime_ms": float(runtimes_ms[p]),
        }
        diag_rows.append(row)

    payload = {
        "scenario": d.scenario,
        "replicate": int(d.replicate),
        "viprs_config": FROZEN_VIPRS_CONFIG,
        "target_normalization": "training split only (split == 0), applied unchanged to val and test",
        "transfer_covariates": EVAL_COVARIATES,
        "fits": diag_rows,
    }
    (rep_dir / "fit_diagnostics.json").write_text(json.dumps(payload, indent=2) + "\n")
    return diag_rows


def _mean_se(vals: np.ndarray) -> tuple[float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    mean = float(arr.mean())
    se = float(arr.std(ddof=1) / np.sqrt(len(arr))) if len(arr) > 1 else float("nan")
    return mean, se


def _build_portability_contrasts(
    transfer_long: pd.DataFrame, dev_reps: set[int]
) -> pd.DataFrame:
    """Compute paired within-replicate portability contrasts per scenario & split."""
    rows: list[dict] = []
    for scenario, sc_df in transfer_long.groupby("scenario", sort=False):
        all_reps = sorted(sc_df["replicate"].unique())
        non_dev_reps = [r for r in all_reps if r not in dev_reps]
        subsets = [
            ("all_replicates", all_reps),
            ("dev_only", [r for r in all_reps if r in dev_reps]),
            ("non_dev_only", non_dev_reps),
        ]
        for subset_name, reps in subsets:
            if not reps:
                continue
            sub = sc_df[sc_df["replicate"].isin(reps)]
            pivots = {
                r: sub[sub["replicate"] == r].pivot(
                    index="source_pop", columns="eval_cohort", values="incremental_r2"
                )
                for r in reps
            }

            def _add(metric: str, values: list[float]) -> None:
                m, se = _mean_se(np.asarray(values, dtype=np.float64))
                rows.append(
                    {
                        "scenario": scenario,
                        "replicate_subset": subset_name,
                        "n_replicates": len(values),
                        "metric": metric,
                        "mean": m,
                        "se": se,
                    }
                )

            # Diagonal (ancestry-matched) and mean off-diagonal per source
            for sp in SOURCES:
                _add(f"diag_{sp}_in_{sp}", [pivots[r].loc[sp, sp] for r in reps])
                off_cols = [c for c in pivots[reps[0]].columns if c != sp]
                _add(
                    f"offdiag_mean_{sp}",
                    [float(pivots[r].loc[sp, off_cols].mean()) for r in reps],
                )

            # Key portability metrics from project Section 4
            _add("EUR_in_AFR", [pivots[r].loc["EUR", "AFR"] for r in reps])
            _add(
                "EUR_in_AFR_over_EUR_in_EUR",
                [pivots[r].loc["EUR", "AFR"] / pivots[r].loc["EUR", "EUR"] for r in reps],
            )
            _add(
                "EUR_in_EUR_minus_EUR_in_AFR",
                [pivots[r].loc["EUR", "EUR"] - pivots[r].loc["EUR", "AFR"] for r in reps],
            )
            _add(
                "EUR_in_AMR_minus_AMR_in_AMR",
                [pivots[r].loc["EUR", "AMR"] - pivots[r].loc["AMR", "AMR"] for r in reps],
            )
            _add("EUR_in_NAT", [pivots[r].loc["EUR", "NAT"] for r in reps])
            _add("AMR_in_NAT", [pivots[r].loc["AMR", "NAT"] for r in reps])
            _add(
                "best_source_in_NAT",
                [float(pivots[r]["NAT"].max()) for r in reps],
            )
            _add(
                "mean_diagonal_5pops",
                [float(np.mean([pivots[r].loc[p, p] for p in SOURCES])) for r in reps],
            )
            _add(
                "mean_offdiagonal_all",
                [
                    float(
                        np.mean(
                            [
                                pivots[r].loc[sp, ep]
                                for sp in SOURCES
                                for ep in pivots[r].columns
                                if sp != ep
                            ]
                        )
                    )
                    for r in reps
                ],
            )
    return pd.DataFrame(rows)


def aggregate_and_save_summaries(
    diag_all: pd.DataFrame,
    transfer_long: pd.DataFrame,
    summary_dir: Path,
    dev_reps: set[int],
    total_runtime_s: float,
) -> None:
    """Save aggregated transfer matrices (mean, SE, dev vs non-dev) and diagnostics."""
    summary_dir.mkdir(parents=True, exist_ok=True)

    diag_all.to_csv(summary_dir / "fit_diagnostics_all.csv", index=False)
    nonconv = diag_all[~diag_all["converged"]].copy()
    nonconv.to_csv(summary_dir / "nonconverged_fits.csv", index=False)
    transfer_long.to_csv(summary_dir / "transfer_all_replicates.csv", index=False)

    eval_cols = list(transfer_long["eval_cohort"].drop_duplicates())
    for scenario, sc_df in transfer_long.groupby("scenario", sort=False):
        def _save_matrix(df_sub: pd.DataFrame, prefix: str) -> None:
            grp = df_sub.groupby(["source_pop", "eval_cohort"])["incremental_r2"]
            mean_df = grp.mean().unstack().reindex(index=SOURCES, columns=eval_cols)
            mean_df.to_csv(summary_dir / f"{prefix}_mean_{scenario}.csv")
            if df_sub["replicate"].nunique() > 1:
                se_df = (
                    grp.apply(lambda s: s.std(ddof=1) / np.sqrt(len(s)))
                    .unstack()
                    .reindex(index=SOURCES, columns=eval_cols)
                )
                se_df.to_csv(summary_dir / f"{prefix}_se_{scenario}.csv")
                fmt = pd.DataFrame(index=SOURCES, columns=eval_cols, dtype=str)
                for sp in SOURCES:
                    for ep in eval_cols:
                        fmt.loc[sp, ep] = f"{mean_df.loc[sp, ep]:.4f} ± {se_df.loc[sp, ep]:.4f}"
                fmt.to_csv(summary_dir / f"{prefix}_mean_se_{scenario}.csv")

        _save_matrix(sc_df, "transfer_all")
        dev_df = sc_df[sc_df["replicate"].isin(dev_reps)]
        if not dev_df.empty:
            _save_matrix(dev_df, "transfer_dev")
        non_dev_df = sc_df[~sc_df["replicate"].isin(dev_reps)]
        if not non_dev_df.empty:
            _save_matrix(non_dev_df, "transfer_nondev")

    contrasts = _build_portability_contrasts(transfer_long, dev_reps=dev_reps)
    contrasts.to_csv(summary_dir / "portability_contrasts.csv", index=False)

    meta = {
        "viprs_config": FROZEN_VIPRS_CONFIG,
        "sources": SOURCES,
        "transfer_covariates": EVAL_COVARIATES,
        "dev_replicates": sorted(dev_reps),
        "n_total_fits": int(len(diag_all)),
        "n_converged": int(diag_all["converged"].sum()),
        "n_nonconverged": int((~diag_all["converged"]).sum()),
        "n_elbo_monotonic": int(diag_all["elbo_monotonic"].sum()),
        "n_pi_upper_bound_active": int(diag_all["pi_upper_bound_active"].sum()),
        "n_pi_lower_bound_active": int(diag_all["pi_lower_bound_active"].sum()),
        "total_runtime_s": round(total_runtime_s, 2),
        "hygiene": {
            "source_fitting_uses_target_labels": False,
            "target_standardization_fit_on": "idx_train (split == 0) only",
            "transfer_assessment_uses_target_covariates": False,
            "target_val_or_test_labels_accessed": False,
        },
    }
    (summary_dir / "run_metadata.json").write_text(json.dumps(meta, indent=2) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", default="data", help="Root directory holding scenario folders.")
    ap.add_argument("--scenarios", nargs="+", default=SCENARIOS, help="Scenarios to run.")
    ap.add_argument(
        "--replicates",
        nargs="+",
        type=int,
        default=None,
        help="Optional explicit replicate indices; defaults to all replicates in each scenario.",
    )
    ap.add_argument(
        "--dev-replicates",
        nargs="+",
        type=int,
        default=[0],
        help="Replicate indices marked as development replicates in summary tables (default: 0).",
    )
    ap.add_argument("--out", default="outputs/stage1", help="Output root directory.")
    args = ap.parse_args()

    out_root = Path(args.out)
    dev_reps = set(args.dev_replicates)
    t_start = time.perf_counter()

    all_diag_rows: list[dict] = []
    all_transfer_rows: list[dict] = []

    for sc in args.scenarios:
        sc_path = os.path.join(args.data_root, sc)
        reps = args.replicates if args.replicates is not None else list(range(n_replicates(sc_path)))
        for r in reps:
            d = Dataset(sc_path, replicate=r)
            results, runtimes_ms = fit_sources_replicate(d)
            target_scores, norm_params = score_target_cohort(d, results)
            transfer_df = evaluate_transfer_matrix(d, results)

            rep_dir = out_root / sc / f"rep_{r}"
            diag_rows = export_replicate(
                d, results, runtimes_ms, target_scores, norm_params, transfer_df, rep_dir
            )
            all_diag_rows.extend(diag_rows)

            for sp in SOURCES:
                for ep in transfer_df.columns:
                    all_transfer_rows.append(
                        {
                            "scenario": sc,
                            "replicate": int(r),
                            "is_dev": bool(r in dev_reps),
                            "source_pop": sp,
                            "eval_cohort": ep,
                            "incremental_r2": float(transfer_df.loc[sp, ep]),
                        }
                    )

    total_runtime_s = time.perf_counter() - t_start
    diag_all = pd.DataFrame(all_diag_rows)
    transfer_long = pd.DataFrame(all_transfer_rows)

    summary_dir = out_root / "summary"
    aggregate_and_save_summaries(
        diag_all, transfer_long, summary_dir, dev_reps=dev_reps, total_runtime_s=total_runtime_s
    )

    # Concise console summary
    print(f"Stage 1 complete in {total_runtime_s:.2f}s -> {out_root.resolve()}")
    print(
        f"Fits: {len(diag_all)} total | "
        f"converged: {diag_all['converged'].sum()}/{len(diag_all)} | "
        f"ELBO monotonic: {diag_all['elbo_monotonic'].sum()}/{len(diag_all)} | "
        f"pi upper bound (0.5) active: {diag_all['pi_upper_bound_active'].sum()}/{len(diag_all)}"
    )
    nonconv = diag_all[~diag_all["converged"]]
    if len(nonconv) > 0:
        print("\nFlagged nonconverged fits (max_iter=200):")
        print(
            nonconv[["scenario", "replicate", "pop", "n_iter", "max_delta", "pi", "elbo_monotonic"]]
            .to_string(index=False)
        )
    else:
        print("Nonconverged fits: NONE")

    print("\nTransfer matrices (mean ± SE across all 10 replicates):")
    for sc in args.scenarios:
        fmt_path = summary_dir / f"transfer_all_mean_se_{sc}.csv"
        if fmt_path.exists():
            print(f"\n[{sc}]")
            print(pd.read_csv(fmt_path, index_col=0).to_string())


if __name__ == "__main__":
    main()
