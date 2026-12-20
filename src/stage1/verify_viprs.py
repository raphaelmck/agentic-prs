"""Stage 1 verification suite for adapted block-wise VIPRS.

Runs four reproducible checks strictly on discovery data and Stage 1 transfer
cohorts (never touching target validation or test splits):

1. LD provenance and off-block LD structure (empirical check since the data
   generator script is not distributed in the student package).
2. Exact numerical equivalence between naive O(M^2) and incremental O(M)
   coordinate updates under identical LD matrices (both block and full LD).
3. Full-LD vs. block-LD comparison on development replicates (replicate 0 of
   all four scenarios): transfer incremental R^2, convergence, and runtime.
4. Empirical-Bayes parameter bound diagnostics (pi in [1e-4, 0.5],
   sigma_b2 >= 1e-8) plus a diagnostic check of uncapped pi.

Usage:
    .venv/bin/python src/stage1/verify_viprs.py
"""
from __future__ import annotations

import os
import sys
import time
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from harness import Dataset, SCENARIOS
from models import incremental_r2
from simulate.prs import viprs as ref_viprs
from src.stage1.viprs import (
    _prepare_blocks,
    compute_elbo,
    e_step_blocks,
    fit_viprs,
    init_hyper,
    init_posterior,
    m_step,
)

POPS = ["EUR", "AFR", "EAS", "SAS", "AMR"]


def _fit_viprs_naive(
    beta_marginal: np.ndarray,
    R: np.ndarray,
    n: float,
    block_of_snp: np.ndarray | None = None,
    h2: float = 0.6,
    pi_init: float = 0.01,
    max_iter: int = 200,
    tol: float = 1e-7,
    pi_bounds: tuple[float, float] = (1e-4, 0.5),
    min_sigma_b2: float = 1e-8,
):
    """Reference naive coordinate-ascent loop (explicit dot product per SNP)."""
    beta_marginal = np.asarray(beta_marginal, dtype=np.float64)
    R = np.asarray(R, dtype=np.float64)
    m = len(beta_marginal)
    groups, ld_blocks, diag_blocks = _prepare_blocks(R, block_of_snp)
    mu, tau_star, gamma = init_posterior(m, pi_init=pi_init)
    tau_eps, tau_beta, pi = init_hyper(m, h2=h2, pi_init=pi_init)

    w = gamma * mu
    elbo_trace = []
    converged = False
    it = 0

    for it in range(1, max_iter + 1):
        w_old = w.copy()
        log_odds_prior = np.log(pi / (1.0 - pi))
        n_tau_eps = float(n) * tau_eps

        for g, Rg, dg in zip(groups, ld_blocks, diag_blocks):
            for jj in range(len(g)):
                idx = g[jj]
                ts_j = n_tau_eps * dg[jj] + tau_beta
                wg = w[g].copy()
                wg[jj] = 0.0
                residual = beta_marginal[idx] - float(Rg[jj] @ wg)
                mu_j = (n_tau_eps / ts_j) * residual
                u_j = (
                    log_odds_prior
                    + 0.5 * np.log(tau_beta / ts_j)
                    + 0.5 * ts_j * (mu_j ** 2)
                )
                u_j = float(np.clip(u_j, -30.0, 30.0))
                gamma_j = 1.0 / (1.0 + np.exp(-u_j))

                tau_star[idx] = ts_j
                mu[idx] = mu_j
                gamma[idx] = gamma_j
                w[idx] = gamma_j * mu_j

        tau_beta, pi = m_step(
            mu, tau_star, gamma, pi_bounds=pi_bounds, min_sigma_b2=min_sigma_b2
        )
        elbo_trace.append(
            compute_elbo(
                beta_marginal,
                groups,
                ld_blocks,
                diag_blocks,
                n,
                mu,
                tau_star,
                gamma,
                tau_eps,
                tau_beta,
                pi,
            )
        )
        if float(np.max(np.abs(w - w_old))) < tol:
            converged = True
            break

    return w, np.asarray(elbo_trace), it, converged


def _fit_viprs_with_bound_tracking(
    beta_marginal: np.ndarray,
    R: np.ndarray,
    n: float,
    block_of_snp: np.ndarray | None = None,
    h2: float = 0.6,
    pi_init: float = 0.01,
    max_iter: int = 200,
    tol: float = 1e-7,
    pi_bounds: tuple[float, float] = (1e-4, 0.5),
    min_sigma_b2: float = 1e-8,
):
    """Run fit_viprs logic while recording whether EB bounds are ever reached."""
    beta_marginal = np.asarray(beta_marginal, dtype=np.float64)
    R = np.asarray(R, dtype=np.float64)
    m = len(beta_marginal)
    groups, ld_blocks, diag_blocks = _prepare_blocks(R, block_of_snp)
    mu, tau_star, gamma = init_posterior(m, pi_init=pi_init)
    tau_eps, tau_beta, pi = init_hyper(m, h2=h2, pi_init=pi_init)

    w = gamma * mu
    hit_pi_lo = False
    hit_pi_hi = False
    hit_sb2_lo = False
    first_pi_hi_iter = None
    max_raw_pi = 0.0
    min_raw_pi = 1.0
    min_raw_sb2 = float("inf")
    converged = False
    it = 0

    for it in range(1, max_iter + 1):
        w_old = w.copy()
        mu, tau_star, gamma, w = e_step_blocks(
            beta_marginal,
            groups,
            ld_blocks,
            diag_blocks,
            n,
            mu,
            tau_star,
            gamma,
            tau_eps,
            tau_beta,
            pi,
        )
        raw_pi = float(np.mean(gamma))
        raw_sb2 = float(np.sum(gamma * (mu ** 2 + 1.0 / tau_star))) / (
            float(np.sum(gamma)) + 1e-9
        )
        max_raw_pi = max(max_raw_pi, raw_pi)
        min_raw_pi = min(min_raw_pi, raw_pi)
        min_raw_sb2 = min(min_raw_sb2, raw_sb2)

        if raw_pi <= pi_bounds[0]:
            hit_pi_lo = True
        if raw_pi >= pi_bounds[1]:
            hit_pi_hi = True
            if first_pi_hi_iter is None:
                first_pi_hi_iter = it
        if raw_sb2 <= min_sigma_b2:
            hit_sb2_lo = True

        tau_beta, pi = m_step(
            mu, tau_star, gamma, pi_bounds=pi_bounds, min_sigma_b2=min_sigma_b2
        )
        if float(np.max(np.abs(w - w_old))) < tol:
            converged = True
            break

    return {
        "weights": w,
        "n_iter": it,
        "converged": converged,
        "final_pi": pi,
        "final_sigma_b2": 1.0 / tau_beta,
        "max_raw_pi": max_raw_pi,
        "min_raw_pi": min_raw_pi,
        "min_raw_sb2": min_raw_sb2,
        "hit_pi_lo": hit_pi_lo,
        "hit_pi_hi": hit_pi_hi,
        "first_pi_hi_iter": first_pi_hi_iter,
        "hit_sb2_lo": hit_sb2_lo,
    }


def _eval_transfer_r2(d: Dataset, w: np.ndarray) -> dict[str, float]:
    """Incremental R^2 on each of the six Stage 1 transfer cohorts."""
    out = {}
    for ep in d.eval_populations:
        ev = d.eval_cohort(ep)
        X = ev["dosage"]
        X = (X - X.mean(0)) / (X.std(0) + 1e-9)
        out[ep] = float(incremental_r2(ev["y"], X @ w, ev["covariates"]))
    return out


def check_1_ld_provenance():
    print("=" * 88)
    print("CHECK 1: Off-block LD structure & provenance of data/common/ld_<POP>.npz")
    print("=" * 88)
    d0 = Dataset("data/shared_effects", replicate=0)
    blk = d0.block_of_snp
    same = blk[:, None] == blk[None, :]
    off = ~same
    within = same & (~np.eye(len(blk), dtype=bool))

    print("\n1a. Off-block vs. within-block LD in data/common/ld_<POP>.npz:")
    rows = []
    for p in POPS:
        R = d0.ld(p)
        n = d0.sumstats(p)["n"]
        off_vals = R[off]
        win_vals = R[within]
        rows.append(
            {
                "pop": p,
                "n": n,
                "off_mean|r|": np.abs(off_vals).mean(),
                "theory_mean|r|": np.sqrt(2.0 / (np.pi * n)),
                "off_sd": off_vals.std(),
                "theory_sd": 1.0 / np.sqrt(n),
                "off_max|r|": np.abs(off_vals).max(),
                "within_mean|r|": np.abs(win_vals).mean(),
            }
        )
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda x: f"{x:.5f}"))

    print("\n1b. Independent check on data/common/eval_genotypes.npz (n=1500 each):")
    evg = np.load("data/common/eval_genotypes.npz")
    rows = []
    for ep in d0.eval_populations:
        X = evg[f"dosage_{ep}"].astype(float)
        X = (X - X.mean(0)) / (X.std(0) + 1e-12)
        Re = (X.T @ X) / len(X)
        off_vals = Re[off]
        win_vals = Re[within]
        n = len(X)
        rows.append(
            {
                "cohort": ep,
                "n": n,
                "off_mean|r|": np.abs(off_vals).mean(),
                "theory_mean|r|": np.sqrt(2.0 / (np.pi * n)),
                "off_sd": off_vals.std(),
                "theory_sd": 1.0 / np.sqrt(n),
                "off_max|r|": np.abs(off_vals).max(),
                "within_mean|r|": np.abs(win_vals).mean(),
            }
        )
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda x: f"{x:.5f}"))

    print("\n1c. Max |w_supplied - ref_viprs(sumstats, ld_<POP>, h2=0.6)| across scenarios (rep 0 vs rep 1):")
    rows = []
    for sc in SCENARIOS:
        for rep in [0, 1]:
            d = Dataset(f"data/{sc}", replicate=rep)
            row = {"scenario": sc, "rep": rep}
            for p in POPS:
                w_sup = d.source_weights[d.panel.index(f"{p}_viprs")]
                s = d.sumstats(p)
                w_fit = ref_viprs(s["beta"], d.ld(p), s["n"], block_of_snp=s["block_of_snp"], h2=0.6)
                row[p] = float(np.max(np.abs(w_sup - w_fit)))
            rows.append(row)
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda x: f"{x:.2e}"))


def check_2_naive_vs_incremental():
    print("\n" + "=" * 88)
    print("CHECK 2: Numerical equivalence of naive vs. incremental updates (shared_effects rep 0)")
    print("=" * 88)
    d = Dataset("data/shared_effects", replicate=0)
    rows = []
    for mode, use_blocks in [("block_ld", True), ("full_ld", False)]:
        for p in POPS:
            s = d.sumstats(p)
            R = d.ld(p)
            blk = s["block_of_snp"] if use_blocks else None

            t0 = time.perf_counter()
            res_inc = fit_viprs(s["beta"], R, s["n"], block_of_snp=blk, h2=0.6, max_iter=200, tol=1e-7)
            t_inc = (time.perf_counter() - t0) * 1000.0

            t0 = time.perf_counter()
            w_naive, elbo_naive, it_naive, conv_naive = _fit_viprs_naive(
                s["beta"], R, s["n"], block_of_snp=blk, h2=0.6, max_iter=200, tol=1e-7
            )
            t_naive = (time.perf_counter() - t0) * 1000.0

            rows.append(
                {
                    "mode": mode,
                    "pop": p,
                    "iters_inc": res_inc.n_iter,
                    "iters_naive": it_naive,
                    "max|dw|": float(np.max(np.abs(res_inc.weights - w_naive))),
                    "max|dELBO|": float(np.max(np.abs(res_inc.elbo_trace - elbo_naive)))
                    if len(res_inc.elbo_trace) == len(elbo_naive)
                    else float("nan"),
                    "ms_inc": t_inc,
                    "ms_naive": t_naive,
                    "speedup": t_naive / t_inc if t_inc > 0 else float("nan"),
                }
            )
    df = pd.DataFrame(rows)
    print(
        df.to_string(
            index=False,
            formatters={
                "max|dw|": lambda x: f"{x:.2e}",
                "max|dELBO|": lambda x: f"{x:.2e}",
                "ms_inc": lambda x: f"{x:.1f}",
                "ms_naive": lambda x: f"{x:.1f}",
                "speedup": lambda x: f"{x:.2f}x",
            },
        )
    )


def check_3_full_vs_block():
    print("\n" + "=" * 88)
    print("CHECK 3: Full-LD vs. Block-LD on development replicates (rep 0 of all 4 scenarios)")
    print("=" * 88)
    rows = []
    for sc in SCENARIOS:
        d = Dataset(f"data/{sc}", replicate=0)
        for p in POPS:
            s = d.sumstats(p)
            R = d.ld(p)

            t0 = time.perf_counter()
            res_blk = fit_viprs(s["beta"], R, s["n"], block_of_snp=s["block_of_snp"], h2=0.6)
            ms_blk = (time.perf_counter() - t0) * 1000.0

            t0 = time.perf_counter()
            res_full = fit_viprs(s["beta"], R, s["n"], block_of_snp=None, h2=0.6)
            ms_full = (time.perf_counter() - t0) * 1000.0

            r2_blk = _eval_transfer_r2(d, res_blk.weights)
            r2_full = _eval_transfer_r2(d, res_full.weights)

            rows.append(
                {
                    "scenario": sc,
                    "pop": p,
                    "matched_r2_blk": r2_blk[p],
                    "matched_r2_full": r2_full[p],
                    "delta_matched": r2_blk[p] - r2_full[p],
                    "mean6_r2_blk": float(np.mean(list(r2_blk.values()))),
                    "mean6_r2_full": float(np.mean(list(r2_full.values()))),
                    "delta_mean6": float(np.mean(list(r2_blk.values())))
                    - float(np.mean(list(r2_full.values()))),
                    "iter_blk": res_blk.n_iter,
                    "conv_blk": res_blk.converged,
                    "iter_full": res_full.n_iter,
                    "conv_full": res_full.converged,
                    "ms_blk": ms_blk,
                    "ms_full": ms_full,
                }
            )
    df = pd.DataFrame(rows)
    print(
        df.to_string(
            index=False,
            formatters={
                "matched_r2_blk": lambda x: f"{x:.4f}",
                "matched_r2_full": lambda x: f"{x:.4f}",
                "delta_matched": lambda x: f"{x:+.4f}",
                "mean6_r2_blk": lambda x: f"{x:.4f}",
                "mean6_r2_full": lambda x: f"{x:.4f}",
                "delta_mean6": lambda x: f"{x:+.4f}",
                "ms_blk": lambda x: f"{x:.1f}",
                "ms_full": lambda x: f"{x:.1f}",
            },
        )
    )

    print("\nSummary by LD alignment (matched rep = shared_effects rep 0; unmatched = other 3 scenarios rep 0):")
    for label, sub in [
        ("Matched LD (shared_effects rep 0, 5 pops)", df[df["scenario"] == "shared_effects"]),
        ("Unmatched LD (3 other scenarios rep 0, 15 pops)", df[df["scenario"] != "shared_effects"]),
        ("All 20 development fits", df),
    ]:
        print(
            f"  {label}: "
            f"mean(blk - full) matched R2 = {sub['delta_matched'].mean():+.4f}, "
            f"mean6 R2 = {sub['delta_mean6'].mean():+.4f}, "
            f"conv blk={sub['conv_blk'].sum()}/{len(sub)} full={sub['conv_full'].sum()}/{len(sub)}, "
            f"avg runtime blk={sub['ms_blk'].mean():.1f}ms vs full={sub['ms_full'].mean():.1f}ms "
            f"({sub['ms_full'].mean() / sub['ms_blk'].mean():.1f}x slower)"
        )


def check_4_eb_bounds():
    print("\n" + "=" * 88)
    print("CHECK 4: Empirical-Bayes parameter bounds diagnostics (rep 0 of all 4 scenarios)")
    print("=" * 88)
    rows = []
    for sc in SCENARIOS:
        d = Dataset(f"data/{sc}", replicate=0)
        for p in POPS:
            s = d.sumstats(p)
            R = d.ld(p)
            info = _fit_viprs_with_bound_tracking(
                s["beta"], R, s["n"], block_of_snp=s["block_of_snp"], h2=0.6
            )
            # Diagnostic only: check what happens if upper pi cap is relaxed to 0.999
            res_uncapped = fit_viprs(
                s["beta"],
                R,
                s["n"],
                block_of_snp=s["block_of_snp"],
                h2=0.6,
                pi_bounds=(1e-4, 0.999),
            )
            r2_cap = _eval_transfer_r2(d, info["weights"])
            r2_unc = _eval_transfer_r2(d, res_uncapped.weights)
            rows.append(
                {
                    "scenario": sc,
                    "pop": p,
                    "final_pi": info["final_pi"],
                    "max_raw_pi": info["max_raw_pi"],
                    "hit_pi_hi": info["hit_pi_hi"],
                    "hit_pi_lo": info["hit_pi_lo"],
                    "min_sb2": info["min_raw_sb2"],
                    "hit_sb2_lo": info["hit_sb2_lo"],
                    "uncapped_pi": res_uncapped.pi,
                    "r2_cap_match": r2_cap[p],
                    "r2_unc_match": r2_unc[p],
                    "diff_match": r2_unc[p] - r2_cap[p],
                }
            )
    df = pd.DataFrame(rows)
    print(
        df.to_string(
            index=False,
            formatters={
                "final_pi": lambda x: f"{x:.4f}",
                "max_raw_pi": lambda x: f"{x:.4f}",
                "min_sb2": lambda x: f"{x:.2e}",
                "uncapped_pi": lambda x: f"{x:.4f}",
                "r2_cap_match": lambda x: f"{x:.4f}",
                "r2_unc_match": lambda x: f"{x:.4f}",
                "diff_match": lambda x: f"{x:+.4f}",
            },
        )
    )
    print(
        f"\nBound hits across 20 block-LD development fits: "
        f"pi upper bound (0.5) hit in {df['hit_pi_hi'].sum()}/20 fits; "
        f"pi lower bound (1e-4) hit in {df['hit_pi_lo'].sum()}/20 fits; "
        f"sigma_b2 floor (1e-8) hit in {df['hit_sb2_lo'].sum()}/20 fits."
    )
    print(
        f"Diagnostic impact of relaxing pi upper cap 0.5 -> 0.999: "
        f"mean matched R2 change = {df['diff_match'].mean():+.5f} "
        f"(min {df['diff_match'].min():+.5f}, max {df['diff_match'].max():+.5f})."
    )


if __name__ == "__main__":
    check_1_ld_provenance()
    check_2_naive_vs_incremental()
    check_3_full_vs_block()
    check_4_eb_bounds()
