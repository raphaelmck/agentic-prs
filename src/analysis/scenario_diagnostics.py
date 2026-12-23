"""Compact empirical scenario-evidence and Stage 2 diagnostic checks.

Generates direct empirical evidence from our own fitted models across all
4 scenarios x 10 replicates (without relying on generating details from
data/README.md):

1. Optional window-weighted comparator (models.fit_window_weights using Z
   contrasts) vs. MultiPRS and Stage 2 MoEPRS across all 4 scenarios ->
   direct empirical proof of block-varying structure in locus_varying.
2. Empirical Stage 2 MoEPRS validation residual diagnostics for genetic
   curvature (z^2) and gene-by-age interaction (z * age) across all 4
   scenarios -> direct empirical proof of nonlinear_link structure and the
   unpermitted z * age ceiling.
3. Stage 2 validation R^2 by EUR-distance terciles ([most_EUR, mid_EUR,
   least_EUR] in standardized PC1-PC2 space) across all 4 scenarios.
4. Genotype ridge sensitivity check with unpenalized covariates vs. starter
   penalized-covariate ridge -> separates covariate shrinkage from 1,000-SNP
   refitting error in frozen MSE.

Usage:
    .venv/bin/python src/analysis/scenario_diagnostics.py --out outputs/analysis
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from harness import Dataset, SCENARIOS
from models import fit_window_weights, incremental_r2
from moeprs import MoEPRS
from stage2_baselines import load_experts
from src.stage3.evaluator import eur_distance_tercile_masks


def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    if float(np.std(a)) < 1e-12 or float(np.std(b)) < 1e-12:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def _mean_se(x: np.ndarray) -> tuple[float, float]:
    a = np.asarray(x, dtype=np.float64)
    return float(a.mean()), float(a.std(ddof=1) / np.sqrt(len(a))) if len(a) > 1 else float("nan")


def _fit_ridge_unpenalized_cov(C_tr, X_tr, y_tr, C_va, X_va, cv):
    """Residualize y on unpenalized covariates C, then fit CV-tuned ridge on X."""
    cov_mdl = LinearRegression().fit(C_tr, y_tr)
    r_tr = y_tr - cov_mdl.predict(C_tr)
    gs = GridSearchCV(
        make_pipeline(StandardScaler(), Ridge()),
        {"ridge__alpha": np.logspace(1, 5, 5)},
        scoring="neg_mean_squared_error",
        cv=cv,
    )
    gs.fit(X_tr, r_tr)
    return cov_mdl.predict(C_va) + gs.predict(X_va), float(gs.best_params_["ridge__alpha"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--stage1-root", default="outputs/stage1")
    ap.add_argument("--stage2-root", default="outputs/stage2")
    ap.add_argument("--out", default="outputs/analysis")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    stage1_root = Path(args.stage1_root)
    stage2_root = Path(args.stage2_root)

    window_rows = []
    resid_rows = []
    tercile_rows = []
    ridge_rows = []

    cv = KFold(n_splits=3, shuffle=True, random_state=0)

    for sc in SCENARIOS:
        for r in range(10):
            scores_path = str(stage1_root / sc / f"rep_{r}" / "target_scores.csv")
            d = load_experts(Dataset(os.path.join(args.data_root, sc), replicate=r), scores_path)
            S_tr, Z_tr, C_tr, y_tr, _ = d.part("train")
            S_va, Z_va, C_va, y_va, _ = d.part("val")

            # Load frozen Stage 2 validation predictions
            vp = pd.read_csv(stage2_root / sc / f"rep_{r}" / "validation_predictions.csv")
            p_single = vp["best_single"].to_numpy(float)
            p_multi = vp["multiprs"].to_numpy(float)
            p_ridge = vp["genotype_ridge"].to_numpy(float)
            p_moe = vp["stage2_moe"].to_numpy(float)

            # 1. Optional window-weighted comparator (uses Z contrasts of the 5 VIPRS experts)
            win_fn = fit_window_weights(S_tr, Z_tr, C_tr, y_tr)
            p_win = np.asarray(win_fn(S_va, Z_va, C_va), dtype=float)
            r2_win = float(incremental_r2(y_va, p_win, C_va))
            mse_win = float(np.mean((y_va - p_win) ** 2))
            r2_multi = float(incremental_r2(y_va, p_multi, C_va))
            r2_moe = float(incremental_r2(y_va, p_moe, C_va))
            mse_multi = float(np.mean((y_va - p_multi) ** 2))
            mse_moe = float(np.mean((y_va - p_moe) ** 2))
            window_rows.append(
                {
                    "scenario": sc,
                    "replicate": r,
                    "window_r2": r2_win,
                    "multiprs_r2": r2_multi,
                    "stage2_moe_r2": r2_moe,
                    "window_minus_multiprs_r2": r2_win - r2_multi,
                    "window_minus_moe_r2": r2_win - r2_moe,
                    "window_mse": mse_win,
                    "window_minus_moe_mse": mse_win - mse_moe,
                }
            )

            # 2. Empirical Stage 2 residual structure tests (z^2 curvature and z * age interaction)
            moe = MoEPRS(n_pc=10, l2_gate=0.01, n_em=40, tol=1e-6, seed=0).fit(S_tr, C_tr, y_tr)
            z_va = (moe.mixing(C_va) * S_va * moe.gamma[None, :]).sum(axis=1)
            z_c = z_va - z_va.mean()
            age_va = C_va[:, 0]
            resid = y_va - p_moe
            # Incremental R^2 on validation residual explained by z^2 alone and z * age alone
            X_base = np.column_stack([np.ones(len(y_va)), C_va, z_c])
            ss_tot = float(np.sum((y_va - y_va.mean()) ** 2))
            ss_lin = float(np.sum((y_va - X_base @ np.linalg.lstsq(X_base, y_va, rcond=None)[0]) ** 2))
            X_sq = np.column_stack([X_base, z_c ** 2])
            ss_sq = float(np.sum((y_va - X_sq @ np.linalg.lstsq(X_sq, y_va, rcond=None)[0]) ** 2))
            X_age = np.column_stack([X_base, z_c * age_va])
            ss_age = float(np.sum((y_va - X_age @ np.linalg.lstsq(X_age, y_va, rcond=None)[0]) ** 2))
            X_both = np.column_stack([X_base, z_c ** 2, z_c * age_va])
            ss_both = float(np.sum((y_va - X_both @ np.linalg.lstsq(X_both, y_va, rcond=None)[0]) ** 2))

            resid_rows.append(
                {
                    "scenario": sc,
                    "replicate": r,
                    "resid_corr_z2": _safe_corr(resid, z_c ** 2),
                    "resid_corr_z_age": _safe_corr(resid, z_c * age_va),
                    "extra_r2_z2": max(0.0, (ss_lin - ss_sq) / ss_tot),
                    "extra_r2_z_age": max(0.0, (ss_lin - ss_age) / ss_tot),
                    "extra_r2_z2_plus_z_age": max(0.0, (ss_lin - ss_both) / ss_tot),
                }
            )

            # 3. EUR-distance tercile validation R^2 for Stage 2 methods
            masks = eur_distance_tercile_masks(C_tr, C_va)
            for method_name, pred in [
                ("EUR_viprs_only", S_va[:, 0]),
                ("best_single", p_single),
                ("multiprs", p_multi),
                ("genotype_ridge", p_ridge),
                ("stage2_moe", p_moe),
                ("window_weights", p_win),
            ]:
                r2s = [float(incremental_r2(y_va[mk], pred[mk], C_va[mk])) for mk in masks]
                tercile_rows.append(
                    {
                        "scenario": sc,
                        "replicate": r,
                        "method": method_name,
                        "r2_most_eur": r2s[0],
                        "r2_mid_eur": r2s[1],
                        "r2_least_eur": r2s[2],
                    }
                )

            # 4. Genotype ridge sensitivity check: unpenalized covariates vs starter penalized covariates
            X_tr = d.dosage[d.idx_train].astype(float)
            X_va = d.dosage[d.idx_val].astype(float)
            p_ridge_unpen, alpha_unpen = _fit_ridge_unpenalized_cov(C_tr, X_tr, y_tr, C_va, X_va, cv)
            r2_r_pen = float(incremental_r2(y_va, p_ridge, C_va))
            mse_r_pen = float(np.mean((y_va - p_ridge) ** 2))
            cal_r_pen = float(np.polyfit(p_ridge, y_va, 1)[0])
            r2_r_unp = float(incremental_r2(y_va, p_ridge_unpen, C_va))
            mse_r_unp = float(np.mean((y_va - p_ridge_unpen) ** 2))
            cal_r_unp = float(np.polyfit(p_ridge_unpen, y_va, 1)[0])
            ridge_rows.append(
                {
                    "scenario": sc,
                    "replicate": r,
                    "stage2_moe_r2": r2_moe,
                    "stage2_moe_mse": mse_moe,
                    "ridge_pen_cov_r2": r2_r_pen,
                    "ridge_pen_cov_mse": mse_r_pen,
                    "ridge_pen_cov_cal": cal_r_pen,
                    "ridge_unpen_cov_r2": r2_r_unp,
                    "ridge_unpen_cov_mse": mse_r_unp,
                    "ridge_unpen_cov_cal": cal_r_unp,
                    "moe_minus_ridge_pen_mse": mse_moe - mse_r_pen,
                    "moe_minus_ridge_unpen_mse": mse_moe - mse_r_unp,
                    "moe_minus_ridge_unpen_r2": r2_moe - r2_r_unp,
                    "alpha_unpen": alpha_unpen,
                }
            )

    win_df = pd.DataFrame(window_rows)
    res_df = pd.DataFrame(resid_rows)
    ter_df = pd.DataFrame(tercile_rows)
    rdg_df = pd.DataFrame(ridge_rows)

    win_df.to_csv(out_dir / "window_comparator_all.csv", index=False)
    res_df.to_csv(out_dir / "nonlinear_residual_tests_all.csv", index=False)
    ter_df.to_csv(out_dir / "stage2_eur_dist_terciles_all.csv", index=False)
    rdg_df.to_csv(out_dir / "genotype_ridge_covariate_sensitivity.csv", index=False)

    print("=== 1. Optional Window-Weighted Comparator (10 replicates per scenario) ===")
    for sc in SCENARIOS:
        s = win_df[win_df.scenario == sc]
        wm, wse = _mean_se(s["window_r2"])
        dm, dse = _mean_se(s["window_minus_multiprs_r2"])
        dmm, dmse = _mean_se(s["window_minus_moe_r2"])
        print(
            f"  {sc:18s}: window_R2={wm:.4f}±{wse:.4f} | "
            f"win-MultiPRS={dm:+.4f}±{dse:.4f} | win-Stage2MoE={dmm:+.4f}±{dmse:.4f}"
        )

    print("\n=== 2. Empirical Stage 2 Residual Structure Tests (z^2 and z*age, 10 replicates) ===")
    for sc in SCENARIOS:
        s = res_df[res_df.scenario == sc]
        c2m, c2s = _mean_se(s["resid_corr_z2"])
        cam, cas = _mean_se(s["resid_corr_z_age"])
        r2m, r2s = _mean_se(s["extra_r2_z2"])
        ram, ras = _mean_se(s["extra_r2_z_age"])
        rbm, rbs = _mean_se(s["extra_r2_z2_plus_z_age"])
        print(
            f"  {sc:18s}: corr(r,z^2)={c2m:+.4f}±{c2s:.4f} (ΔR²={r2m:.4f}) | "
            f"corr(r,z*age)={cam:+.4f}±{cas:.4f} (ΔR²={ram:.4f}) | joint ΔR²={rbm:.4f}±{rbs:.4f}"
        )

    print("\n=== 3. Stage 2 Validation R^2 by EUR-Distance Tercile [most_EUR / mid_EUR / least_EUR] ===")
    for sc in SCENARIOS:
        print(f"  [{sc}]")
        for m in ["EUR_viprs_only", "best_single", "multiprs", "stage2_moe", "window_weights"]:
            s = ter_df[(ter_df.scenario == sc) & (ter_df.method == m)]
            t1, _ = _mean_se(s["r2_most_eur"])
            t2, _ = _mean_se(s["r2_mid_eur"])
            t3, _ = _mean_se(s["r2_least_eur"])
            print(f"    {m:15s}: most_EUR={t1:.4f} | mid_EUR={t2:.4f} | least_EUR={t3:.4f}")

    print("\n=== 4. Genotype Ridge Covariate-Penalty Sensitivity (10 replicates per scenario) ===")
    for sc in SCENARIOS:
        s = rdg_df[rdg_df.scenario == sc]
        mp, mps = _mean_se(s["moe_minus_ridge_pen_mse"])
        mu, mus = _mean_se(s["moe_minus_ridge_unpen_mse"])
        ru, rus = _mean_se(s["moe_minus_ridge_unpen_r2"])
        cp = s["ridge_pen_cov_cal"].mean()
        cu = s["ridge_unpen_cov_cal"].mean()
        print(
            f"  {sc:18s}: MoE-Ridge(pen_cov) ΔMSE={mp:+.5f}±{mps:.5f} (cal={cp:.3f}) | "
            f"MoE-Ridge(unpen_cov) ΔMSE={mu:+.5f}±{mus:.5f} (cal={cu:.3f}) | "
            f"MoE-Ridge(unpen_cov) ΔR²={ru:+.4f}±{rus:.4f}"
        )


if __name__ == "__main__":
    main()
