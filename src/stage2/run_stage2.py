"""Stage 2 batch runner: baselines, MoEPRS incumbent, and nested sample-size sweep.

Evaluates the four required Stage 2 methods across all scenarios and replicates
using the five fixed Stage 1 VIPRS experts from outputs/stage1/:
  1. best_single    (single source PRS selected by 3-fold training CV)
  2. multiprs       (global ridge stacking over the 5 experts + covariates)
  3. genotype_ridge (ridge regression on the 1,000 typed target variants + covariates)
  4. stage2_moe     (provided moeprs.MoEPRS: n_pc=10, l2_gate=0.01, linear gate/expert)

Experimental hygiene:
  - Fixed target split: 2,000 train / 800 validation / 1,200 test (withheld).
  - All model selection, hyperparameter tuning, and scaling use ONLY the allowed
    training rows at each sample size (250 ⊂ 500 ⊂ 1000 ⊂ 2000).
  - For nested training subsets, Stage 1 source variant weights are applied to
    dosages standardized on the current training subset only, and resulting scores
    are standardized on the current training subset only (matching target_scores.csv
    exactly at n_train=2000).
  - Validation labels are never used for fitting, scaling, or tuning; test labels
    are withheld (NaN).

Usage:
    .venv/bin/python src/stage2/run_stage2.py
    .venv/bin/python src/stage2/run_stage2.py --scenarios shared_effects ancestry_dependent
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
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import GridSearchCV, KFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from harness import Dataset, SCENARIOS
from models import incremental_r2
from moeprs import MoEPRS
from paired_contrasts import summarize as paired_summarize
from prsdata import n_replicates

SOURCES = ["EUR", "AFR", "EAS", "SAS", "AMR"]
EXPERT_NAMES = [f"{p}_viprs" for p in SOURCES]
METHODS = ["best_single", "multiprs", "genotype_ridge", "stage2_moe"]
DEFAULT_TRAIN_SIZES = [250, 500, 1000, 2000]

FROZEN_STAGE2_CONFIG = {
    "implementation": "provided compact teaching MoEPRS (moeprs.py)",
    "n_pc": 10,
    "l2_gate": 0.01,
    "n_em": 40,
    "tol": 1e-6,
    "seed": 0,
    "gate": "linear",
    "expert": "linear",
    "experts": EXPERT_NAMES,
    "expert_source": "Stage 1 frozen block-LD VIPRS weights (outputs/stage1)",
    "cv_folds": 3,
    "cv_seed": 0,
    "subset_seed": 0,
    "multiprs_alphas": [float(a) for a in np.logspace(-1, 3, 9)],
    "genotype_ridge_alphas": [float(a) for a in np.logspace(1, 5, 5)],
}


def _load_stage1_weights(stage1_root: Path, scenario: str, replicate: int) -> np.ndarray:
    """Load the 5 frozen Stage 1 VIPRS variant-weight vectors (5, M)."""
    npz_path = stage1_root / scenario / f"rep_{replicate}" / "source_weights.npz"
    if not npz_path.exists():
        raise FileNotFoundError(f"Missing Stage 1 weights: {npz_path}")
    sw = np.load(npz_path)
    pops = [str(p) for p in sw["populations"]]
    if pops != SOURCES:
        raise ValueError(f"Expected populations {SOURCES}, got {pops} in {npz_path}")
    return np.asarray(sw["weights"], dtype=np.float64)


def _compute_scores_for_subset(
    dosage: np.ndarray, W: np.ndarray, fit_indices: np.ndarray
) -> np.ndarray:
    """Compute standardized 5-expert scores using ONLY fit_indices for scaling."""
    x = dosage.astype(np.float64)
    g_mu = x[fit_indices].mean(axis=0)
    g_sd = x[fit_indices].std(axis=0)
    g_sd[g_sd < 1e-8] = 1.0
    x_std = (x - g_mu) / g_sd

    raw = x_std @ W.T  # (N, 5)
    s_mu = raw[fit_indices].mean(axis=0)
    s_sd = raw[fit_indices].std(axis=0)
    s_sd[s_sd < 1e-8] = 1.0
    return (raw - s_mu) / s_sd


def _pc1_tercile_r2(y: np.ndarray, pred: np.ndarray, C: np.ndarray) -> tuple[float, float, float]:
    """Incremental R^2 within each tercile of PC1 (column index 2 of C)."""
    pc1 = C[:, 2]
    q1, q2 = np.quantile(pc1, [1.0 / 3.0, 2.0 / 3.0])
    masks = [pc1 <= q1, (pc1 > q1) & (pc1 <= q2), pc1 > q2]
    return tuple(float(incremental_r2(y[m], pred[m], C[m])) for m in masks)


def _calibration_slope(y: np.ndarray, pred: np.ndarray) -> float:
    if float(np.std(pred)) < 1e-12:
        return float("nan")
    return float(np.polyfit(pred, y, 1)[0])


def _tune_and_optionally_oof(
    S_tr: np.ndarray,
    C_tr: np.ndarray,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    cv: KFold,
    multiprs_alphas: np.ndarray,
    ridge_alphas: np.ndarray,
    compute_oof: bool,
) -> tuple[dict[str, np.ndarray] | None, int, float, float]:
    """Tune baselines via 3-fold training CV; optionally compute OOF predictions.

    OOF predictions for all four methods (on the identical 3 folds) are computed
    at the full training split (n=2,000) for the CV-vs-validation comparison and
    skipped on smaller nested subsets where they are not needed for tuning.
    """
    n = len(y_tr)
    # 1. Best single PRS (exact stage2_baselines.py selection)
    single_oofs = []
    single_losses = []
    for k in range(S_tr.shape[1]):
        oof_k = cross_val_predict(
            LinearRegression(), np.column_stack([C_tr, S_tr[:, k]]), y_tr, cv=cv
        )
        single_oofs.append(oof_k)
        single_losses.append(float(np.mean((y_tr - oof_k) ** 2)))
    best_k = int(np.argmin(single_losses))

    # 2. MultiPRS (GridSearchCV on 3 folds)
    stack_gs = GridSearchCV(
        make_pipeline(StandardScaler(), Ridge()),
        {"ridge__alpha": multiprs_alphas},
        scoring="neg_mean_squared_error",
        cv=cv,
    )
    stack_gs.fit(np.column_stack([C_tr, S_tr]), y_tr)
    best_alpha_stack = float(stack_gs.best_params_["ridge__alpha"])

    # 3. Genotype ridge (GridSearchCV on 3 folds, scaling inside every fold)
    ridge_gs = GridSearchCV(
        make_pipeline(StandardScaler(), Ridge()),
        {"ridge__alpha": ridge_alphas},
        scoring="neg_mean_squared_error",
        cv=cv,
    )
    ridge_gs.fit(np.column_stack([C_tr, X_tr]), y_tr)
    best_alpha_ridge = float(ridge_gs.best_params_["ridge__alpha"])

    if not compute_oof:
        return None, best_k, best_alpha_stack, best_alpha_ridge

    oof_stack = cross_val_predict(
        make_pipeline(StandardScaler(), Ridge(alpha=best_alpha_stack)),
        np.column_stack([C_tr, S_tr]),
        y_tr,
        cv=cv,
    )
    oof_ridge = cross_val_predict(
        make_pipeline(StandardScaler(), Ridge(alpha=best_alpha_ridge)),
        np.column_stack([C_tr, X_tr]),
        y_tr,
        cv=cv,
    )
    oof_moe = np.empty(n, dtype=np.float64)
    for fit_i, hold_i in cv.split(S_tr):
        m = MoEPRS(
            n_pc=FROZEN_STAGE2_CONFIG["n_pc"],
            l2_gate=FROZEN_STAGE2_CONFIG["l2_gate"],
            n_em=FROZEN_STAGE2_CONFIG["n_em"],
            tol=FROZEN_STAGE2_CONFIG["tol"],
            seed=FROZEN_STAGE2_CONFIG["seed"],
            gate=FROZEN_STAGE2_CONFIG["gate"],
            expert=FROZEN_STAGE2_CONFIG["expert"],
        ).fit(S_tr[fit_i], C_tr[fit_i], y_tr[fit_i])
        oof_moe[hold_i] = m.predict(S_tr[hold_i], C_tr[hold_i])

    oofs = {
        "best_single": single_oofs[best_k],
        "multiprs": oof_stack,
        "genotype_ridge": oof_ridge,
        "stage2_moe": oof_moe,
    }
    return oofs, best_k, best_alpha_stack, best_alpha_ridge


def run_one_size(
    d: Dataset,
    W: np.ndarray,
    stage1_scores_path: Path,
    train_size: int,
    perm: np.ndarray,
    export_dir: Path | None = None,
) -> tuple[list[dict], dict]:
    """Fit all four methods at one training subset size and evaluate on validation."""
    if train_size > len(d.idx_train) or train_size < 10:
        raise ValueError(f"Invalid train_size={train_size} for n_train={len(d.idx_train)}")

    take = perm[:train_size]
    sub_idx = d.idx_train[take]

    # Re-standardize genotypes and Stage 1 scores strictly on sub_idx only
    S_all = _compute_scores_for_subset(d.dosage, W, sub_idx)

    # Sanity check: at full training size, must match Stage 1 target_scores.csv
    if train_size == len(d.idx_train):
        ref_frame = pd.read_csv(stage1_scores_path).set_index("iid")
        S_ref = ref_frame.loc[np.arange(len(d.C)), EXPERT_NAMES].to_numpy(dtype=np.float64)
        if not np.allclose(S_all, S_ref, atol=1e-10):
            raise ValueError(
                f"Full-train scores mismatch Stage 1 CSV for {d.scenario} rep {d.replicate}"
            )

    S_tr, C_tr, y_tr = S_all[sub_idx], d.C[sub_idx], d.y[sub_idx]
    X_tr = d.dosage[sub_idx].astype(np.float64)

    iv, it = d.idx_val, d.idx_test
    S_va, C_va, y_va, X_va = S_all[iv], d.C[iv], d.y[iv], d.dosage[iv].astype(np.float64)
    S_te, C_te, X_te = S_all[it], d.C[it], d.dosage[it].astype(np.float64)

    cv = KFold(
        n_splits=FROZEN_STAGE2_CONFIG["cv_folds"],
        shuffle=True,
        random_state=FROZEN_STAGE2_CONFIG["cv_seed"],
    )
    multiprs_alphas = np.asarray(FROZEN_STAGE2_CONFIG["multiprs_alphas"], dtype=np.float64)
    ridge_alphas = np.asarray(FROZEN_STAGE2_CONFIG["genotype_ridge_alphas"], dtype=np.float64)

    compute_oof = train_size == len(d.idx_train)
    oofs, best_k, best_alpha_stack, best_alpha_ridge = _tune_and_optionally_oof(
        S_tr, C_tr, X_tr, y_tr, cv, multiprs_alphas, ridge_alphas, compute_oof=compute_oof
    )

    # Refit final models on the allowed training subset
    single_mdl = LinearRegression().fit(np.column_stack([C_tr, S_tr[:, best_k]]), y_tr)
    stack_mdl = make_pipeline(StandardScaler(), Ridge(alpha=best_alpha_stack)).fit(
        np.column_stack([C_tr, S_tr]), y_tr
    )
    ridge_mdl = make_pipeline(StandardScaler(), Ridge(alpha=best_alpha_ridge)).fit(
        np.column_stack([C_tr, X_tr]), y_tr
    )
    t0 = time.perf_counter()
    moe_mdl = MoEPRS(
        n_pc=FROZEN_STAGE2_CONFIG["n_pc"],
        l2_gate=FROZEN_STAGE2_CONFIG["l2_gate"],
        n_em=FROZEN_STAGE2_CONFIG["n_em"],
        tol=FROZEN_STAGE2_CONFIG["tol"],
        seed=FROZEN_STAGE2_CONFIG["seed"],
        gate=FROZEN_STAGE2_CONFIG["gate"],
        expert=FROZEN_STAGE2_CONFIG["expert"],
    ).fit(S_tr, C_tr, y_tr)
    moe_runtime_ms = (time.perf_counter() - t0) * 1000.0

    predictors = {
        "best_single": lambda s, c, x: single_mdl.predict(np.column_stack([c, s[:, best_k]])),
        "multiprs": lambda s, c, x: stack_mdl.predict(np.column_stack([c, s])),
        "genotype_ridge": lambda s, c, x: ridge_mdl.predict(np.column_stack([c, x])),
        "stage2_moe": lambda s, c, x: moe_mdl.predict(s, c),
    }

    # MoE fitting diagnostics
    ll_hist = np.asarray(moe_mdl.loglik_history_, dtype=np.float64)
    ll_diffs = np.diff(ll_hist) if len(ll_hist) > 1 else np.array([0.0])
    gate_val = moe_mdl.mixing(C_va)
    gate_test = moe_mdl.mixing(C_te)
    gate_finite = bool(np.isfinite(gate_val).all() and np.isfinite(gate_test).all())
    gate_nonneg = bool(gate_val.min() >= 0.0 and gate_test.min() >= 0.0)
    gate_max_rowsum_err = float(
        max(
            np.max(np.abs(gate_val.sum(axis=1) - 1.0)),
            np.max(np.abs(gate_test.sum(axis=1) - 1.0)),
        )
    )
    if not (gate_finite and gate_nonneg and gate_max_rowsum_err < 1e-10):
        raise ValueError(
            f"Gate sanity check failed for {d.scenario} rep {d.replicate} n={train_size}"
        )

    moe_diag = {
        "scenario": d.scenario,
        "replicate": int(d.replicate),
        "train_size": int(train_size),
        "n_iter": int(moe_mdl.n_iter_),
        "hit_max_em": bool(moe_mdl.n_iter_ >= FROZEN_STAGE2_CONFIG["n_em"]),
        "shared_residual_variance": float(moe_mdl.sigma2),
        "ll_start": float(ll_hist[0]),
        "ll_end": float(ll_hist[-1]),
        "ll_min_step": float(ll_diffs.min()),
        "ll_neg_steps": int((ll_diffs < -1e-9).sum()),
        "gate_finite": gate_finite,
        "gate_nonneg": gate_nonneg,
        "gate_max_rowsum_err": gate_max_rowsum_err,
        "gate_val_min": float(gate_val.min()),
        "gate_val_max": float(gate_val.max()),
        "gate_val_mean_entropy": float(
            -np.sum(gate_val * np.log(np.clip(gate_val, 1e-12, 1.0)), axis=1).mean()
        ),
        "runtime_ms": float(moe_runtime_ms),
    }

    metric_rows: list[dict] = []
    val_pred_dict = {"iid": iv}
    test_pred_dict = {}

    for method in METHODS:
        pv = np.asarray(predictors[method](S_va, C_va, X_va), dtype=np.float64)
        pt = np.asarray(predictors[method](S_te, C_te, X_te), dtype=np.float64)
        if not (np.isfinite(pv).all() and np.isfinite(pt).all()):
            raise ValueError(
                f"Non-finite predictions for {d.scenario} rep {d.replicate} n={train_size} {method}"
            )
        val_pred_dict[method] = pv
        test_pred_dict[method] = pt

        val_r2 = float(incremental_r2(y_va, pv, C_va))
        val_mse = float(np.mean((y_va - pv) ** 2))
        cal_slope = _calibration_slope(y_va, pv)
        t1, t2, t3 = _pc1_tercile_r2(y_va, pv, C_va)

        if oofs is not None:
            cv_r2 = float(incremental_r2(y_tr, oofs[method], C_tr))
            cv_mse = float(np.mean((y_tr - oofs[method]) ** 2))
            cv_gap = cv_r2 - val_r2
        else:
            cv_r2 = float("nan")
            cv_mse = float("nan")
            cv_gap = float("nan")

        extra = ""
        if method == "best_single":
            extra = EXPERT_NAMES[best_k]
        elif method == "multiprs":
            extra = f"alpha={best_alpha_stack:g}"
        elif method == "genotype_ridge":
            extra = f"alpha={best_alpha_ridge:g}"
        elif method == "stage2_moe":
            extra = f"n_pc={FROZEN_STAGE2_CONFIG['n_pc']},l2={FROZEN_STAGE2_CONFIG['l2_gate']}"

        metric_rows.append(
            {
                "scenario": d.scenario,
                "replicate": int(d.replicate),
                "train_size": int(train_size),
                "method": method,
                "val_incremental_r2": val_r2,
                "val_mse": val_mse,
                "val_calibration_slope": cal_slope,
                "val_r2_pc1_t1": t1,
                "val_r2_pc1_t2": t2,
                "val_r2_pc1_t3": t3,
                "cv_incremental_r2": cv_r2,
                "cv_mse": cv_mse,
                "cv_minus_val_r2": cv_gap,
                "selection_note": extra,
            }
        )

    if export_dir is not None:
        export_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(metric_rows).to_csv(export_dir / "validation_metrics.csv", index=False)
        pd.DataFrame(val_pred_dict).to_csv(export_dir / "validation_predictions.csv", index=False)
        for method in METHODS:
            pd.DataFrame({"iid": it, "prediction": test_pred_dict[method]}).to_csv(
                export_dir / f"{method}_predictions.csv", index=False
            )
        pd.DataFrame(
            {
                "iteration": np.arange(len(ll_hist)),
                "training_log_likelihood": ll_hist,
            }
        ).to_csv(export_dir / "moe_training_loglik.csv", index=False)

        gate_df = pd.DataFrame(gate_val, columns=EXPERT_NAMES)
        gate_df.insert(0, "iid", iv)
        gate_df["PC1"] = C_va[:, 2]
        gate_df["PC2"] = C_va[:, 3]
        gate_df.to_csv(export_dir / "validation_gate_weights.csv", index=False)

        cfg = dict(FROZEN_STAGE2_CONFIG)
        cfg.update(
            {
                "scenario": d.scenario,
                "replicate": int(d.replicate),
                "n_train": int(train_size),
                "n_val": int(len(iv)),
                "n_test": int(len(it)),
                "n_iter": int(moe_mdl.n_iter_),
                "shared_residual_variance": float(moe_mdl.sigma2),
                "best_single_selected": EXPERT_NAMES[best_k],
                "multiprs_alpha_selected": best_alpha_stack,
                "genotype_ridge_alpha_selected": best_alpha_ridge,
            }
        )
        (export_dir / "stage2_config.json").write_text(json.dumps(cfg, indent=2) + "\n")

    return metric_rows, moe_diag


def _mean_se(arr: np.ndarray) -> tuple[float, float]:
    a = np.asarray(arr, dtype=np.float64)
    mean = float(a.mean())
    se = float(a.std(ddof=1) / np.sqrt(len(a))) if len(a) > 1 else float("nan")
    return mean, se


def _build_paired_contrasts(
    df: pd.DataFrame, dev_reps: set[int]
) -> pd.DataFrame:
    """Paired within-replicate contrasts using starter paired_contrasts.summarize."""
    pairs = [
        ("stage2_moe", "best_single"),
        ("stage2_moe", "multiprs"),
        ("stage2_moe", "genotype_ridge"),
        ("multiprs", "best_single"),
        ("multiprs", "genotype_ridge"),
    ]
    metric_cols = [
        "val_incremental_r2",
        "val_mse",
        "cv_incremental_r2",
        "val_r2_pc1_t1",
        "val_r2_pc1_t2",
        "val_r2_pc1_t3",
    ]
    rows: list[dict] = []
    for n_train, size_df in df.groupby("train_size", sort=False):
        all_reps = sorted(size_df["replicate"].unique())
        subsets = [
            ("all_replicates", all_reps),
            ("dev_only", [r for r in all_reps if r in dev_reps]),
            ("non_dev_only", [r for r in all_reps if r not in dev_reps]),
        ]
        for subset_name, reps in subsets:
            if not reps:
                continue
            sub = size_df[size_df["replicate"].isin(reps)]
            for col in metric_cols:
                if sub[col].isna().all():
                    continue
                frame = sub[["scenario", "replicate", "method", col]].rename(
                    columns={col: "score"}
                )
                for cand, base in pairs:
                    summ = paired_summarize(frame, baseline=base, candidate=cand)
                    # Count per-scenario positive wins directly on common support
                    a = frame[frame["method"] == base].set_index(["scenario", "replicate"])["score"]
                    b = frame[frame["method"] == cand].set_index(["scenario", "replicate"])["score"]
                    delta_all = (b - a).dropna()
                    for _, srow in summ.iterrows():
                        sc_name = srow["scenario"]
                        d_sc = delta_all if sc_name == "pooled" else delta_all.loc[sc_name]
                        rows.append(
                            {
                                "scenario": sc_name,
                                "train_size": int(n_train),
                                "replicate_subset": subset_name,
                                "n_replicates": int(srow["n_pairs"]),
                                "contrast": f"{cand}_minus_{base}",
                                "candidate": cand,
                                "baseline": base,
                                "metric": col,
                                "mean_diff": float(srow["mean_gain"]),
                                "se": float(srow["se"]),
                                "t": float(srow["t"]),
                                "wins_positive": int((d_sc > 0).sum()),
                            }
                        )
    return pd.DataFrame(rows)


def _build_method_summary(df: pd.DataFrame, dev_reps: set[int]) -> pd.DataFrame:
    """Per-scenario, per-size, per-method mean ± SE across replicate subsets."""
    cols = [
        "val_incremental_r2",
        "val_mse",
        "val_calibration_slope",
        "val_r2_pc1_t1",
        "val_r2_pc1_t2",
        "val_r2_pc1_t3",
        "cv_incremental_r2",
        "cv_mse",
        "cv_minus_val_r2",
    ]
    rows: list[dict] = []
    for (scenario, n_train, method), grp in df.groupby(
        ["scenario", "train_size", "method"], sort=False
    ):
        all_reps = sorted(grp["replicate"].unique())
        subsets = [
            ("all_replicates", all_reps),
            ("dev_only", [r for r in all_reps if r in dev_reps]),
            ("non_dev_only", [r for r in all_reps if r not in dev_reps]),
        ]
        for subset_name, reps in subsets:
            if not reps:
                continue
            sub = grp[grp["replicate"].isin(reps)]
            row = {
                "scenario": scenario,
                "train_size": int(n_train),
                "method": method,
                "replicate_subset": subset_name,
                "n_replicates": len(sub),
            }
            for col in cols:
                m, se = _mean_se(sub[col].to_numpy(float))
                row[f"{col}_mean"] = m
                row[f"{col}_se"] = se
            rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--stage1-root", default="outputs/stage1")
    ap.add_argument("--scenarios", nargs="+", default=SCENARIOS)
    ap.add_argument("--replicates", nargs="+", type=int, default=None)
    ap.add_argument("--train-sizes", nargs="+", type=int, default=DEFAULT_TRAIN_SIZES)
    ap.add_argument("--dev-replicates", nargs="+", type=int, default=[0])
    ap.add_argument("--out", default="outputs/stage2")
    args = ap.parse_args()

    stage1_root = Path(args.stage1_root)
    out_root = Path(args.out)
    dev_reps = set(args.dev_replicates)
    train_sizes = sorted(set(args.train_sizes))

    t_start = time.perf_counter()
    all_metric_rows: list[dict] = []
    all_moe_diags: list[dict] = []

    for sc in args.scenarios:
        sc_path = os.path.join(args.data_root, sc)
        reps = args.replicates if args.replicates is not None else list(range(n_replicates(sc_path)))
        for r in reps:
            d = Dataset(sc_path, replicate=r)
            W = _load_stage1_weights(stage1_root, sc, r)
            s1_scores_path = stage1_root / sc / f"rep_{r}" / "target_scores.csv"
            # One seeded permutation per replicate guarantees nested subsets 250 ⊂ 500 ⊂ 1000 ⊂ 2000
            perm = np.random.default_rng(FROZEN_STAGE2_CONFIG["subset_seed"]).permutation(
                len(d.idx_train)
            )
            full_n = len(d.idx_train)
            for n_tr in train_sizes:
                export_dir = (out_root / sc / f"rep_{r}") if n_tr == full_n else None
                m_rows, moe_diag = run_one_size(
                    d=d,
                    W=W,
                    stage1_scores_path=s1_scores_path,
                    train_size=n_tr,
                    perm=perm,
                    export_dir=export_dir,
                )
                for row in m_rows:
                    row["is_dev"] = bool(r in dev_reps)
                moe_diag["is_dev"] = bool(r in dev_reps)
                all_metric_rows.extend(m_rows)
                all_moe_diags.append(moe_diag)

    total_runtime_s = time.perf_counter() - t_start

    metrics_df = pd.DataFrame(all_metric_rows)
    diags_df = pd.DataFrame(all_moe_diags)
    summary_df = _build_method_summary(metrics_df, dev_reps=dev_reps)
    contrasts_df = _build_paired_contrasts(metrics_df, dev_reps=dev_reps)

    summary_dir = out_root / "summary"
    summary_dir.mkdir(parents=True, exist_ok=True)
    metrics_df.to_csv(summary_dir / "metrics_all_runs.csv", index=False)
    diags_df.to_csv(summary_dir / "moe_fitting_diagnostics_all.csv", index=False)
    summary_df.to_csv(summary_dir / "learning_curves_summary.csv", index=False)
    contrasts_df.to_csv(summary_dir / "learning_curves_paired_contrasts.csv", index=False)

    full_n = max(train_sizes)
    summary_df[summary_df["train_size"] == full_n].to_csv(
        summary_dir / "baseline_summary_n2000.csv", index=False
    )
    contrasts_df[contrasts_df["train_size"] == full_n].to_csv(
        summary_dir / "paired_contrasts_n2000.csv", index=False
    )

    meta = {
        "stage2_config": FROZEN_STAGE2_CONFIG,
        "scenarios": args.scenarios,
        "train_sizes": train_sizes,
        "dev_replicates": sorted(dev_reps),
        "n_total_method_runs": int(len(metrics_df)),
        "n_total_moe_fits": int(len(diags_df)),
        "all_gates_finite": bool(diags_df["gate_finite"].all()),
        "all_gates_nonneg": bool(diags_df["gate_nonneg"].all()),
        "max_gate_rowsum_err": float(diags_df["gate_max_rowsum_err"].max()),
        "n_moe_fits_with_ll_neg_steps": int((diags_df["ll_neg_steps"] > 0).sum()),
        "total_runtime_s": round(total_runtime_s, 2),
        "hygiene": {
            "nested_subsets_identical_across_methods": True,
            "preprocessing_refit_per_subset_only": True,
            "validation_used_for_tuning_or_selection": False,
            "test_labels_accessed": False,
        },
    }
    (summary_dir / "stage2_run_metadata.json").write_text(json.dumps(meta, indent=2) + "\n")

    print(f"Stage 2 complete in {total_runtime_s:.2f}s -> {out_root.resolve()}")
    print(
        f"MoE fits: {len(diags_df)} | all gates finite & sum-to-1: "
        f"{meta['all_gates_finite']} (max rowsum err {meta['max_gate_rowsum_err']:.2e}) | "
        f"fits with any unpenalized-LL dip: {meta['n_moe_fits_with_ll_neg_steps']}/{len(diags_df)}"
    )

    print(f"\nFull training split (n={full_n}) validation incremental R^2 (mean ± SE, 10 replicates):")
    s_full = summary_df[
        (summary_df["train_size"] == full_n) & (summary_df["replicate_subset"] == "all_replicates")
    ]
    for sc in args.scenarios:
        sub = s_full[s_full["scenario"] == sc].set_index("method").loc[METHODS]
        line = "  " + f"{sc:18s}: " + " | ".join(
            f"{m}={sub.loc[m, 'val_incremental_r2_mean']:.4f}±{sub.loc[m, 'val_incremental_r2_se']:.4f}"
            for m in METHODS
        )
        print(line)

    print(f"\nPaired validation incremental R^2 contrasts at n={full_n} (mean ± SE, 10 replicates):")
    c_full = contrasts_df[
        (contrasts_df["train_size"] == full_n)
        & (contrasts_df["replicate_subset"] == "all_replicates")
        & (contrasts_df["metric"] == "val_incremental_r2")
        & (contrasts_df["contrast"].isin(["stage2_moe_minus_best_single", "stage2_moe_minus_multiprs", "stage2_moe_minus_genotype_ridge"]))
    ]
    for sc in args.scenarios:
        sub = c_full[c_full["scenario"] == sc].set_index("contrast")
        print(
            f"  {sc:18s}: "
            f"MoE-Single={sub.loc['stage2_moe_minus_best_single', 'mean_diff']:+.4f}±{sub.loc['stage2_moe_minus_best_single', 'se']:.4f} | "
            f"MoE-MultiPRS={sub.loc['stage2_moe_minus_multiprs', 'mean_diff']:+.4f}±{sub.loc['stage2_moe_minus_multiprs', 'se']:.4f} | "
            f"MoE-Ridge={sub.loc['stage2_moe_minus_genotype_ridge', 'mean_diff']:+.4f}±{sub.loc['stage2_moe_minus_genotype_ridge', 'se']:.4f}"
        )


if __name__ == "__main__":
    main()
