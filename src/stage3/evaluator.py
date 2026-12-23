"""Shared Stage 3 3-fold CV evaluator, permitted nonlinear families, and confirmation.

Used identically by both Stage 3 search controllers (Ollama/Qwen agent and matched
seeded random search) over the five fixed Stage 1 VIPRS experts.

MoE constraints preserved across all candidates:
  - Fixed Stage 1 source PRS weights (never refit on target genotypes).
  - Softmax gate reading genetic PCs (or quadratic/radial PC transforms) only;
    weights are finite, nonnegative, and sum to 1.
  - Age and sex remain global additive linear covariate effects.
  - Optional aggregate monotone spline applies strictly to the genetic mixture
    score g_mix(S, PC) BEFORE adding global covariate effects, regularized toward
    the identity link and fitted strictly on fitting-fold labels (inner 2-fold
    cross-fitted genetic scores to avoid in-sample MoE shrinkage bias; inner fits
    logged separately).

Budget and confirmation protocol:
  - Maximum 12 candidate evaluations per dataset per controller, including the
    required Stage 2 baseline (n_pc=10, l2_gate=0.01, gate='linear', link='identity').
  - Each candidate evaluation fits 3 training CV folds (up to 36 outer fold fits).
  - Duplicate configurations are cached (0 extra budget); failed fits count.
  - Single validation confirmation outside the 12-candidate search budget: fit
    Stage 2 and the single CV-proposed candidate on full training (n=2,000),
    assess once on validation (n=800), and retain Stage 2 if candidate validation
    MSE is worse. Test labels are never accessed.
"""
from __future__ import annotations

import json
import os
import sys
import time
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from models import incremental_r2
from moeprs import MoEPRS

PERMITTED_N_PC = (2, 3, 5, 10)
PERMITTED_L2_GATE = (0.001, 0.01, 0.1, 1.0)
PERMITTED_GATES = ("linear", "quadratic")
PERMITTED_LINKS = ("identity", "power", "monotone_spline")

BASELINE_CONFIG = {
    "n_pc": 10,
    "l2_gate": 0.01,
    "gate": "linear",
    "link": "identity",
}

SPLINE_L2_PENALTY = 0.05
SPLINE_QUANTILES = (0.15, 0.35, 0.50, 0.65, 0.85)


def all_permitted_configs() -> list[dict]:
    """Return all 96 permitted configurations in canonical order."""
    return [
        {"n_pc": n_pc, "l2_gate": l2, "gate": gate, "link": link}
        for n_pc, l2, gate, link in product(
            PERMITTED_N_PC, PERMITTED_L2_GATE, PERMITTED_GATES, PERMITTED_LINKS
        )
    ]


def config_name(cfg: dict) -> str:
    return f"pc{cfg['n_pc']}_l2{cfg['l2_gate']:g}_{cfg['gate']}_{cfg['link']}"


def validate_config(n_pc: int, l2_gate: float, gate: str, link: str) -> dict:
    """Strictly validate candidate arguments in Python."""
    if not isinstance(n_pc, (int, np.integer)) or isinstance(n_pc, bool) or int(n_pc) not in PERMITTED_N_PC:
        raise ValueError(f"n_pc must be one of {PERMITTED_N_PC}, got {n_pc!r}")
    try:
        l2_val = float(l2_gate)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"l2_gate must be one of {PERMITTED_L2_GATE}, got {l2_gate!r}") from exc
    matched_l2 = [v for v in PERMITTED_L2_GATE if abs(v - l2_val) <= 1e-12]
    if not matched_l2:
        raise ValueError(f"l2_gate must be one of {PERMITTED_L2_GATE}, got {l2_gate!r}")
    if gate not in PERMITTED_GATES:
        raise ValueError(f"gate must be one of {PERMITTED_GATES}, got {gate!r}")
    if link not in PERMITTED_LINKS:
        raise ValueError(f"link must be one of {PERMITTED_LINKS}, got {link!r}")
    return {
        "n_pc": int(n_pc),
        "l2_gate": float(matched_l2[0]),
        "gate": str(gate),
        "link": str(link),
    }


def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    sa, sb = float(np.std(a)), float(np.std(b))
    if sa < 1e-12 or sb < 1e-12:
        return 0.0
    val = float(np.corrcoef(a, b)[0, 1])
    return val if np.isfinite(val) else 0.0


def eur_distance_tercile_masks(C_ref: np.ndarray, C_eval: np.ndarray) -> list[np.ndarray]:
    """Partition C_eval into [most_EUR, mid_EUR, least_EUR] terciles via PC1-PC2 distance.

    Uses only reference (training) PC1-PC2 to standardize both axes and define
    the EUR corner centroid (top 15% of standardized PC1 + PC2), then computes
    Euclidean distance from that centroid on C_eval.
    """
    pc_ref = C_ref[:, 2:4]
    pc_eval = C_eval[:, 2:4]
    mu = pc_ref.mean(axis=0)
    sd = pc_ref.std(axis=0)
    sd[sd < 1e-8] = 1.0
    z_ref = (pc_ref - mu) / sd
    z_eval = (pc_eval - mu) / sd
    score_ref = z_ref[:, 0] + z_ref[:, 1]
    eur_centroid = z_ref[score_ref >= np.quantile(score_ref, 0.85)].mean(axis=0)
    dist = np.linalg.norm(z_eval - eur_centroid, axis=1)
    q1, q2 = np.quantile(dist, [1.0 / 3.0, 2.0 / 3.0])
    return [dist <= q1, (dist > q1) & (dist <= q2), dist > q2]


class MonotoneGeneticSpline:
    """Regularized monotone piecewise-linear spline applied ONLY to genetic mixture score.

    Parameterization:
        f(z) = w_id * z_std + sum_m w_m^+ * max(0, z_std - t_m) + sum_m w_m^- * min(0, z_std - t_m)
    with w_id >= 0, w_m^+ >= 0, w_m^- >= 0, guaranteeing f'(z) >= 0 everywhere.

    Predicted phenotype:
        y_hat = c0 + C_std @ alpha_cov + f(z)

    Regularized toward the identity link (w_id = z_sd, w^+ = 0, w^- = 0):
        min  mean((y - y_hat)^2) + l2 * ((w_id - z_sd)^2 + ||w^+||^2 + ||w^-||^2)
    """

    def __init__(self, l2: float = SPLINE_L2_PENALTY, quantiles: tuple[float, ...] = SPLINE_QUANTILES):
        self.l2 = float(l2)
        self.quantiles = quantiles
        self.cscale_ = StandardScaler()

    def _basis(self, z_std: np.ndarray) -> np.ndarray:
        cols = [z_std]
        for t in self.knots_:
            cols.append(np.maximum(0.0, z_std - t))
        for t in self.knots_:
            cols.append(np.minimum(0.0, z_std - t))
        return np.column_stack(cols)

    def fit(
        self,
        z_cal: np.ndarray,
        C: np.ndarray,
        y: np.ndarray,
        z_full_train: np.ndarray | None = None,
    ) -> "MonotoneGeneticSpline":
        z_cal = np.asarray(z_cal, dtype=np.float64)
        cal_mu = float(z_cal.mean())
        cal_sd = float(z_cal.std()) if float(z_cal.std()) > 1e-8 else 1.0
        z_std = (z_cal - cal_mu) / cal_sd
        self.knots_ = np.quantile(z_std, self.quantiles)

        # Align scoring-time standardization to the full-fold model's training genetic
        # score distribution (strictly training fold only) so inner-vs-full scale
        # differences do not shift knot alignment at prediction time.
        z_ref = z_cal if z_full_train is None else np.asarray(z_full_train, dtype=np.float64)
        self.z_mean_ = float(z_ref.mean())
        self.z_sd_ = float(z_ref.std()) if float(z_ref.std()) > 1e-8 else 1.0

        C_std = self.cscale_.fit_transform(C)
        B = self._basis(z_std)  # (n, 1 + 2K)
        p_c = C_std.shape[1]
        p_b = B.shape[1]
        X_lin = np.column_stack([np.ones(len(y)), C_std])
        n = float(len(y))

        # Target weight vector for identity link on z_std: w_id = cal_sd, hinges = 0
        w_target = np.zeros(p_b, dtype=np.float64)
        w_target[0] = cal_sd

        init_cov = np.linalg.lstsq(X_lin, y - z_cal, rcond=None)[0]
        x0 = np.concatenate([init_cov, w_target])
        bounds = [(None, None)] * (1 + p_c) + [(0.0, None)] * p_b

        def loss_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
            cov_p = params[: 1 + p_c]
            w_p = params[1 + p_c :]
            resid = X_lin @ cov_p + B @ w_p - y
            diff_w = w_p - w_target
            loss = float(np.mean(resid ** 2) + self.l2 * np.sum(diff_w ** 2))
            g_cov = (2.0 / n) * (X_lin.T @ resid)
            g_w = (2.0 / n) * (B.T @ resid) + 2.0 * self.l2 * diff_w
            return loss, np.concatenate([g_cov, g_w])

        opt = minimize(
            loss_and_grad,
            x0,
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options={"maxiter": 300, "ftol": 1e-12},
        )
        self.intercept_ = float(opt.x[0])
        self.alpha_cov_ = opt.x[1 : 1 + p_c].copy()
        self.w_spline_ = opt.x[1 + p_c :].copy()
        self.opt_success_ = bool(opt.success)
        return self

    def transform_genetic(self, z: np.ndarray) -> np.ndarray:
        z_std = (np.asarray(z, dtype=np.float64) - self.z_mean_) / self.z_sd_
        return self._basis(z_std) @ self.w_spline_

    def predict(self, z: np.ndarray, C: np.ndarray) -> np.ndarray:
        C_std = self.cscale_.transform(C)
        return self.intercept_ + C_std @ self.alpha_cov_ + self.transform_genetic(z)


class FrozenMoEVariant:
    """Fold-safe MoEPRS wrapper aligned exactly with Stage 2 (raw C, fold-scaled S).

    Standardizes S within each fitting fold (a no-op on full training where Stage 1
    target_scores.csv is already standardized on idx_train) and passes raw C into
    MoEPRS so the baseline configuration reproduces Stage 2 identically.
    """

    def __init__(self, config: dict, inner_seed: int = 0):
        self.config = dict(config)
        self.inner_seed = int(inner_seed)
        self.sscale = StandardScaler()
        self.spline: MonotoneGeneticSpline | None = None
        self.inner_fits_used = 0

    def _moe_kwargs(self) -> dict:
        expert_mode = "power" if self.config["link"] == "power" else "linear"
        return {
            "n_pc": self.config["n_pc"],
            "l2_gate": self.config["l2_gate"],
            "gate": self.config["gate"],
            "expert": expert_mode,
            "n_em": 40,
            "tol": 1e-6,
            "seed": 0,
        }

    def fit(self, S: np.ndarray, C: np.ndarray, y: np.ndarray) -> "FrozenMoEVariant":
        s = self.sscale.fit_transform(S)
        moe_kw = self._moe_kwargs()
        self.model = MoEPRS(**moe_kw).fit(s, C, y)

        if self.config["link"] == "monotone_spline":
            # Inner 2-fold cross-fitting on the fitting fold only so spline
            # calibration never uses the labels of scored individuals.
            inner_kf = KFold(n_splits=2, shuffle=True, random_state=self.inner_seed)
            z_inner = np.empty(len(y), dtype=np.float64)
            for itr, iva in inner_kf.split(y):
                self.inner_fits_used += 1
                s_sc = StandardScaler()
                s_itr = s_sc.fit_transform(S[itr])
                m_in = MoEPRS(**moe_kw).fit(s_itr, C[itr], y[itr])
                s_iva = s_sc.transform(S[iva])
                z_inner[iva] = (
                    m_in.mixing(C[iva]) * m_in._expert_basis(s_iva) * m_in.gamma
                ).sum(axis=1)
            z_full_train = (
                self.model.mixing(C) * self.model._expert_basis(s) * self.model.gamma
            ).sum(axis=1)
            self.spline = MonotoneGeneticSpline().fit(
                z_inner, C, y, z_full_train=z_full_train
            )
        return self

    def mixing(self, C: np.ndarray) -> np.ndarray:
        return self.model.mixing(C)

    def raw_genetic(self, S: np.ndarray, C: np.ndarray) -> np.ndarray:
        s = self.sscale.transform(S)
        return (self.model.mixing(C) * self.model._expert_basis(s) * self.model.gamma).sum(axis=1)

    def genetic(self, S: np.ndarray, C: np.ndarray) -> np.ndarray:
        z = self.raw_genetic(S, C)
        if self.spline is not None:
            return self.spline.transform_genetic(z)
        return z

    def predict(self, S: np.ndarray, C: np.ndarray) -> np.ndarray:
        s = self.sscale.transform(S)
        if self.spline is not None:
            z = (self.model.mixing(C) * self.model._expert_basis(s) * self.model.gamma).sum(axis=1)
            return self.spline.predict(z, C)
        return self.model.predict(s, C)


def _compute_diagnostics(
    y: np.ndarray,
    pred: np.ndarray,
    baseline_pred: np.ndarray,
    genetic: np.ndarray,
    S: np.ndarray,
    C: np.ndarray,
    gate_weights: np.ndarray,
    expert_names: list[str],
) -> dict:
    """Compute held-out OOF diagnostics targeting gate and link defects."""
    residual = y - pred
    gain = (y - baseline_pred) ** 2 - (y - pred) ** 2
    z_c = genetic - genetic.mean()

    # 1. Targeted PRS-by-PC residual associations (more specific gate-defect signal)
    pcs = C[:, 2:7]  # PC1..PC5
    best_lin = {"pair": "", "corr": 0.0}
    best_quad = {"pair": "", "corr": 0.0}
    for k, ename in enumerate(expert_names):
        sk = S[:, k]
        for j in range(pcs.shape[1]):
            c_lin = _safe_corr(residual, sk * pcs[:, j])
            if abs(c_lin) > abs(best_lin["corr"]):
                best_lin = {"pair": f"{ename}xPC{j + 1}", "corr": c_lin}
            c_quad = _safe_corr(residual, sk * (pcs[:, j] ** 2))
            if abs(c_quad) > abs(best_quad["corr"]):
                best_quad = {"pair": f"{ename}xPC{j + 1}^2", "corr": c_quad}

    # 2. Genetic-link curvature diagnostics
    resid_z2_corr = _safe_corr(residual, z_c ** 2)
    resid_z3_corr = _safe_corr(residual, z_c ** 3)
    # Incremental R^2 of adding z^2 to residual regression on [1, z]
    X1 = np.column_stack([np.ones(len(y)), z_c])
    X2 = np.column_stack([X1, z_c ** 2])
    ss_tot = float(np.sum((residual - residual.mean()) ** 2)) + 1e-12
    ss1 = float(np.sum((residual - X1 @ np.linalg.lstsq(X1, residual, rcond=None)[0]) ** 2))
    ss2 = float(np.sum((residual - X2 @ np.linalg.lstsq(X2, residual, rcond=None)[0]) ** 2))
    quad_curv_r2 = max(0.0, (ss1 - ss2) / ss_tot)

    # 3. Ancestry-region OOF diagnostics (EUR-distance terciles in PC1-PC2: [most_EUR, mid_EUR, least_EUR])
    pc1 = C[:, 2]
    masks = eur_distance_tercile_masks(C, C)
    tercile_r2 = [round(float(incremental_r2(y[m], pred[m], C[m])), 5) for m in masks]
    tercile_mse = [round(float(np.mean((y[m] - pred[m]) ** 2)), 5) for m in masks]

    # 4. Calibration & gate stability
    cal_slope = float(np.polyfit(pred, y, 1)[0]) if float(np.std(pred)) > 1e-12 else float("nan")
    gate_entropy = float(
        -np.sum(gate_weights * np.log(np.clip(gate_weights, 1e-12, 1.0)), axis=1).mean()
    )
    gate_max_mean = float(gate_weights.max(axis=1).mean())

    mean_gain = float(gain.mean())
    gain_se = float(gain.std(ddof=1) / np.sqrt(len(gain)))
    gain_z = (mean_gain / gain_se) if gain_se > 1e-12 else 0.0

    return {
        "oof_incremental_r2": round(float(incremental_r2(y, pred, C)), 6),
        "oof_mse": round(float(np.mean((y - pred) ** 2)), 6),
        "paired_mse_gain": round(mean_gain, 6),
        "conditional_gain_se": round(gain_se, 6),
        "paired_mse_gain_z": round(gain_z, 3),
        "oof_calibration_slope": round(cal_slope, 4),
        "residual_pc1_correlation": round(_safe_corr(residual, pc1), 4),
        "max_prs_x_pc_resid_corr": round(best_lin["corr"], 4),
        "max_prs_x_pc_pair": best_lin["pair"],
        "max_prs_x_pc2_resid_corr": round(best_quad["corr"], 4),
        "max_prs_x_pc2_pair": best_quad["pair"],
        "residual_genetic_sq_corr": round(resid_z2_corr, 4),
        "residual_genetic_cube_corr": round(resid_z3_corr, 4),
        "genetic_quadratic_curvature_r2": round(quad_curv_r2, 5),
        "oof_r2_eur_dist_terciles": tercile_r2,
        "oof_mse_eur_dist_terciles": tercile_mse,
        "gate_mean_entropy": round(gate_entropy, 4),
        "gate_max_weight_mean": round(gate_max_mean, 4),
    }


class Stage3CVEvaluator:
    """Common 3-fold training-CV evaluator with budget, caching, and confirmation."""

    def __init__(self, dataset, budget: int = 12, seed: int = 0):
        if budget < 1:
            raise ValueError("budget must be positive")
        self.d = dataset
        self.budget = int(budget)
        self.seed = int(seed)
        self.used = 0
        self.outer_fit_count = 0
        self.inner_fit_count = 0
        self.cache_hits = 0
        self.failed_evaluations = 0
        self.records: dict[str, dict] = {}
        self.predictions: dict[str, np.ndarray] = {}
        self.finalized = False

        self.S, _, self.C, self.y, _ = dataset.part("train")
        self.folds = list(KFold(n_splits=3, shuffle=True, random_state=self.seed).split(self.y))
        self.baseline_name = self.evaluate(
            **BASELINE_CONFIG, reason="Required frozen Stage 2 baseline"
        )["name"]

    def evaluate(
        self,
        n_pc: int = 10,
        l2_gate: float = 0.01,
        gate: str = "linear",
        link: str = "identity",
        reason: str = "",
    ) -> dict:
        if self.finalized:
            raise RuntimeError("Search is already finalized")
        cfg = validate_config(n_pc, l2_gate, gate, link)
        name = config_name(cfg)
        if name in self.records:
            self.cache_hits += 1
            cached = dict(self.records[name])
            cached["cached"] = True
            cached["evaluations_remaining"] = self.budget - self.used
            return cached
        if self.used >= self.budget:
            raise RuntimeError(
                f"Candidate budget of {self.budget} exhausted; call select_variant on an evaluated candidate."
            )

        self.used += 1
        t0 = time.monotonic()
        n = len(self.y)
        pred = np.empty(n, dtype=np.float64)
        genetic = np.empty(n, dtype=np.float64)
        gate_w = np.empty((n, self.S.shape[1]), dtype=np.float64)
        inner_added = 0

        try:
            for fold_idx, (tr, va) in enumerate(self.folds):
                self.outer_fit_count += 1
                m = FrozenMoEVariant(cfg, inner_seed=self.seed * 10 + fold_idx).fit(
                    self.S[tr], self.C[tr], self.y[tr]
                )
                inner_added += m.inner_fits_used
                self.inner_fit_count += m.inner_fits_used

                gw_va = m.mixing(self.C[va])
                if not (
                    np.isfinite(gw_va).all()
                    and gw_va.min() >= 0.0
                    and np.allclose(gw_va.sum(axis=1), 1.0, atol=1e-8)
                ):
                    raise ValueError("Invalid gate weights (non-finite, negative, or row sum != 1)")
                p_va = m.predict(self.S[va], self.C[va])
                if not np.isfinite(p_va).all():
                    raise ValueError("Non-finite OOF predictions")

                pred[va] = p_va
                genetic[va] = m.genetic(self.S[va], self.C[va])
                gate_w[va] = gw_va

            baseline = self.predictions[self.baseline_name] if self.predictions else pred
            diag = _compute_diagnostics(
                y=self.y,
                pred=pred,
                baseline_pred=baseline,
                genetic=genetic,
                S=self.S,
                C=self.C,
                gate_weights=gate_w,
                expert_names=list(self.d.panel),
            )
            rec = {
                "name": name,
                "ok": True,
                "cached": False,
                "config": cfg,
                "reason": reason,
                **diag,
            }
            self.predictions[name] = pred
        except Exception as exc:
            self.failed_evaluations += 1
            rec = {
                "name": name,
                "ok": False,
                "cached": False,
                "config": cfg,
                "reason": reason,
                "error": str(exc),
            }
            if not self.predictions:
                raise RuntimeError("Baseline fitting failed") from exc

        rec.update(
            {
                "seconds": round(time.monotonic() - t0, 3),
                "candidate_evaluations_used": self.used,
                "evaluations_remaining": self.budget - self.used,
                "outer_fold_fits_total": self.outer_fit_count,
                "inner_spline_fits_added": inner_added,
                "inner_spline_fits_total": self.inner_fit_count,
            }
        )
        self.records[name] = rec
        return rec

    def diagnose(self, name: str) -> dict:
        """Return full diagnostic breakdown for an already evaluated candidate."""
        if name not in self.records:
            raise ValueError(f"Unknown candidate '{name}'; evaluate it first or check history.")
        return dict(self.records[name])

    def history(self) -> dict:
        """Return compact history sorted by oof_mse plus remaining budget."""
        ok_recs = sorted(
            (r for r in self.records.values() if r.get("ok")),
            key=lambda r: r["oof_mse"],
        )
        failed_recs = [r for r in self.records.values() if not r.get("ok")]
        summary = [
            {
                "name": r["name"],
                "config": r["config"],
                "oof_mse": r["oof_mse"],
                "oof_incremental_r2": r["oof_incremental_r2"],
                "paired_mse_gain": r["paired_mse_gain"],
                "conditional_gain_se": r["conditional_gain_se"],
                "paired_mse_gain_z": r["paired_mse_gain_z"],
                "max_prs_x_pc_resid_corr": r["max_prs_x_pc_resid_corr"],
                "max_prs_x_pc2_resid_corr": r["max_prs_x_pc2_resid_corr"],
                "residual_genetic_sq_corr": r["residual_genetic_sq_corr"],
                "reason": r["reason"],
            }
            for r in ok_recs
        ]
        return {
            "baseline_name": self.baseline_name,
            "evaluated_count": self.used,
            "remaining_budget": self.budget - self.used,
            "cache_hits": self.cache_hits,
            "failed_count": self.failed_evaluations,
            "ranked_by_oof_mse": summary,
            "failed": [{"name": r["name"], "error": r.get("error", "")} for r in failed_recs],
        }

    def finalize(self, proposed_name: str, out_dir: Path | str, selection_reason: str = "") -> dict:
        """Fit baseline and proposed candidate on full train, confirm once on val, export test."""
        if self.finalized:
            raise RuntimeError("Confirmation has already been executed")
        if proposed_name not in self.predictions:
            raise ValueError(f"Candidate '{proposed_name}' was not successfully evaluated")
        self.finalized = True

        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)

        S_tr, _, C_tr, y_tr, _ = self.d.part("train")
        S_va, _, C_va, y_va, iv = self.d.part("val")
        S_te, _, C_te, _, it = self.d.part("test")

        t0 = time.monotonic()
        final_models: dict[str, FrozenMoEVariant] = {}
        confirmation: dict[str, dict] = {}
        final_outer_fits = 0
        final_inner_fits = 0

        for key in dict.fromkeys([self.baseline_name, proposed_name]):
            final_outer_fits += 1
            m = FrozenMoEVariant(self.records[key]["config"], inner_seed=self.seed + 99).fit(
                S_tr, C_tr, y_tr
            )
            final_inner_fits += m.inner_fits_used
            pv = m.predict(S_va, C_va)
            gw_va = m.mixing(C_va)
            if not (
                np.isfinite(pv).all()
                and np.isfinite(gw_va).all()
                and np.allclose(gw_va.sum(axis=1), 1.0, atol=1e-8)
            ):
                raise ValueError(f"Confirmation sanity check failed for {key}")

            masks = eur_distance_tercile_masks(C_tr, C_va)
            cal_slope = float(np.polyfit(pv, y_va, 1)[0]) if float(np.std(pv)) > 1e-12 else float("nan")
            confirmation[key] = {
                "validation_mse": float(np.mean((y_va - pv) ** 2)),
                "validation_incremental_r2": float(incremental_r2(y_va, pv, C_va)),
                "validation_calibration_slope": cal_slope,
                "validation_r2_eur_dist_terciles": [
                    float(incremental_r2(y_va[mk], pv[mk], C_va[mk])) for mk in masks
                ],
                "oof_mse": float(self.records[key]["oof_mse"]),
                "oof_incremental_r2": float(self.records[key]["oof_incremental_r2"]),
            }
            final_models[key] = m

        # Predeclared confirmation rule: retain Stage 2 if candidate validation MSE is worse.
        base_mse = confirmation[self.baseline_name]["validation_mse"]
        prop_mse = confirmation[proposed_name]["validation_mse"]
        confirmed = bool(prop_mse <= base_mse)
        chosen = proposed_name if confirmed else self.baseline_name

        # Export frozen test predictions for both Stage 2 baseline and final selected model
        for label, key in [("stage2_moe", self.baseline_name), ("selected", chosen)]:
            pt = final_models[key].predict(S_te, C_te)
            if not np.isfinite(pt).all():
                raise ValueError(f"Non-finite test predictions for {key}")
            pd.DataFrame({"iid": it, "prediction": pt}).to_csv(
                out / f"{label}_predictions.csv", index=False
            )

        # Also save frozen validation predictions for paired diagnostic reporting
        val_preds = pd.DataFrame(
            {
                "iid": iv,
                "stage2_moe": final_models[self.baseline_name].predict(S_va, C_va),
                "proposed": final_models[proposed_name].predict(S_va, C_va),
                "selected": final_models[chosen].predict(S_va, C_va),
            }
        )
        val_preds.to_csv(out / "validation_predictions.csv", index=False)

        result = {
            "scenario": self.d.scenario,
            "replicate": int(self.d.replicate),
            "baseline_name": self.baseline_name,
            "proposed": proposed_name,
            "selection_reason": selection_reason,
            "confirmed_on_validation": confirmed,
            "selected": chosen,
            "fell_back_to_stage2": bool(proposed_name != self.baseline_name and not confirmed),
            "confirmation_rule": "retain Stage 2 baseline if proposed validation MSE > Stage 2 validation MSE",
            "confirmation": confirmation,
            "search_candidate_evaluations": self.used,
            "search_cache_hits": self.cache_hits,
            "search_failed_evaluations": self.failed_evaluations,
            "search_outer_fold_fits": self.outer_fit_count,
            "search_inner_spline_fits": self.inner_fit_count,
            "confirmation_outer_fits": final_outer_fits,
            "confirmation_inner_spline_fits": final_inner_fits,
            "confirmation_seconds": round(time.monotonic() - t0, 3),
            "experiments": list(self.records.values()),
        }
        (out / "cv_results.json").write_text(json.dumps(result, indent=2) + "\n")
        return result
