"""Stage 3 batch runner: frozen Qwen agent vs. matched random search vs. Stage 2.

Runs all three Stage 3 methods across all scenarios and replicates using the
five fixed Stage 1 VIPRS experts, identical 3-fold training CV splits,
12-candidate budget (including Stage 2 baseline), 96-configuration permitted
MoE space, and predeclared single validation confirmation rule.

Supports automatic checkpoint/resume: if a controller's outputs already exist
for a (scenario, replicate), it is loaded from disk unless --force is passed.

Usage:
    .venv/bin/python src/stage3/run_stage3.py --out outputs/stage3
"""
from __future__ import annotations

import argparse
import importlib.metadata as im
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from harness import SCENARIOS
from paired_contrasts import summarize as paired_summarize
from prsdata import n_replicates
from src.stage3.evaluator import (
    BASELINE_CONFIG,
    PERMITTED_GATES,
    PERMITTED_L2_GATE,
    PERMITTED_LINKS,
    PERMITTED_N_PC,
    SPLINE_L2_PENALTY,
    SPLINE_QUANTILES,
)
from src.stage3.qwen_agent import SYSTEM_PROMPT, run_qwen_agent
from src.stage3.random_search import run_random_search

METHODS = ["stage2_moe", "random_search", "qwen_agent"]


def _collect_env_metadata() -> dict:
    pkgs = {}
    for p in ["numpy", "pandas", "scipy", "scikit-learn", "matplotlib", "ollama"]:
        try:
            pkgs[p] = im.version(p)
        except Exception:
            pkgs[p] = "unknown"
    ollama_ver = "unknown"
    try:
        out = subprocess.check_output(["ollama", "--version"], text=True, stderr=subprocess.STDOUT)
        ollama_ver = out.strip()
    except Exception:
        pass
    cpu = "unknown"
    mem_bytes = None
    try:
        cpu = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
        mem_bytes = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip())
    except Exception:
        pass
    return {
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu": cpu,
        "ram_gb": round(mem_bytes / (1024 ** 3), 1) if mem_bytes else None,
        "ollama_version": ollama_ver,
        "packages": pkgs,
    }


def _extract_controller_rows(
    scenario: str,
    replicate: int,
    is_dev: bool,
    qwen_trace: dict,
    rand_log: dict,
) -> tuple[list[dict], list[dict]]:
    """Build summary result rows (3 methods) and per-candidate rows for one dataset."""
    q_cv = qwen_trace["confirmation_result"]
    r_cv = rand_log["confirmation_result"]
    base_name = q_cv["baseline_name"]

    # Sanity check: Stage 2 baseline confirmation must match identically across both controllers
    qb = q_cv["confirmation"][base_name]
    rb = r_cv["confirmation"][base_name]
    if abs(qb["validation_mse"] - rb["validation_mse"]) > 1e-10:
        raise ValueError(
            f"Baseline confirmation mismatch on {scenario} rep {replicate}: "
            f"{qb['validation_mse']} vs {rb['validation_mse']}"
        )

    def _method_row(method: str, cv: dict, log: dict | None) -> dict:
        sel = base_name if method == "stage2_moe" else cv["selected"]
        prop = base_name if method == "stage2_moe" else cv["proposed"]
        m = cv["confirmation"][sel]
        t1, t2, t3 = m["validation_r2_eur_dist_terciles"]
        return {
            "scenario": scenario,
            "replicate": int(replicate),
            "is_dev": bool(is_dev),
            "method": method,
            "val_incremental_r2": float(m["validation_incremental_r2"]),
            "val_mse": float(m["validation_mse"]),
            "val_calibration_slope": float(m["validation_calibration_slope"]),
            "val_r2_most_eur": float(t1),
            "val_r2_mid_eur": float(t2),
            "val_r2_least_eur": float(t3),
            "oof_incremental_r2": float(m["oof_incremental_r2"]),
            "oof_mse": float(m["oof_mse"]),
            "proposed": prop,
            "selected": sel,
            "proposed_differs_from_stage2": bool(prop != base_name),
            "selected_differs_from_stage2": bool(sel != base_name),
            "confirmed_on_validation": True if method == "stage2_moe" else bool(cv["confirmed_on_validation"]),
            "fell_back_to_stage2": False if method == "stage2_moe" else bool(cv["fell_back_to_stage2"]),
            "candidate_evaluations": 1 if method == "stage2_moe" else int(cv["search_candidate_evaluations"]),
            "cache_hits": 0 if method == "stage2_moe" else int(cv["search_cache_hits"]),
            "failed_evaluations": 0 if method == "stage2_moe" else int(cv["search_failed_evaluations"]),
            "search_outer_fold_fits": 3 if method == "stage2_moe" else int(cv["search_outer_fold_fits"]),
            "search_inner_spline_fits": 0 if method == "stage2_moe" else int(cv["search_inner_spline_fits"]),
            "confirmation_outer_fits": 1 if method == "stage2_moe" else int(cv["confirmation_outer_fits"]),
            "confirmation_inner_spline_fits": 0 if method == "stage2_moe" else int(cv["confirmation_inner_spline_fits"]),
            "llm_calls": int(log["llm_calls"]) if (log and "llm_calls" in log) else 0,
            "tool_calls_count": int(log["tool_calls_count"]) if (log and "tool_calls_count" in log) else 0,
            "turns_used": int(log["turns_used"]) if (log and "turns_used" in log) else 0,
            "agent_finalized_normally": bool(log["agent_finalized_normally"]) if (log and "agent_finalized_normally" in log) else True,
            "llm_seconds": float(log["llm_seconds"]) if (log and "llm_seconds" in log) else 0.0,
            "wall_clock_seconds": float(log["wall_clock_seconds"]) if (log and "wall_clock_seconds" in log) else 0.0,
        }

    method_rows = [
        _method_row("stage2_moe", q_cv, None),
        _method_row("random_search", r_cv, rand_log),
        _method_row("qwen_agent", q_cv, qwen_trace),
    ]

    cand_rows: list[dict] = []
    for ctrl_name, cv in [("random_search", r_cv), ("qwen_agent", q_cv)]:
        for rec in cv["experiments"]:
            cfg = rec["config"]
            cand_rows.append(
                {
                    "scenario": scenario,
                    "replicate": int(replicate),
                    "is_dev": bool(is_dev),
                    "controller": ctrl_name,
                    "name": rec["name"],
                    "ok": bool(rec.get("ok")),
                    "n_pc": cfg["n_pc"],
                    "l2_gate": cfg["l2_gate"],
                    "gate": cfg["gate"],
                    "link": cfg["link"],
                    "oof_incremental_r2": rec.get("oof_incremental_r2", np.nan),
                    "oof_mse": rec.get("oof_mse", np.nan),
                    "paired_mse_gain": rec.get("paired_mse_gain", np.nan),
                    "conditional_gain_se": rec.get("conditional_gain_se", np.nan),
                    "paired_mse_gain_z": rec.get("paired_mse_gain_z", np.nan),
                    "max_prs_x_pc_resid_corr": rec.get("max_prs_x_pc_resid_corr", np.nan),
                    "max_prs_x_pc2_resid_corr": rec.get("max_prs_x_pc2_resid_corr", np.nan),
                    "residual_genetic_sq_corr": rec.get("residual_genetic_sq_corr", np.nan),
                    "genetic_quadratic_curvature_r2": rec.get("genetic_quadratic_curvature_r2", np.nan),
                    "seconds": rec.get("seconds", np.nan),
                    "inner_spline_fits_added": rec.get("inner_spline_fits_added", 0),
                    "reason": rec.get("reason", ""),
                }
            )
    return method_rows, cand_rows


def _mean_se(arr: np.ndarray) -> tuple[float, float]:
    a = np.asarray(arr, dtype=np.float64)
    mean = float(a.mean())
    se = float(a.std(ddof=1) / np.sqrt(len(a))) if len(a) > 1 else float("nan")
    return mean, se


def _build_summaries(
    results_df: pd.DataFrame, dev_reps: set[int]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    metric_cols = [
        "val_incremental_r2",
        "val_mse",
        "val_calibration_slope",
        "val_r2_most_eur",
        "val_r2_mid_eur",
        "val_r2_least_eur",
        "oof_incremental_r2",
        "oof_mse",
        "candidate_evaluations",
        "search_outer_fold_fits",
        "search_inner_spline_fits",
        "wall_clock_seconds",
    ]
    all_reps = sorted(results_df["replicate"].unique())
    subsets = [
        ("all_replicates", all_reps),
        ("dev_only", [r for r in all_reps if r in dev_reps]),
        ("non_dev_only", [r for r in all_reps if r not in dev_reps]),
    ]

    # 1. Per-scenario + pooled method summaries
    s_rows: list[dict] = []
    for subset_name, reps in subsets:
        if not reps:
            continue
        sub_all = results_df[results_df["replicate"].isin(reps)]
        for sc_name, sc_df in [("pooled", sub_all)] + list(sub_all.groupby("scenario", sort=False)):
            for m in METHODS:
                mdf = sc_df[sc_df["method"] == m]
                row = {
                    "scenario": sc_name,
                    "method": m,
                    "replicate_subset": subset_name,
                    "n_runs": len(mdf),
                    "n_proposed_changed": int(mdf["proposed_differs_from_stage2"].sum()),
                    "n_selected_changed": int(mdf["selected_differs_from_stage2"].sum()),
                    "n_fell_back_to_stage2": int(mdf["fell_back_to_stage2"].sum()),
                }
                for col in metric_cols:
                    mean_v, se_v = _mean_se(mdf[col].to_numpy(float))
                    row[f"{col}_mean"] = mean_v
                    row[f"{col}_se"] = se_v
                s_rows.append(row)

    # 2. Paired within-replicate contrasts via starter paired_contrasts.summarize
    pairs = [
        ("qwen_agent", "stage2_moe"),
        ("random_search", "stage2_moe"),
        ("qwen_agent", "random_search"),
    ]
    contrast_metrics = [
        "val_incremental_r2",
        "val_mse",
        "val_r2_most_eur",
        "val_r2_mid_eur",
        "val_r2_least_eur",
    ]
    c_rows: list[dict] = []
    for subset_name, reps in subsets:
        if not reps:
            continue
        sub = results_df[results_df["replicate"].isin(reps)]
        for col in contrast_metrics:
            frame = sub[["scenario", "replicate", "method", col]].rename(columns={col: "score"})
            for cand, base in pairs:
                summ = paired_summarize(frame, baseline=base, candidate=cand)
                a = frame[frame["method"] == base].set_index(["scenario", "replicate"])["score"]
                b = frame[frame["method"] == cand].set_index(["scenario", "replicate"])["score"]
                delta_all = (b - a).dropna()
                for _, srow in summ.iterrows():
                    sc_name = srow["scenario"]
                    d_sc = delta_all if sc_name == "pooled" else delta_all.loc[sc_name]
                    c_rows.append(
                        {
                            "scenario": sc_name,
                            "replicate_subset": subset_name,
                            "n_pairs": int(srow["n_pairs"]),
                            "contrast": f"{cand}_minus_{base}",
                            "candidate": cand,
                            "baseline": base,
                            "metric": col,
                            "mean_diff": float(srow["mean_gain"]),
                            "se": float(srow["se"]),
                            "t": float(srow["t"]),
                            "wins_positive": int((d_sc > 0).sum()),
                            "wins_negative": int((d_sc < 0).sum()),
                            "ties": int((d_sc == 0).sum()),
                        }
                    )

    return pd.DataFrame(s_rows), pd.DataFrame(c_rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--stage1-root", default="outputs/stage1")
    ap.add_argument("--scenarios", nargs="+", default=SCENARIOS)
    ap.add_argument("--replicates", nargs="+", type=int, default=None)
    ap.add_argument("--dev-replicates", nargs="+", type=int, default=[0])
    ap.add_argument("--model", default="qwen3:8b")
    ap.add_argument("--budget", type=int, default=12)
    ap.add_argument("--max-turns", type=int, default=28)
    ap.add_argument("--cv-seed", type=int, default=0)
    ap.add_argument("--out", default="outputs/stage3")
    ap.add_argument("--force", action="store_true", help="Re-run even if checkpoint files exist.")
    args = ap.parse_args()

    out_root = Path(args.out)
    stage1_root = Path(args.stage1_root)
    dev_reps = set(args.dev_replicates)
    t_all = time.monotonic()

    all_method_rows: list[dict] = []
    all_cand_rows: list[dict] = []
    model_digest = "unknown"

    total_datasets = 0
    for sc in args.scenarios:
        sc_path = os.path.join(args.data_root, sc)
        reps = args.replicates if args.replicates is not None else list(range(n_replicates(sc_path)))
        total_datasets += len(reps)

    done_idx = 0
    for sc in args.scenarios:
        sc_path = os.path.join(args.data_root, sc)
        reps = args.replicates if args.replicates is not None else list(range(n_replicates(sc_path)))
        for r in reps:
            done_idx += 1
            rep_dir = out_root / sc / f"rep_{r}"
            q_dir = rep_dir / "qwen_agent"
            r_dir = rep_dir / "random_search"
            scores_path = str(stage1_root / sc / f"rep_{r}" / "target_scores.csv")
            if not Path(scores_path).exists():
                raise FileNotFoundError(f"Missing Stage 1 scores: {scores_path}")

            print(
                f"\n=== [{done_idx}/{total_datasets}] {sc} rep={r} ({'DEV' if r in dev_reps else 'ASSESS'}) ===",
                flush=True,
            )

            # 1. Matched seeded random search
            r_log_path = r_dir / "random_search_log.json"
            if (not args.force) and r_log_path.exists() and (r_dir / "selected_predictions.csv").exists():
                rand_log = json.loads(r_log_path.read_text())
                print(f"[random_search] loaded checkpoint: {r_log_path}", flush=True)
            else:
                rand_log = run_random_search(
                    data_path=sc_path,
                    replicate=r,
                    scores_path=scores_path,
                    out_dir=r_dir,
                    budget=args.budget,
                    cv_seed=args.cv_seed,
                    search_seed=r,
                    verbose=True,
                )

            # 2. Autonomous local Qwen agent
            q_trace_path = q_dir / "trace.json"
            if (not args.force) and q_trace_path.exists() and (q_dir / "selected_predictions.csv").exists():
                qwen_trace = json.loads(q_trace_path.read_text())
                print(f"[qwen_agent] loaded checkpoint: {q_trace_path}", flush=True)
            else:
                qwen_trace = run_qwen_agent(
                    data_path=sc_path,
                    replicate=r,
                    scores_path=scores_path,
                    out_dir=q_dir,
                    model=args.model,
                    budget=args.budget,
                    max_turns=args.max_turns,
                    cv_seed=args.cv_seed,
                    verbose=True,
                )

            if qwen_trace.get("model_digest", "unknown") != "unknown":
                model_digest = qwen_trace["model_digest"]

            # Copy unified top-level test predictions for all three methods
            shutil.copy2(q_dir / "stage2_moe_predictions.csv", rep_dir / "stage2_moe_predictions.csv")
            shutil.copy2(q_dir / "selected_predictions.csv", rep_dir / "qwen_agent_predictions.csv")
            shutil.copy2(r_dir / "selected_predictions.csv", rep_dir / "random_search_predictions.csv")

            # Verify exact match with frozen Stage 2 test predictions if outputs/stage2 exists
            s2_pred_path = Path("outputs/stage2") / sc / f"rep_{r}" / "stage2_moe_predictions.csv"
            if s2_pred_path.exists():
                p_s2 = pd.read_csv(s2_pred_path)["prediction"].to_numpy(float)
                p_s3 = pd.read_csv(rep_dir / "stage2_moe_predictions.csv")["prediction"].to_numpy(float)
                max_diff = float(np.max(np.abs(p_s3 - p_s2)))
                if max_diff > 1e-6:
                    raise ValueError(
                        f"Stage 3 baseline diverged from frozen Stage 2 on {sc} rep {r}: max_diff={max_diff:.2e}"
                    )

            m_rows, c_rows = _extract_controller_rows(
                scenario=sc,
                replicate=r,
                is_dev=(r in dev_reps),
                qwen_trace=qwen_trace,
                rand_log=rand_log,
            )
            all_method_rows.extend(m_rows)
            all_cand_rows.extend(c_rows)

    total_wall_s = time.monotonic() - t_all
    results_df = pd.DataFrame(all_method_rows)
    cands_df = pd.DataFrame(all_cand_rows)
    summary_df, contrasts_df = _build_summaries(results_df, dev_reps=dev_reps)

    summary_dir = out_root / "summary"
    summary_dir.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(summary_dir / "stage3_results_all.csv", index=False)
    cands_df.to_csv(summary_dir / "stage3_candidates_all.csv", index=False)
    summary_df.to_csv(summary_dir / "stage3_method_summary.csv", index=False)
    contrasts_df.to_csv(summary_dir / "stage3_paired_contrasts.csv", index=False)

    meta = {
        "environment": _collect_env_metadata(),
        "model": args.model,
        "model_digest": model_digest,
        "ollama_options": {"think": False, "temperature": 0, "num_predict": 2048},
        "budget": int(args.budget),
        "max_turns": int(args.max_turns),
        "cv_seed": int(args.cv_seed),
        "random_search_seed_rule": "replicate index (0..9), identical across scenarios",
        "dev_replicates": sorted(dev_reps),
        "candidate_space": {
            "n_pc": list(PERMITTED_N_PC),
            "l2_gate": list(PERMITTED_L2_GATE),
            "gate": list(PERMITTED_GATES),
            "link": list(PERMITTED_LINKS),
            "spline_l2_penalty": SPLINE_L2_PENALTY,
            "spline_quantiles": list(SPLINE_QUANTILES),
            "total_configs": len(PERMITTED_N_PC) * len(PERMITTED_L2_GATE) * len(PERMITTED_GATES) * len(PERMITTED_LINKS),
            "baseline": BASELINE_CONFIG,
        },
        "confirmation_rule": "retain Stage 2 baseline if proposed validation MSE > Stage 2 validation MSE",
        "system_prompt": SYSTEM_PROMPT,
        "n_datasets": total_datasets,
        "qwen_finalized_normally": int(results_df[results_df["method"] == "qwen_agent"]["agent_finalized_normally"].sum()),
        "batch_wall_clock_seconds": round(total_wall_s, 2),
    }
    (summary_dir / "stage3_run_metadata.json").write_text(json.dumps(meta, indent=2) + "\n")

    print("\n" + "=" * 88)
    print(f"Stage 3 batch complete in {total_wall_s / 60.0:.1f} min -> {out_root.resolve()}")
    print("=" * 88)

    for subset_label in ["all_replicates", "non_dev_only"]:
        sub_c = contrasts_df[
            (contrasts_df["replicate_subset"] == subset_label)
            & (contrasts_df["metric"] == "val_incremental_r2")
        ]
        if sub_c.empty:
            continue
        print(f"\nPaired validation incremental R^2 contrasts [{subset_label}]:")
        for sc in ["pooled"] + list(args.scenarios):
            s = sub_c[sub_c["scenario"] == sc].set_index("contrast")
            if s.empty:
                continue
            print(
                f"  {sc:18s} (n={int(s.iloc[0]['n_pairs']):2d}): "
                f"Qwen-Stage2={s.loc['qwen_agent_minus_stage2_moe','mean_diff']:+.4f}±{s.loc['qwen_agent_minus_stage2_moe','se']:.4f} | "
                f"Rand-Stage2={s.loc['random_search_minus_stage2_moe','mean_diff']:+.4f}±{s.loc['random_search_minus_stage2_moe','se']:.4f} | "
                f"Qwen-Rand={s.loc['qwen_agent_minus_random_search','mean_diff']:+.4f}±{s.loc['qwen_agent_minus_random_search','se']:.4f}"
            )


if __name__ == "__main__":
    main()
