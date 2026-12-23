"""Matched seeded random-search Stage 3 comparison controller.

Uses the EXACT same Stage3CVEvaluator, 96-configuration permitted space,
3-fold training CV splits, 12-candidate budget (including Stage 2 baseline),
five fixed Stage 1 VIPRS experts, and single validation confirmation rule as
src/stage3/qwen_agent.py.

Usage:
    .venv/bin/python src/stage3/random_search.py --data data/shared_effects --replicate 0 \
        --scores outputs/stage1/shared_effects/rep_0/target_scores.csv \
        --out outputs/stage3_dev/random_shared_rep0
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from harness import Dataset
from stage2_baselines import load_experts
from src.stage3.evaluator import (
    BASELINE_CONFIG,
    Stage3CVEvaluator,
    all_permitted_configs,
)


def run_random_search(
    data_path: str,
    replicate: int,
    scores_path: str | None,
    out_dir: Path | str,
    budget: int = 12,
    cv_seed: int = 0,
    search_seed: int | None = None,
    verbose: bool = True,
) -> dict:
    """Run seeded random search over the identical Stage 3 candidate space."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    t_total = time.monotonic()

    effective_search_seed = int(replicate) if search_seed is None else int(search_seed)

    d = load_experts(Dataset(str(data_path), replicate), scores_path)
    evaluator = Stage3CVEvaluator(d, budget=budget, seed=cv_seed)

    configs = [c for c in all_permitted_configs() if c != BASELINE_CONFIG]
    random.Random(effective_search_seed).shuffle(configs)

    for cfg in configs:
        if evaluator.used >= evaluator.budget:
            break
        evaluator.evaluate(
            **cfg, reason=f"Seeded random search order (seed={effective_search_seed})"
        )

    ok_recs = [r for r in evaluator.records.values() if r.get("ok")]
    best = min(
        ok_recs,
        key=lambda r: (r["oof_mse"], 0 if r["name"] == evaluator.baseline_name else 1),
    )
    reason = (
        f"Lowest 3-fold OOF MSE among {len(ok_recs)} evaluated candidates "
        f"(oof_mse={best['oof_mse']:.6f}, paired_mse_gain={best['paired_mse_gain']:+.6f})"
    )
    cv_result = evaluator.finalize(
        proposed_name=best["name"],
        out_dir=out,
        selection_reason=reason,
    )
    wall_seconds = time.monotonic() - t_total

    record = {
        "controller": "random_search",
        "scenario": d.scenario,
        "replicate": int(replicate),
        "scores_source": scores_path or "supplied_fallback",
        "cv_seed": int(cv_seed),
        "search_seed": effective_search_seed,
        "budget": int(budget),
        "wall_clock_seconds": round(wall_seconds, 3),
        "confirmation_result": cv_result,
    }
    (out / "random_search_log.json").write_text(json.dumps(record, indent=2) + "\n")

    if verbose:
        base_m = cv_result["confirmation"][cv_result["baseline_name"]]
        sel_m = cv_result["confirmation"][cv_result["selected"]]
        print(
            f"[random_search] {d.scenario} rep={replicate}: proposed={cv_result['proposed']} -> "
            f"selected={cv_result['selected']} (confirmed={cv_result['confirmed_on_validation']}) | "
            f"val_R2: base={base_m['validation_incremental_r2']:.4f} vs sel={sel_m['validation_incremental_r2']:.4f} | "
            f"val_MSE: base={base_m['validation_mse']:.5f} vs sel={sel_m['validation_mse']:.5f} | "
            f"evals={cv_result['search_candidate_evaluations']}/{budget}, "
            f"outer_fits={cv_result['search_outer_fold_fits']}, inner_fits={cv_result['search_inner_spline_fits']}, "
            f"time={wall_seconds:.1f}s",
            flush=True,
        )
    return record


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default="data/shared_effects")
    ap.add_argument("--replicate", type=int, default=0)
    ap.add_argument("--scores", help="Stage 1 target_scores.csv")
    ap.add_argument("--budget", type=int, default=12)
    ap.add_argument("--cv-seed", type=int, default=0)
    ap.add_argument("--search-seed", type=int, default=None)
    ap.add_argument("--out", default="outputs/stage3_dev/random_run")
    args = ap.parse_args()
    run_random_search(
        data_path=args.data,
        replicate=args.replicate,
        scores_path=args.scores,
        out_dir=args.out,
        budget=args.budget,
        cv_seed=args.cv_seed,
        search_seed=args.search_seed,
    )


if __name__ == "__main__":
    main()
