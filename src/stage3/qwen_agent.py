"""Autonomous local Ollama/Qwen Stage 3 refinement controller.

Uses the shared 3-fold training-CV evaluator (src/stage3/evaluator.py) over the
five fixed Stage 1 VIPRS experts. Never exposes scenario names, validation
labels, test labels, or oracle metadata to the LLM.

Usage:
    .venv/bin/python src/stage3/qwen_agent.py --data data/shared_effects --replicate 0 \
        --scores outputs/stage1/shared_effects/rep_0/target_scores.csv \
        --out outputs/stage3_dev/qwen_shared_rep0
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from harness import Dataset
from stage2_baselines import load_experts
from src.stage3.evaluator import (
    PERMITTED_GATES,
    PERMITTED_L2_GATE,
    PERMITTED_LINKS,
    PERMITTED_N_PC,
    Stage3CVEvaluator,
)

SYSTEM_PROMPT = f"""You are an autonomous statistical-genetics ML agent refining a fixed-expert MoEPRS model using 3-fold training cross-validation.

MODEL CONSTRAINTS (strictly enforced by Python tools):
- Source PRS weights are fixed (five ancestry-specific VIPRS experts).
- The softmax gate reads genetic PCs only (or quadratic/radial transforms of PCs); weights are nonnegative and sum to 1.
- Age and sex enter only as global linear additive covariates.
- Any nonlinear link acts only on the genetic mixture score before adding global covariates.

PERMITTED CONFIGURATION SPACE (96 total):
- n_pc: {list(PERMITTED_N_PC)} (number of genetic PCs in the gate)
- l2_gate: {list(PERMITTED_L2_GATE)} (L2 regularization on gate weights)
- gate: {list(PERMITTED_GATES)} ('linear' PCs or regularized 'quadratic' PC + radial basis)
- link: {list(PERMITTED_LINKS)} ('identity' linear experts, 'power' odd signed-power expert basis, or regularized aggregate 'monotone_spline' on the genetic mixture score)

BUDGET AND EVALUATION PROTOCOL:
- Total budget is 12 candidate evaluations INCLUDING the Stage 2 baseline (pc10_l20.01_linear_identity).
- Duplicate configurations are cached (0 budget cost). Invalid arguments return an error.
- Metrics come from 3-fold training cross-validation (OOF = out-of-fold). You have NO access to validation or test labels.
- After you call select_variant, Python runs ONE single validation confirmation check outside your budget (retaining Stage 2 if validation MSE is worse).

DIAGNOSTICS GUIDE (interpret evidence freely — do NOT follow a fixed checklist):
- Primary CV metric: lower oof_mse (equivalently positive paired_mse_gain vs Stage 2).
- Uncertainty: conditional_gain_se and paired_mse_gain_z are descriptive only (conditional on fixed fits, NOT corrected for fold overlap or adaptive selection). NEVER write "statistically significant" or "statistically meaningful" for any CV gain.
- Reference noise scale on n=2,000 training individuals: pure random correlations have typical magnitude ~ 1/sqrt(2000) ≈ 0.022. Correlations near ±0.02 or smaller are consistent with sampling noise; larger magnitudes point to structured residual signal.
- Gate diagnostics: plain residual_pc1_correlation alone does NOT prove a gate defect. Prefer targeted PRS-by-PC interactions (max_prs_x_pc_resid_corr, max_prs_x_pc2_resid_corr), gate_mean_entropy, and oof_r2_eur_dist_terciles ([most_EUR, mid_EUR, least_EUR]) when deciding whether to adjust n_pc, l2_gate, or gate='quadratic'.
- Link diagnostics: residual_genetic_sq_corr, residual_genetic_cube_corr, and genetic_quadratic_curvature_r2 measure residual nonlinearity against the genetic mixture score and indicate whether link='monotone_spline' or link='power' is worth testing.

HOW TO EXPERIMENT AND FINALIZE:
- In every evaluate_variant call, fill BOTH prior_reading (your interpretation of the latest diagnostics/result) and hypothesis (what this specific next configuration tests and why it responds to the evidence).
- Choose each next configuration based on what the diagnostics and prior outcomes actually show—adapt your search direction rather than repeating failed directions or following a fixed template across datasets.
- You may stop early once evidence plateaus or use up to 12 evaluations.
- Before calling select_variant, call get_history so you inspect the exact ranked table.
- Selection rule (strictly symmetric with the comparison controller and validated by Python): propose the evaluated candidate with the lowest 3-fold OOF MSE (retaining Stage 2 baseline pc10_l20.01_linear_identity whenever no evaluated candidate has lower OOF MSE).
"""


def _query_model_digest(client, model_name: str) -> str:
    try:
        listing = client.list()
        for m in getattr(listing, "models", []) or []:
            name = getattr(m, "model", None) or getattr(m, "name", "")
            if name == model_name or name.split(":")[0] == model_name:
                return str(getattr(m, "digest", ""))[:12]
    except Exception:
        pass
    return "unknown"


def run_qwen_agent(
    data_path: str,
    replicate: int,
    scores_path: str | None,
    out_dir: Path | str,
    model: str = "qwen3:8b",
    budget: int = 12,
    max_turns: int = 28,
    cv_seed: int = 0,
    ollama_host: str = "http://localhost:11434",
    verbose: bool = True,
) -> dict:
    """Run the autonomous Qwen Stage 3 agent on one scenario/replicate."""
    from ollama import Client

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    t_total = time.monotonic()

    d = load_experts(Dataset(str(data_path), replicate), scores_path)
    evaluator = Stage3CVEvaluator(d, budget=budget, seed=cv_seed)
    baseline_rec = evaluator.diagnose(evaluator.baseline_name)

    selected: dict | None = None
    tool_calls_count = 0

    def _best_evaluated() -> dict:
        ok = [r for r in evaluator.records.values() if r.get("ok")]
        # Tie-break strictly in favor of the Stage 2 baseline
        return min(ok, key=lambda r: (r["oof_mse"], 0 if r["name"] == evaluator.baseline_name else 1))

    def evaluate_variant(
        n_pc: int,
        l2_gate: float,
        gate: str,
        link: str,
        prior_reading: str,
        hypothesis: str,
    ) -> str:
        """Fit a permitted MoEPRS configuration with 3-fold training CV and return OOF diagnostics.

        Args:
            n_pc: Number of genetic PCs in the softmax gate (2, 3, 5, or 10).
            l2_gate: L2 regularization penalty on gate weights (0.001, 0.01, 0.1, or 1.0).
            gate: Gate feature basis ('linear' or 'quadratic').
            link: Genetic-score link ('identity', 'power', or 'monotone_spline').
            prior_reading: 1-2 sentences interpreting the previous result and diagnostics.
            hypothesis: 1-2 sentences stating what this configuration tests and why.
        """
        combined_reason = f"Reading: {prior_reading.strip()} | Hypothesis: {hypothesis.strip()}"
        rec = evaluator.evaluate(
            n_pc=n_pc, l2_gate=l2_gate, gate=gate, link=link, reason=combined_reason
        )
        if verbose:
            print(
                f"  [eval {rec.get('candidate_evaluations_used')}/{budget}] "
                f"{rec['name']} ok={rec['ok']} cached={rec.get('cached')} "
                f"oof_mse={rec.get('oof_mse')} gain={rec.get('paired_mse_gain')} "
                f"se={rec.get('conditional_gain_se')} z={rec.get('paired_mse_gain_z')}",
                flush=True,
            )
        if not rec.get("ok"):
            return json.dumps(rec)
        best = _best_evaluated()
        # Return concise core evidence + current best; deep tercile/entropy breakdown is in diagnose_candidate.
        compact = {
            "name": rec["name"],
            "cached": rec.get("cached", False),
            "config": rec["config"],
            "oof_mse": rec["oof_mse"],
            "oof_incremental_r2": rec["oof_incremental_r2"],
            "paired_mse_gain": rec["paired_mse_gain"],
            "conditional_gain_se": rec["conditional_gain_se"],
            "paired_mse_gain_z": rec["paired_mse_gain_z"],
            "max_prs_x_pc_resid_corr": rec["max_prs_x_pc_resid_corr"],
            "max_prs_x_pc2_resid_corr": rec["max_prs_x_pc2_resid_corr"],
            "residual_genetic_sq_corr": rec["residual_genetic_sq_corr"],
            "genetic_quadratic_curvature_r2": rec["genetic_quadratic_curvature_r2"],
            "best_so_far": {
                "name": best["name"],
                "oof_mse": best["oof_mse"],
                "paired_mse_gain": best["paired_mse_gain"],
            },
            "evaluations_remaining": rec["evaluations_remaining"],
        }
        return json.dumps(compact)

    def diagnose_candidate(name: str) -> str:
        """Return full OOF diagnostics for an already evaluated candidate.

        Args:
            name: Exact candidate name returned by evaluate_variant (or baseline).
        """
        return json.dumps(evaluator.diagnose(name))

    def get_history() -> str:
        """Return all evaluated candidates ranked by OOF MSE, failures, and remaining budget."""
        return json.dumps(evaluator.history())

    def select_variant(name: str, reason: str) -> str:
        """Finalize the lowest-OOF-MSE evaluated candidate before single validation confirmation.

        Args:
            name: Exact candidate name with the lowest OOF MSE (may be Stage 2 baseline).
            reason: Concise honest summary referencing OOF MSE, paired gain, and descriptive conditional SE.
        """
        nonlocal selected
        if name not in evaluator.predictions:
            raise ValueError(
                f"Cannot select '{name}': must be one of {list(evaluator.predictions.keys())}"
            )
        best = _best_evaluated()
        if name != best["name"]:
            raise ValueError(
                f"Predeclared symmetric selection rule requires selecting the lowest-OOF-MSE "
                f"evaluated candidate, which is '{best['name']}' (oof_mse={best['oof_mse']:.6f}, "
                f"paired_mse_gain={best['paired_mse_gain']:+.6f}), not '{name}' "
                f"(oof_mse={evaluator.records[name]['oof_mse']:.6f}). Call get_history or select '{best['name']}'."
            )
        selected = {"name": name, "reason": reason}
        return json.dumps({"selected": selected, "status": "finalized_for_confirmation"})

    tools = {
        "evaluate_variant": evaluate_variant,
        "diagnose_candidate": diagnose_candidate,
        "get_history": get_history,
        "select_variant": select_variant,
    }

    client = Client(host=ollama_host, timeout=300)
    model_digest = _query_model_digest(client, model)

    messages: list[dict] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                "The required frozen Stage 2 baseline has been evaluated on 3-fold training CV. "
                "Inspect its diagnostics and decide which permitted MoEPRS refinements to test "
                "(or whether to retain the baseline). Never guess metrics; use tools.\n\n"
                "Baseline diagnostics:\n" + json.dumps(baseline_rec, indent=2)
            ),
        },
    ]

    llm_calls = 0
    llm_seconds = 0.0
    turn = 0

    for turn in range(1, max_turns + 1):
        t_llm = time.monotonic()
        response = client.chat(
            model=model,
            messages=messages,
            tools=list(tools.values()),
            think=False,
            options={"temperature": 0, "num_predict": 2048},
        )
        llm_seconds += time.monotonic() - t_llm
        llm_calls += 1

        msg = response.message
        messages.append(msg.model_dump(exclude_none=True))

        if msg.tool_calls:
            for call in msg.tool_calls:
                tool_calls_count += 1
                fn_name = call.function.name
                fn_args = call.function.arguments or {}
                if fn_name not in tools:
                    res_str = json.dumps({"error": f"Unknown tool '{fn_name}'"})
                else:
                    try:
                        res_str = tools[fn_name](**fn_args)
                    except Exception as exc:
                        res_str = json.dumps({"error": str(exc)})
                messages.append(
                    {"role": "tool", "tool_name": fn_name, "content": res_str}
                )
            if selected is not None:
                break
        else:
            rem = evaluator.budget - evaluator.used
            messages.append(
                {
                    "role": "user",
                    "content": (
                        f"Please call a tool: evaluate_variant / diagnose_candidate / get_history "
                        f"({rem} evaluations remaining), or call select_variant to finalize."
                    ),
                }
            )

    agent_finalized_normally = selected is not None
    if selected is None:
        selected = {
            "name": evaluator.baseline_name,
            "reason": f"Fallback: agent did not call select_variant within {max_turns} turns",
        }

    cv_result = evaluator.finalize(
        proposed_name=selected["name"],
        out_dir=out,
        selection_reason=selected["reason"],
    )
    wall_seconds = time.monotonic() - t_total

    trace = {
        "controller": "qwen_agent",
        "scenario": d.scenario,
        "replicate": int(replicate),
        "scores_source": scores_path or "supplied_fallback",
        "model": model,
        "model_digest": model_digest,
        "ollama_options": {"think": False, "temperature": 0, "num_predict": 2048},
        "cv_seed": int(cv_seed),
        "budget": int(budget),
        "max_turns": int(max_turns),
        "turns_used": int(turn),
        "llm_calls": int(llm_calls),
        "tool_calls_count": int(tool_calls_count),
        "llm_seconds": round(llm_seconds, 3),
        "wall_clock_seconds": round(wall_seconds, 3),
        "agent_finalized_normally": agent_finalized_normally,
        "proposed": selected,
        "confirmation_result": cv_result,
        "messages": messages,
    }
    (out / "trace.json").write_text(json.dumps(trace, indent=2) + "\n")

    if verbose:
        base_m = cv_result["confirmation"][cv_result["baseline_name"]]
        sel_m = cv_result["confirmation"][cv_result["selected"]]
        print(
            f"[qwen_agent] {d.scenario} rep={replicate}: proposed={cv_result['proposed']} -> "
            f"selected={cv_result['selected']} (confirmed={cv_result['confirmed_on_validation']}) | "
            f"val_R2: base={base_m['validation_incremental_r2']:.4f} vs sel={sel_m['validation_incremental_r2']:.4f} | "
            f"val_MSE: base={base_m['validation_mse']:.5f} vs sel={sel_m['validation_mse']:.5f} | "
            f"evals={cv_result['search_candidate_evaluations']}/{budget}, "
            f"outer_fits={cv_result['search_outer_fold_fits']}, inner_fits={cv_result['search_inner_spline_fits']}, "
            f"time={wall_seconds:.1f}s",
            flush=True,
        )
    return trace


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default="data/shared_effects")
    ap.add_argument("--replicate", type=int, default=0)
    ap.add_argument("--scores", help="Stage 1 target_scores.csv")
    ap.add_argument("--model", default="qwen3:8b")
    ap.add_argument("--budget", type=int, default=12)
    ap.add_argument("--max-turns", type=int, default=28)
    ap.add_argument("--cv-seed", type=int, default=0)
    ap.add_argument("--out", default="outputs/stage3_dev/qwen_run")
    args = ap.parse_args()
    run_qwen_agent(
        data_path=args.data,
        replicate=args.replicate,
        scores_path=args.scores,
        out_dir=args.out,
        model=args.model,
        budget=args.budget,
        max_turns=args.max_turns,
        cv_seed=args.cv_seed,
    )


if __name__ == "__main__":
    main()
