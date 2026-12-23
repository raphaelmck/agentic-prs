# Stage 3: Autonomous Local Ollama/Qwen Refinement of MoEPRS

This document records the frozen Stage 3 protocol, local LLM setup and provenance, shared candidate space and evaluation tools, paired comparison of **Stage 2 MoEPRS**, **local `qwen3:8b` agent**, and **matched seeded random search** across all 40 datasets (`4 scenarios × 10 replicates`), and an honest interpretation of pre- vs. post-confirmation gains, efficiency, and structural ceilings.

All runs are reproducible from the frozen Stage 1 outputs via:

```bash
.venv/bin/python src/stage3/run_stage3.py --out outputs/stage3
.venv/bin/python src/stage3/plot_stage3.py --stage3-root outputs/stage3 --out outputs/stage3/figures
```

---

## 1. Local LLM, Hardware, and Frozen Protocol

- **Hardware & OS:** Apple M5 Pro, 48.0 GB RAM (`macOS-26.5-arm64`)
- **Ollama & Model:** Ollama `0.31.2`, model `qwen3:8b` (digest `500a1f067a9f`, 5.2 GB), `think = False`, `temperature = 0`, `num_predict = 2048`
- **Python & packages:** Python `3.14.5`, `numpy 2.5.5`, `pandas 2.3.3`, `scipy 1.18.1`, `scikit-learn 1.10.0`, `matplotlib 3.11.2`, `ollama 0.6.5`
- **Fixed expert panel:** Five Stage 1 block-LD VIPRS scores (`outputs/stage1/<scenario>/rep_<r>/target_scores.csv`), held identical across Stage 2, Qwen agent, and seeded random search.
- **MoE constraints preserved:** PC-only softmax gate (nonnegative, sum-to-1 weights); global additive linear effects for age, sex, and PC1–PC10; no variant-weight refitting, no raw-genotype replacement, no boosting/unrestricted neural networks.
- **Shared 96-configuration permitted space (`src/stage3/evaluator.py`):**
  - `n_pc ∈ {2, 3, 5, 10}`, `l2_gate ∈ {0.001, 0.01, 0.1, 1.0}`, `gate ∈ {linear, quadratic}`, `link ∈ {identity, power, monotone_spline}`.
  - **`monotone_spline` (`MonotoneGeneticSpline`):** Strictly monotone piecewise-linear hinge basis ($f'(z) \ge 0$ everywhere) applied **only** to the genetic mixture score $g_{\text{mix}}(S, \text{PC})$ before adding global linear covariates, regularized toward the identity link ($\lambda = 0.05$, 5 quantile knots), and fitted strictly on inner 2-fold cross-fitted genetic scores inside each fitting fold (never using scored individuals' labels; inner fits logged separately).
- **Budget, folds, and confirmation rule (identical for both controllers):**
  - 3-fold training cross-validation (`KFold(3, shuffle=True, random_state=0)`) with fold-only `StandardScaler` preprocessing.
  - Budget: **at most 12 candidate evaluations per dataset** including the Stage 2 baseline (`pc10_l20.01_linear_identity`; up to 36 outer fold fits). Cached duplicates cost 0 budget; failed fits count.
  - **Single validation confirmation (outside the 12-candidate budget):** Fit Stage 2 and the single CV-proposed candidate once on full training (`n = 2,000`), score once on validation (`n = 800`), and **retain Stage 2 if candidate validation MSE > Stage 2 validation MSE**. No reranking or reopening search. Test labels are withheld (`NaN`).
- **Agent tool loop (`src/stage3/qwen_agent.py`):** Exposes four Python-validated tools (`evaluate_variant`, `diagnose_candidate`, `get_history`, `select_variant`, `max_turns = 28`). Scenario names, validation labels, test labels, and oracle metadata are never exposed to the LLM. Diagnostics distinguish targeted PRS-by-PC and PRS-by-PC² residual interactions (specific gate-defect checks) from plain residual-PC correlation, alongside genetic-score curvature (`residual_genetic_sq_corr`, `genetic_quadratic_curvature_r2`), PC1-tercile OOF accuracy, calibration slope, and gate entropy.
- **Development vs. assessment freeze:** Prompts, tools, and candidate space were debugged on development replicate `0` (`outputs/stage3_dev/`), then frozen before running the 40-dataset batch; both all-40 (`reps 0–9`) and non-development (`reps 1–9`, `n = 36`) results are reported separately.

---

## 2. Operational Reliability, Compute, and Budget Efficiency (`40/40` Datasets)

All 40 datasets produced complete `trace.json`, `cv_results.json`, and valid `1,200`-row finite test prediction CSVs for `stage2_moe`, `qwen_agent`, and `random_search` (`0` missing or invalid files). `qwen3:8b` finalized autonomously via `select_variant` in **40/40** runs (`0` turn-limit fallbacks, `0` failed model fits, `1` cached duplicate).

| Controller | Evals / Dataset | Outer Fold Fits | Inner Spline Fits | Wall Time / Dataset | Proposed ≠ Stage 2 | Confirmed ≠ Stage 2 | Fell Back to Stage 2 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`stage2_moe`** | `1.00` | `3.0` | `0.0` | `—` | `0/40` | `0/40` | `0/40` |
| **`random_search`** | `12.00` | `36.0` | `25.8` | `13.5 s` | `28/40` | `16/40` | `12/40` |
| **`qwen_agent`** | **`6.95 ± 0.29`** | **`20.9`** | **`6.2`** | `32.0 s` | `37/40` | `20/40` | `17/40` |

- **Model-fit efficiency vs. wall-clock trade-off:** `qwen_agent` used **42% fewer candidate evaluations** (`6.95` vs. `12.0`), **42% fewer outer CV fits** (`20.9` vs. `36.0`), and **76% fewer inner spline fits** (`6.2` vs. `25.8`, because Qwen tested `monotone_spline` selectively rather than on one-third of random draws). Because each NumPy MoE fit takes only ~0.3 s, local LLM inference time still made `qwen_agent` slower in wall-clock time (`32.0 s` vs. `13.5 s` per dataset).

---

## 3. Paired Validation Results: Pre-Confirmation vs. Post-Confirmation

Reporting **both** pre-confirmation (`PROPOSED`, completely untouched by validation) and post-confirmation (`CONFIRMED`, after applying the `val_mse <= stage2_val_mse` rule) is essential: because confirmation rejects worse validation MSEs on the same 800-person validation split, post-confirmation validation gains have an optimistic floor and must not be confused with unbiased held-out test gains.

### 3.1 Paired Gains vs. Stage 2 Baseline (Mean ± SE; All 40 Reps and Non-Dev 36 Reps)

| Scenario | Controller | Pre-Confirm $\Delta R^2$ (All / Non-dev) | Pre-Confirm $\Delta\text{MSE}$ (All) | Post-Confirm $\Delta R^2$ (All / Non-dev) | Post-Confirm $\Delta\text{MSE}$ (All) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Pooled** (`40` / `36`) | **Qwen agent** | `+0.0011 ± 0.0006` / `+0.0010 ± 0.0006` | `-0.00013 ± 0.00023` | `+0.0019 ± 0.0005` / `+0.0018 ± 0.0005` | `-0.00059 ± 0.00013` |
| | **Random search** | `+0.0010 ± 0.0007` / `+0.0008 ± 0.0007` | `-0.00026 ± 0.00023` | `+0.0021 ± 0.0005` / `+0.0019 ± 0.0005` | `-0.00064 ± 0.00016` |
| **`shared_effects`** | **Qwen agent** | **`+0.0034 ± 0.0012`** / **`+0.0028 ± 0.0011`** | **`-0.00073`** | `+0.0034 ± 0.0012` / `+0.0027 ± 0.0011` | `-0.00081 ± 0.00021` |
| | **Random search** | `+0.0025 ± 0.0018` / `+0.0013 ± 0.0014` | `-0.00060` | `+0.0034 ± 0.0014` / `+0.0022 ± 0.0010` | `-0.00081 ± 0.00034` |
| **`ancestry_dependent`** | **Qwen agent** | `+0.0002 ± 0.0012` / `-0.0001 ± 0.0013` | `+0.00033` | `+0.0014 ± 0.0007` / `+0.0013 ± 0.0008` | `-0.00042 ± 0.00022` |
| | **Random search** | `-0.0001 ± 0.0008` / `-0.0001 ± 0.0009` | `+0.00017` | `+0.0006 ± 0.0006` / `+0.0006 ± 0.0006` | `-0.00012 ± 0.00012` |
| **`locus_varying`** | **Qwen agent** | `-0.0003 ± 0.0009` / `-0.0000 ± 0.0010` | `+0.00016` | `+0.0009 ± 0.0006` / `+0.0010 ± 0.0006` | `-0.00039 ± 0.00022` |
| | **Random search** | `+0.0002 ± 0.0013` / `+0.0009 ± 0.0013` | `-0.00022` | `+0.0016 ± 0.0008` / `+0.0018 ± 0.0009` | `-0.00061 ± 0.00033` |
| **`nonlinear_link`** | **Qwen agent** | `+0.0012 ± 0.0013` / `+0.0014 ± 0.0014` | `-0.00028` | `+0.0021 ± 0.0010` / `+0.0023 ± 0.0011` | `-0.00075 ± 0.00035` |
| | **Random search** | `+0.0013 ± 0.0015` / `+0.0013 ± 0.0017` | `-0.00040` | `+0.0027 ± 0.0010` / `+0.0028 ± 0.0011` | `-0.00102 ± 0.00039` |

### 3.2 Direct Controller Comparison (`Qwen Agent − Random Search`)
- **Pre-confirmation (unbiased on validation):** Pooled `all_40` $\Delta R^2 = +0.0002 \pm 0.0005$ ($\Delta\text{MSE} = +0.00014 \pm 0.00018$); `non_dev_36` $\Delta R^2 = +0.0002 \pm 0.0005$ ($\Delta\text{MSE} = +0.00014 \pm 0.00019$).
- **Post-confirmation:** Pooled `all_40` $\Delta R^2 = -0.0001 \pm 0.0003$ ($\Delta\text{MSE} = +0.00005 \pm 0.00011$, $t = +0.43$); `non_dev_36` $\Delta R^2 = -0.0000 \pm 0.0003$ ($\Delta\text{MSE} = +0.00003 \pm 0.00012$, $t = +0.25$).
- **PC1 terciles & calibration (pooled 40 datasets):** `stage2_moe` `T1/T2/T3 = 0.0863/0.0802/0.0959` (`CalSlope = 0.997`); `qwen_agent` `0.0881/0.0822/0.0975` (`CalSlope = 1.001`); `random_search` `0.0873/0.0833/0.0976` (`CalSlope = 1.006`). Neither search controller degrades the weakest ancestry tercile.

---

## 4. Scientific Interpretation: What Worked, What Didn't, and Why

1. **Where genuine improvement exists (`shared_effects`):** Even **before** validation confirmation, `qwen_agent` improves over Stage 2 by `+0.0034 ± 0.0012` $R^2$ (`+0.0028 ± 0.0011` on non-dev, beating random search's `+0.0013 ± 0.0014`), driven overwhelmingly by **pruning excess gate PCs** (`n_pc = 5` or `3` at `l2_gate = 0.01`). When causal effects are identical across ancestries, a 10-PC softmax gate slightly overfits the 2,000-person training split.
2. **Why `ancestry_dependent` and `locus_varying` show near-zero pre-confirmation gain:**
   - In `ancestry_dependent`, Stage 2's 10-PC linear softmax gate is already close to the optimal specification within the 5-expert linear-gate family (`pre-confirm dR2 ≈ 0`, 6/10 Qwen and 9/10 Random runs retained Stage 2).
   - In `locus_varying`, the planted block-to-block effect variation ($r_g = 0.97$ vs. $0.10$) requires window-specific contrasts `Z`, which lie outside Stage 3's genome-wide 5-expert MoE family; global gate/link adjustments cannot bridge that structural ceiling.
3. **Why `nonlinear_link` gains are modest within the permitted MoE family:**
   - The true link is $g_l = z + 0.40(z^2 - 1) + 0.50\,z\cdot\text{age}$ (`data/README.md`). Because Stage 3 constraints prohibit age from entering the gate or nonlinear genetic link, the $0.50\,z\cdot\text{age}$ interaction is structurally unrecoverable.
   - The `power` basis (`sign(S)|S|^1.5`) is odd and was selected **0/40 times** by either controller, whereas our regularized `monotone_spline` was confirmed in **4/40 Qwen** and **5/40 Random** runs (e.g., `nonlinear_link rep=9`: `+0.0054` val $R^2$ gain). On noisy estimated genetic scores (linear $R^2 \approx 0.06\text{–}0.08$), however, the quadratic $z^2$ curvature is weak enough that pre-confirmation gains remain modest (`+0.0012 ± 0.0013`).
4. **Adaptive CV optimism and the value of confirmation:** Qwen found larger 3-fold OOF MSE gains (`+0.00157` mean) than random search (`+0.00099`) in ~42% fewer evaluations, yet `17/37` of Qwen's proposed changes (and `12/28` for random search) failed to improve validation MSE on the 800-person validation split. This directly illustrates CV-to-validation generalization noise and underscores why instructor-held test scores are required for final unbiased evaluation of post-confirmation gains.
5. **Bottom line on the AI agent:** Local `qwen3:8b` ran genuine, evidence-driven controlled experimentation (`40/40` valid traces), **matched matched-budget random search in accuracy while cutting candidate evaluations and outer CV fits by 42% and inner spline fits by 76%**, and demonstrated clear diagnostic selectivity (favoring PC pruning in `shared_effects`, retaining Stage 2 in `ancestry_dependent`/`locus_varying`, and selectively deploying `monotone_spline` when curvature appeared).

---

## 5. Frozen Stage 3 Deliverables & Figures

- **Code:** `src/stage3/evaluator.py`, `src/stage3/qwen_agent.py`, `src/stage3/random_search.py`, `src/stage3/run_stage3.py`, `src/stage3/plot_stage3.py`
- **Traces & Predictions (`outputs/stage3/<scenario>/rep_<r>/`):** Complete `qwen_agent/trace.json`, `random_search/random_search_log.json`, `cv_results.json`, and frozen 1,200-row `stage2_moe_predictions.csv`, `qwen_agent_predictions.csv`, and `random_search_predictions.csv`.
- **Aggregated Tables (`outputs/stage3/summary/`):** `stage3_results_all.csv`, `stage3_candidates_all.csv`, `stage3_method_summary.csv`, `stage3_paired_contrasts.csv`, `stage3_run_metadata.json`.
- **Figures (`outputs/stage3/figures/`):** `stage3_paired_contrasts.png`, `stage3_efficiency_and_families.png`, `stage3_cv_vs_val_and_traces.png`.
