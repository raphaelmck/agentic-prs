# Stage 3: Autonomous Local Ollama/Qwen Refinement of MoEPRS

This document records the frozen Stage 3 protocol, local LLM setup and provenance, exact Stage 2 baseline alignment, paired comparisons of **Stage 2 MoEPRS**, **local `qwen3:8b` agent**, and **matched seeded random search** across all 40 datasets (`4 scenarios × 10 replicates`), and an audited interpretation of pre- vs. post-confirmation gains, efficiency, trace quality, and structural ceilings.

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
- **Fixed expert panel & exact Stage 2 baseline alignment:** Uses the five fixed Stage 1 block-LD VIPRS scores (`outputs/stage1/<scenario>/rep_<r>/target_scores.csv`). `FrozenMoEVariant` (`src/stage3/evaluator.py`) standardizes `S` inside each CV fitting fold (an exact no-op at full `n = 2,000` where Stage 1 scores are already training-standardized) and passes **raw `C`** into `MoEPRS`—matching `stage2_baselines.py` and `outputs/stage2/` identically rather than adopting starter `cv_tools.py`'s `C` rescaling (which shifted Stage 2 validation $R^2$ by `+0.0012 ± 0.0003` by shrinking PC1–PC10 stds from `1.15–1.37` to `1.0`). Across all 40 datasets, Stage 3's `stage2_moe` test predictions match `outputs/stage2/` to `max |Δ| = 1.30e-09` (float64 rounding).
- **MoE constraints preserved:** PC-only softmax gate (nonnegative, sum-to-1 weights); global additive linear effects for age, sex, and PC1–PC10; no variant-weight refitting, raw-genotype replacement, or boosting/unrestricted neural networks.
- **Shared 96-configuration permitted space (`src/stage3/evaluator.py`):**
  - `n_pc ∈ {2, 3, 5, 10}`, `l2_gate ∈ {0.001, 0.01, 0.1, 1.0}`, `gate ∈ {linear, quadratic}`, `link ∈ {identity, power, monotone_spline}`.
  - **`monotone_spline` (`MonotoneGeneticSpline`):** Strictly monotone piecewise-linear hinge basis ($f'(z) \ge 0$ everywhere) applied **only** to the genetic mixture score $g_{\text{mix}}(S, \text{PC})$ before adding global linear covariates, regularized toward identity ($\lambda = 0.05$, 5 quantile knots), calibrated on inner 2-fold cross-fitted genetic scores inside each fitting fold (inner fits logged separately), and scale-aligned to the full-fold training genetic score distribution so inner-vs-full scale differences do not shift knot locations at prediction time.
- **Strictly symmetric selection, budget, and confirmation protocol:**
  - 3-fold training CV (`KFold(3, shuffle=True, random_state=0)`), budget **≤ 12 candidate evaluations** including Stage 2 baseline (`pc10_l20.01_linear_identity`; up to 36 outer fold fits). Duplicate queries are cached (0 budget); failed fits count.
  - **Identical CV selection rule for both controllers:** Both `qwen_agent` (enforced by `select_variant` validation) and `random_search` propose the evaluated candidate with the **lowest 3-fold OOF MSE** (ties broken in favor of Stage 2).
  - **Single validation confirmation (outside the 12-candidate budget):** Fit Stage 2 and the single CV-proposed candidate once on full training (`n = 2,000`), score once on validation (`n = 800`), and **retain Stage 2 if candidate validation MSE > Stage 2 validation MSE**. Test labels are withheld (`NaN`).
- **De-scripted agent loop (`src/stage3/qwen_agent.py`):** Exposes four Python-validated tools (`evaluate_variant`, `diagnose_candidate`, `get_history`, `select_variant`, `max_turns = 28`). The prompt provides no fixed step-by-step recipe or arbitrary numeric thresholds; every `evaluate_variant` call requires explicit `prior_reading` (interpretation of previous diagnostics) and `hypothesis` (motivation for the next test). Scenario names, validation labels, test labels, and oracle metadata are never exposed to the LLM.
- **Debug → Freeze → Assess hygiene:** The exact final prompt and tools were verified on development replicate `0` (`outputs/stage3_dev/frozen_v3_*`: `shared_effects`, `ancestry_dependent`, `nonlinear_link`), then frozen with zero further code changes before running the 40-dataset batch. Both all-40 (`reps 0–9`) and strictly unseen non-development (`reps 1–9`, `n = 36`) results are reported separately.

---

## 2. Operational Reliability, Compute, and Budget Efficiency (`40/40` Datasets)

All 40 datasets produced complete `trace.json`, `cv_results.json`, and valid `1,200`-row finite test prediction CSVs for `stage2_moe`, `qwen_agent`, and `random_search` (`0` missing or invalid files). `qwen3:8b` finalized autonomously via `select_variant` in **40/40** runs (`0` turn-limit fallbacks, `0` failed model fits, `36` cached duplicates handled at zero budget cost).

| Controller | Evals / Dataset | Outer Fold Fits | Inner Spline Fits | Wall Time / Dataset | Proposed ≠ Stage 2 | Confirmed ≠ Stage 2 | Fell Back to Stage 2 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`stage2_moe`** | `1.00` | `3.0` | `0.0` | `—` | `0/40` | `0/40` | `0/40` |
| **`random_search`** | `12.00` | `36.0` | `25.8` | `14.3 s` | `31/40` | `21/40` | `10/40` |
| **`qwen_agent`** | **`8.12 ± 0.27`** | **`24.4`** | **`19.4`** | `48.7 s` | `38/40` | **`28/40`** | `10/40` |

- **Efficiency caveat:** Because `random_search` has no early stopping and always exhausts all 12 evaluations, Qwen's lower evaluation count (`8.12` vs. `12.0`, `-32%` outer CV fits, `-25%` inner spline fits) is partly built into the comparison design. Furthermore, because each NumPy MoE fit takes only ~0.3 s, local LLM inference makes `qwen_agent` slower in wall-clock time (`48.7 s` vs. `14.3 s` per dataset).

---

## 3. Paired Validation Results: Pre-Confirmation vs. Post-Confirmation

We report **both** pre-confirmation (`PROPOSED`, completely untouched by validation) and post-confirmation (`CONFIRMED`, after applying `val_mse <= stage2_val_mse`) so unbiased CV-to-validation generalization is clearly separated from confirmation-selection optimism.

### 3.1 Paired Gains vs. Stage 2 Baseline (Mean ± SE; All 40 Reps and Non-Dev 36 Reps)

| Scenario | Controller | Pre-Confirm $\Delta R^2$ (All / Non-dev) | Pre-Confirm $\Delta\text{MSE}$ (All) | Post-Confirm $\Delta R^2$ (All / Non-dev) | Post-Confirm $\Delta\text{MSE}$ (All) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Pooled** (`40` / `36`) | **Qwen agent** | **`+0.0031 ± 0.0009`** / **`+0.0032 ± 0.0009`** | **`-0.00099 ± 0.00029`** | **`+0.0038 ± 0.0007`** / **`+0.0039 ± 0.0008`** | **`-0.00131 ± 0.00022`** |
| | **Random search** | `+0.0014 ± 0.0007` / `+0.0015 ± 0.0007` | `-0.00045 ± 0.00025` | `+0.0024 ± 0.0005` / `+0.0023 ± 0.0006` | `-0.00081 ± 0.00018` |
| **`shared_effects`** | **Qwen agent** | `+0.0031 ± 0.0016` / `+0.0029 ± 0.0018` | `-0.00075` | `+0.0036 ± 0.0014` / `+0.0035 ± 0.0015` | `-0.00092` |
| | **Random search** | `+0.0021 ± 0.0015` / `+0.0018 ± 0.0016` | `-0.00060` | `+0.0025 ± 0.0014` / `+0.0022 ± 0.0015` | `-0.00075` |
| **`ancestry_dependent`** | **Qwen agent** | `+0.0011 ± 0.0012` / `+0.0008 ± 0.0014` | `-0.00035` | `+0.0018 ± 0.0011` / `+0.0017 ± 0.0012` | `-0.00084` |
| | **Random search** | `+0.0003 ± 0.0010` / `-0.0002 ± 0.0010` | `+0.00010` | `+0.0012 ± 0.0007` / `+0.0008 ± 0.0006` | `-0.00025` |
| **`locus_varying`** | **Qwen agent** | `+0.0017 ± 0.0014` / `+0.0025 ± 0.0012` | `-0.00071` | `+0.0027 ± 0.0009` / `+0.0030 ± 0.0009` | `-0.00103` |
| | **Random search** | `+0.0003 ± 0.0017` / `+0.0015 ± 0.0014` | `-0.00033` | `+0.0020 ± 0.0010` / `+0.0023 ± 0.0011` | `-0.00082` |
| **`nonlinear_link`** | **Qwen agent** | **`+0.0065 ± 0.0021`** / **`+0.0067 ± 0.0024`** | **`-0.00214`** | **`+0.0070 ± 0.0019`** / **`+0.0073 ± 0.0021`** | **`-0.00244`** |
| | **Random search** | `+0.0027 ± 0.0016` / `+0.0028 ± 0.0018` | `-0.00098` | `+0.0037 ± 0.0012` / `+0.0039 ± 0.0013` | `-0.00140` |

### 3.2 Direct Controller Comparison (`Qwen Agent − Random Search`)
- **Pre-confirmation (unbiased on validation):**
  - Pooled (`all_40`): **`ΔR² = +0.00170 ± 0.00065`** ($t = +2.63$), **`ΔMSE = -0.00054 ± 0.00022`** ($t = -2.50$).
  - Unseen assessment (`non_dev_36`): **`ΔR² = +0.00179 ± 0.00071`** ($t = +2.51$), **`ΔMSE = -0.00053 ± 0.00024`** ($t = -2.22$).
- **Post-confirmation:**
  - Pooled (`all_40`): **`ΔR² = +0.00140 ± 0.00052`** ($t = +2.69$), **`ΔMSE = -0.00050 ± 0.00017`** ($t = -3.02$).
  - Unseen assessment (`non_dev_36`): **`ΔR² = +0.00156 ± 0.00057`** ($t = +2.73$), **`ΔMSE = -0.00052 ± 0.00018`** ($t = -2.81$).
- **EUR-distance ancestry terciles (`[most_EUR / mid_EUR / least_EUR]` in standardized PC1–PC2, pooled 40 reps):**
  - `stage2_moe`: `0.1033 / 0.0819 / 0.0760` (`CalSlope = 0.989`)
  - `random_search`: `0.1058 / 0.0833 / 0.0783` (`CalSlope = 0.999`)
  - `qwen_agent`: **`0.1075 / 0.0855 / 0.0786`** (`CalSlope = 0.994`)
  - Improvements hold across all three terciles, including the **least-European** third.

---

## 4. Scientific Interpretation and Honest Trace Audit

1. **Where the AI agent clearly added value (`nonlinear_link` and pooled):**
   - In **`nonlinear_link`**, `qwen_agent` achieved **`+0.0067 ± 0.0024` pre-confirmation** (`+0.0073 ± 0.0021` post-confirmation) on unseen non-dev replicates—more than double `random_search`'s `+0.0028 ± 0.0018` (`+0.0039 ± 0.0013`)—and confirmed `monotone_spline` in **8/10** `nonlinear_link` replicates (vs. `1/10` for random search).
   - Once Qwen observed `monotone_spline` lowering `residual_genetic_sq_corr` and OOF MSE, it iteratively tuned gate complexity (`n_pc = 2, 3, 5`) around `monotone_spline` (e.g., `nonlinear_link rep=9`: `pc2_l20.01_linear_monotone_spline` lifted validation $R^2$ from `0.0946` to `0.1125`, `ΔMSE = -0.00277`). By contrast, random search sampled uniformly from 96 configs and rarely paired `monotone_spline` with an optimal reduced-PC gate.
   - Note that our empirical Stage 2 residual tests (`src/analysis/scenario_diagnostics.py`) showed `nonlinear_link` contains both quadratic genetic curvature (`extra R² = 0.0053`) and a much larger unpermitted `z * age` interaction (`extra R² = 0.0204`), so Qwen recovered essentially the entire reachable monotone-spline signal plus gate-PC pruning gains.
2. **Behavior in the other three scenarios:**
   - **`shared_effects` (`+0.0029 ± 0.0018` pre-confirm non-dev):** Gains came mainly from reducing gate PCs (`n_pc = 3` or `5`) and mild spline recalibration (`6/10` monotone_spline, `2/10` linear PC/L2, `2/10` retained Stage 2).
   - **`ancestry_dependent` (`+0.0008 ± 0.0014` pre-confirm non-dev):** Stage 2's 10-PC linear gate is already near-optimal within this model family; `5/10` Qwen runs and `7/10` Random runs retained Stage 2 (note: Qwen proposed a change in `8/10` runs and fell back on confirmation in `3/10`, while directly proposing Stage 2 in `2/10`).
   - **`locus_varying` (`+0.0025 ± 0.0012` pre-confirm non-dev):** Genome-wide PC pruning and calibration yielded modest gains, but as shown by our optional `window_weights` comparator (`+0.0061 ± 0.0038` over Stage 2 MoE exclusively in `locus_varying`), the block-varying signal requires locus-specific `Z` contrasts outside Stage 3's genome-wide 5-expert family.
3. **Honest audit of LLM limitations observed in the 40 traces:**
   - **Initial-move prior:** Even without a scripted recipe, `qwen3:8b` showed a strong initial habit—starting `35/40` runs with `pc5_l20.01_linear_power` (`4/40` with `pc10_l20.1_linear_power`, `1/40` with `pc5_l20.01_quadratic_monotone_spline`)—before adapting strongly from evaluation 2 onward (testing `monotone_spline` `36` times in `nonlinear_link` and `45` in `shared_effects` vs. only `18` times in `ancestry_dependent`, compared to random search's uniform `43` per scenario).
   - **Agent-proposed retention vs. confirmation fallback:** Qwen proactively proposed retaining Stage 2 in `2/40` runs (`ancestry_dependent rep 3`, `shared_effects` / `ancestry_dependent` where no candidate beat baseline OOF MSE); the remaining `10/12` Stage 2 retentions came from the predeclared validation confirmation fallback (`28/38 = 73.7%` confirmation rate for Qwen vs. `21/31 = 67.7%` for random search).
   - **Uncertainty phrasing slip:** Despite explicit prompt instructions not to call CV gains statistically significant/meaningful, `qwen3:8b` still included the phrase `"statistically meaningful"` (or `"statistically"`) in `23/40` `select_variant` summaries—a real small-LLM instruction-following limitation we report directly rather than hiding.

---

## 5. Oracle Assessment (Pending Instructor Feedback)

Per Section 8 of the project description, target test phenotypes (`split == 2`, `1,200` individuals per replicate) and instructor oracle metadata are withheld from the student package and were never accessed. All frozen test predictions for `stage2_moe`, `qwen_agent`, and `random_search` are exported in `outputs/stage3/<scenario>/rep_<r>/*_predictions.csv` (`iid,prediction`). Once instructor test scores and oracle comparators are returned after submission, we will compare validation vs. test $R^2$ side by side and separate source-score limitations (untyped causal variants), model-class restrictions (e.g., `z * age` in `nonlinear_link` and block contrasts `Z` in `locus_varying`), fitting error, and selection uncertainty.
