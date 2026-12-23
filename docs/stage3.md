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
- **Fixed expert panel & exact Stage 2 baseline alignment:** Uses the five fixed Stage 1 block-LD VIPRS scores (`outputs/stage1/<scenario>/rep_<r>/target_scores.csv`). `FrozenMoEVariant` (`src/stage3/evaluator.py`) standardizes `S` inside each CV fitting fold (an exact no-op at full `n = 2,000` where Stage 1 scores are already training-standardized) and passes **raw `C`** into `MoEPRS`—matching `stage2_baselines.py` and `outputs/stage2/` identically rather than adopting starter `cv_tools.py`'s `C` rescaling (which shifted Stage 2 validation $R^2$ by `+0.0012 ± 0.0003` by shrinking PC1–PC10 stds from `1.15–1.37` to `1.0`). Across all 40 datasets, Stage 3's `stage2_moe` predictions match `outputs/stage2/` to `max |Δ| = 2.44e-09` on validation and `1.30e-09` on test (float64 rounding from Adam).
- **MoE constraints preserved:** PC-only softmax gate (nonnegative, sum-to-1 weights); global additive linear effects for age, sex, and PC1–PC10; no variant-weight refitting, raw-genotype replacement, or boosting/unrestricted neural networks.
- **Shared 96-configuration permitted space (`src/stage3/evaluator.py`):**
  - `n_pc ∈ {2, 3, 5, 10}`, `l2_gate ∈ {0.001, 0.01, 0.1, 1.0}`, `gate ∈ {linear, quadratic}`, `link ∈ {identity, power, monotone_spline}`.
  - **`monotone_spline` (`MonotoneGeneticSpline`):** Strictly monotone piecewise-linear hinge basis ($f'(z) \ge 0$ everywhere) applied **only** to the genetic mixture score $g_{\text{mix}}(S, \text{PC})$ before adding global linear covariates, regularized toward identity ($\lambda = 0.05$, 5 quantile knots), calibrated on inner 2-fold cross-fitted genetic scores inside each fitting fold (inner fits logged separately), and scale-aligned to the full-fold training genetic score distribution so inner-vs-full scale differences do not shift knot locations at prediction time.
  - **`power` link note:** `link = "power"` applies the starter fixed signed power transform ($\text{sign}(z)|z|^{1.5}$) with no explicit penalty shrinking toward identity; it was rarely selected (confirmed in only `1/40` Qwen runs—`locus_varying` replicate 4—and `0/40` random-search runs).
- **Strictly symmetric selection, budget, and confirmation protocol:**
  - 3-fold training CV (`KFold(3, shuffle=True, random_state=0)`), budget **≤ 12 candidate evaluations** including Stage 2 baseline (`pc10_l20.01_linear_identity`; up to 36 outer fold fits). Duplicate queries are cached (0 budget); failed fits count.
  - **Identical CV selection rule for both controllers:** Both `qwen_agent` (enforced by `select_variant` validation) and `random_search` propose the evaluated candidate with the **lowest 3-fold OOF MSE** (ties broken in favor of Stage 2).
  - **Single validation confirmation (outside the 12-candidate budget):** Fit Stage 2 and the single CV-proposed candidate once on full training (`n = 2,000`), score once on validation (`n = 800`), and **retain Stage 2 if candidate validation MSE > Stage 2 validation MSE**. Test labels are withheld (`NaN`).
- **De-scripted agent loop (`src/stage3/qwen_agent.py`):** Exposes four Python-validated tools (`evaluate_variant`, `diagnose_candidate`, `get_history`, `select_variant`, `max_turns = 28`). The prompt provides no fixed step-by-step recipe or arbitrary numeric thresholds; every `evaluate_variant` call requires explicit `prior_reading` (interpretation of previous diagnostics) and `hypothesis` (motivation for the next test). Scenario names, validation labels, test labels, and oracle metadata are never exposed to the LLM.
- **Protocol revision disclosure (Round 1 → Round 2):** An initial full 40-dataset batch (Round 1, documented in Section 6 below) revealed four protocol defects: (i) `C` rescaling inherited from starter `cv_tools.py` shifted Stage 3's baseline by `+0.0012` $R^2$ relative to Stage 2, (ii) a scripted Step A→B→C prompt with numeric cutoffs, (iii) an asymmetric CV selection threshold (`z >= 0.5` for Qwen vs. lowest OOF MSE for random search), and (iv) a small inner-vs-full genetic-score scale mismatch in `MonotoneGeneticSpline`. All four were fixed, verified on development replicate `0` (`outputs/stage3_dev/frozen_v3_*`), frozen with zero further code changes, and re-run as **Round 2** (the results in Sections 2–4). Because Round 1 already evaluated validation splits on all 40 datasets, **the 36 non-dev replicates (`reps 1–9`) in Round 2 are a revised-protocol evaluation, not a strictly unseen validation split**. Crucially, **target test labels (`split == 2`) were never accessed in either round**, so the instructor's held-out test assessment provides the clean, unbiased check of whether Round 2 gains generalize.

### 1.1 Starter Agent Setup Trace (`outputs/stage3_dev/qwen_demo/`)
To verify end-to-end local Ollama tool calling before building the final CV protocol, we ran the unmodified starter `qwen_prs_agent.py` on `shared_effects` replicate 0 (`qwen3:8b`, `budget = 6`), exporting `outputs/stage3_dev/qwen_demo/trace.json` and `predictions.csv`. Starting from the Stage 2 baseline (`pc10_l20.01`, validation $R^2 = 0.1099$, MSE $= 0.1611$), Qwen issued four real `evaluate_variant` tool calls (`pc5_l20.01`, `pc5_l20.1`, `pc3_l20.01`, `pc2_l20.01`; `5/6` budget used), each with a brief hypothesis, observed monotonic validation MSE gains as gate PCs decreased (`+0.00188` at 5 PCs, `+0.00218` at 3 PCs, `+0.00239 ± 0.00128` at 2 PCs), and finalized with `select_variant("pc2_l20.01")` (`val R² = 0.1211`, MSE $= 0.1587$). Because the starter loop ranks candidates directly on the single validation split and leaves assistant text empty under `think=False`, we replaced it with our 3-fold training-CV evaluator, single validation confirmation, and explicit `prior_reading`/`hypothesis` tool fields.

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

### 3.2 Direct Controller Comparison (`Qwen Agent − Random Search`, Revised Protocol / Round 2)
- **Pre-confirmation (proposed from CV before validation check):**
  - Pooled (`all_40`): **`ΔR² = +0.00170 ± 0.00065`** ($t = +2.63$), **`ΔMSE = -0.00054 ± 0.00022`** ($t = -2.50$).
  - Non-dev (`non_dev_36`, reps 1–9): **`ΔR² = +0.00179 ± 0.00071`** ($t = +2.51$), **`ΔMSE = -0.00053 ± 0.00024`** ($t = -2.22$).
- **Post-confirmation:**
  - Pooled (`all_40`): **`ΔR² = +0.00140 ± 0.00052`** ($t = +2.69$), **`ΔMSE = -0.00050 ± 0.00017`** ($t = -3.02$).
  - Non-dev (`non_dev_36`, reps 1–9): **`ΔR² = +0.00156 ± 0.00057`** ($t = +2.73$), **`ΔMSE = -0.00052 ± 0.00018`** ($t = -2.81$).
- **EUR-distance ancestry terciles (`[most_EUR / mid_EUR / least_EUR]` in standardized PC1–PC2, pooled 40 reps):**
  - `stage2_moe`: `0.1033 / 0.0819 / 0.0760` (`CalSlope = 0.989`)
  - `random_search`: `0.1058 / 0.0833 / 0.0783` (`CalSlope = 0.999`)
  - `qwen_agent`: **`0.1075 / 0.0855 / 0.0786`** (`CalSlope = 0.994`)
  - Improvements hold across all three terciles, including the **least-European** third.

---

## 4. Scientific Interpretation and Honest Trace Audit

1. **Decomposing `monotone_spline` gains (general recalibration vs. planted curvature):**
   - Under Round 2, `qwen_agent` achieved its largest gains in **`nonlinear_link`** (`+0.0067 ± 0.0024` pre-confirmation / `+0.0073 ± 0.0021` post-confirmation on `non_dev_36`, vs. `+0.0028` / `+0.0039` for `random_search`), confirming `monotone_spline` in **8/10** `nonlinear_link` runs (vs. `1/10` for random search).
   - **Important nuance:** Qwen also confirmed `monotone_spline` in **6/10 `shared_effects`** runs (where no nonlinearity was planted), plus `2/10` in `ancestry_dependent` and `2/10` in `locus_varying`. Across spline-confirmed Qwen runs, the mean post-confirmation gain is **`+0.0088` $R^2$ (`ΔMSE = -0.00305`) in `nonlinear_link`** (`8` runs) versus **`+0.0041` $R^2$ (`ΔMSE = -0.00140`) pooled across the other three scenarios** (`10` runs: `+0.0040` in `shared_effects`, `+0.0044` in `ancestry_dependent`, `+0.0040` in `locus_varying`). This contrast is **suggestive** (comparing small post-confirmation subsets of 8 vs. 10 runs filtered by the validation check, without a formal standard error on the difference) that part of the spline gain reflects **general monotonic recalibration of the genetic mixture score**, while the larger gain in `nonlinear_link` is consistent with genuine quadratic curvature (aligning with our Stage 2 residual tests showing `extra R² = 0.0053` from `z²` plus an unpermitted `0.0204` from `z * age`).
2. **Behavior in the other three scenarios:**
   - **`shared_effects` (`+0.0029 ± 0.0018` pre-confirm non-dev):** Gains came from reducing gate PCs (`n_pc = 3` or `5`) combined with spline recalibration (`6/10` monotone_spline, `2/10` linear PC/L2, `2/10` retained Stage 2).
   - **`ancestry_dependent` (`+0.0008 ± 0.0014` pre-confirm non-dev):** Stage 2's 10-PC linear gate is already near-optimal within this model family; `5/10` Qwen runs and `7/10` Random runs retained Stage 2 (Qwen proposed a change in `9/10` runs and fell back on confirmation in `4/10`, directly proposing Stage 2 in `1/10`).
   - **`locus_varying` (`+0.0025 ± 0.0012` pre-confirm non-dev):** Genome-wide PC pruning and spline recalibration yielded modest gains, but as shown by our optional `window_weights` comparator (`+0.0061 ± 0.0038` over Stage 2 MoE exclusively in `locus_varying`), the block-varying signal requires locus-specific `Z` contrasts outside Stage 3's genome-wide 5-expert family.
3. **What the LLM controls vs. what Python enforces, and honest trace audit:**
   - **Division of control:** Because Python's `select_variant` validation enforces the symmetric `argmin oof_mse` rule (zero `select_variant` rejections occurred in the 40 batch runs; 3 invalid-argument `evaluate_variant` calls were caught and recovered cleanly), **the LLM's actual decision space is experimental search**: interpreting OOF diagnostics (`prior_reading`), choosing which configurations to evaluate (`hypothesis`), deciding the exploration sequence, and deciding when to stop.
   - **Initial-move habit and non-selective spline testing:** Even without a scripted recipe, `qwen3:8b` opened `35/40` runs with `pc5_l20.01_linear_power` (`4/40` with `pc10_l20.1_linear_power`, `1/40` with `pc5_l20.01_quadratic_monotone_spline`). Moreover, Qwen tested `monotone_spline` **more often in `shared_effects` (`45` evaluations) than in `nonlinear_link` (`36` evaluations; `30` in `locus_varying`, `18` in `ancestry_dependent`, vs. random search's uniform `~43` per scenario)**. That is evidence *against* the LLM selectively targeting planted curvature during search—rather, Qwen tested splines broadly whenever PC pruning appeared promising, and 3-fold CV plus confirmation then selected the spline most frequently in `nonlinear_link` (`8/10`).
   - **Agent-proposed retention vs. confirmation fallback:** Qwen directly proposed retaining Stage 2 in `2/40` runs; the other `10/12` Stage 2 retentions came from the predeclared validation confirmation fallback (`28/38 = 73.7%` confirmation rate for Qwen vs. `21/31 = 67.7%` for random search).
   - **Uncertainty phrasing slip:** Despite explicit prompt instructions not to call CV gains statistically significant/meaningful, `qwen3:8b` still used `"statistically"` in `23/40` `select_variant` summaries—an observed small-LLM instruction-following limitation we report directly.

---

## 5. Oracle Assessment (Pending Instructor Feedback)

Per Section 8 of the project description, target test phenotypes (`split == 2`, `1,200` individuals per replicate) and instructor oracle metadata are withheld from the student package and were never accessed in either Round 1 or Round 2. All frozen test predictions for `stage2_moe`, `qwen_agent`, and `random_search` are exported in `outputs/stage3/<scenario>/rep_<r>/*_predictions.csv` (`iid,prediction`). Once instructor test scores and oracle comparators are returned after submission, we will compare validation vs. test $R^2$ side by side and separate source-score limitations (untyped causal variants), model-class restrictions (e.g., `z * age` in `nonlinear_link` and block contrasts `Z` in `locus_varying`), fitting error, and selection uncertainty.

---

## 6. Appendix: Initial Protocol Results (Round 1, Before Revision)

Before fixing the four protocol issues noted in Section 1 (`cv_tools.py` `C`-rescaling discrepancy, scripted Step A→B→C prompt, asymmetric `z >= 0.5` selection threshold for Qwen vs. `argmin oof_mse` for random search, and inner-vs-full spline scale mismatch), our initial 40-dataset Stage 3 batch (commit `391b740`) produced the following validation results against the rescaled-`C` baseline. Because `outputs/` was still git-ignored at commit `391b740` and Round 2 overwrote `outputs/stage3/`, Round 1 raw traces were not retained—only these summary figures from Round 1 were kept:

| Subset | Controller | Evals / Dataset | Pre-Confirm $\Delta R^2$ vs. Base | Post-Confirm $\Delta R^2$ vs. Base | Post-Confirm `Qwen − Rand` $\Delta R^2$ |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Pooled (`all_40`)** | `qwen_agent` | `6.95` | `+0.0011 ± 0.0006` | `+0.0019 ± 0.0005` | `-0.0001 ± 0.0003` ($t = -0.3$) |
| | `random_search` | `12.00` | `+0.0010 ± 0.0007` | `+0.0021 ± 0.0005` | — |
| **Non-dev (`reps 1–9`, `n=36`)** | `qwen_agent` | `~7.0` | `+0.0010 ± 0.0006` | `+0.0018 ± 0.0005` | `-0.0000 ± 0.0003` |
| | `random_search` | `12.00` | `+0.0008 ± 0.0007` | `+0.0019 ± 0.0005` | — |

In Round 1, Qwen and random search tied in accuracy while Qwen used fewer evaluations (`6.95` vs. `12.0`), and `monotone_spline` was confirmed in only `4/40` Qwen and `5/40` random runs. Because Round 2's protocol changes (especially aligning `MonotoneGeneticSpline` scaling and removing the scripted prompt) were made after inspecting Round 1 validation outputs, the Round 2 advantage (`Qwen − Rand = +0.00156 ± 0.00057` on `reps 1–9`) must be verified on the untouched instructor-held test split.
