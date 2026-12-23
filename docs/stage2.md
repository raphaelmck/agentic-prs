# Stage 2: Personalized Mixture-of-Experts PRS (MoEPRS)

This document records the declared Stage 2 implementation, model and EM summary, baseline comparisons, gate-weight analysis, nested sample-size sweep, and frozen handoff configuration for Stage 3. All results are reproducible from the frozen Stage 1 outputs via:

```bash
.venv/bin/python src/stage2/run_stage2.py --out outputs/stage2
.venv/bin/python src/stage2/plot_stage2.py --stage2-root outputs/stage2 --out outputs/stage2/figures
```

---

## 1. Declared Implementation and Frozen Incumbent

- **Implementation:** Provided compact NumPy teaching model in `moeprs.py` (`MoEPRS`), used unchanged.
- **Frozen Stage 2 configuration:** `n_pc = 10`, `l2_gate = 0.01`, `n_em = 40`, `tol = 1e-6`, `seed = 0`, `gate = "linear"`, `expert = "linear"`.
- **Fixed expert panel:** Five Stage 1 block-LD VIPRS scores (`EUR_viprs`, `AFR_viprs`, `EAS_viprs`, `SAS_viprs`, `AMR_viprs`) derived from `outputs/stage1/<scenario>/rep_<r>/source_weights.npz`. Source variant weights remain fixed in all Stage 2 and Stage 3 runs.

### Model and EM Summary
For target individual $i$, let $S_{ik}$ denote the standardized score from source $k \in \{1,\dots,5\}$, $c_i = (\text{age}, \text{sex}, \text{PC1},\dots,\text{PC10})$ denote global covariates, and $g_i = (\text{PC1},\dots,\text{PC10})$ denote genetic PCs only. The conditional mean prediction is:

$$\hat{y}_i = a_0 + c_i^\top \alpha + \sum_{k=1}^{5} \pi_k(g_i)\,\gamma_k S_{ik}, \qquad \pi(g_i) = \text{softmax}\!\left(\theta^\top \begin{bmatrix}1 \\ g_i\end{bmatrix}\right).$$

- **Separation of roles:** Global covariates $c_i$ model additive demographic and ancestry main effects across the cohort, whereas the linear softmax gate $\pi(g_i)$ uses **genetic PCs only** (excluding age and sex) to assign nonnegative, sum-to-one ancestry-dependent expert weights.
- **E-step (soft responsibilities):** Given $(\alpha, \gamma, \sigma^2, \theta)$, computes posterior responsibility $r_{ik} \propto \pi_k(g_i)\,\mathcal{N}(y_i \mid a_0 + c_i^\top \alpha + \gamma_k S_{ik},\,\sigma^2)$, combining each individual's PC gate probability with how accurately expert $k$ fits their observed training phenotype $y_i$.
- **M-step (parameter updates):** Holding responsibilities $R$ fixed, updates (1) scalar expert calibrations $\gamma_k$ by responsibility-weighted least squares on covariate-adjusted $y$, (2) global intercept and covariate coefficients $(a_0, \alpha)$ by least squares on $y - \sum_k r_{ik}\gamma_k S_{ik}$, (3) shared residual variance $\sigma^2 = \frac{1}{n}\sum_{i,k} r_{ik}(y_i - \mu_{ik})^2$, and (4) gate coefficients $\theta$ by minimizing L2-penalized multinomial cross-entropy (`l2_gate = 0.01`) against soft targets $R$ using Adam (120 steps per EM cycle).
- **Training responsibilities vs. prediction:** Training responsibilities $r_{ik}$ condition on the observed phenotype $y_i$. At prediction time for a new individual whose phenotype is unknown, only the PC-derived gate probabilities $\pi_k(g_i)$ are used.
- **Optimization note:** `moeprs.py` logs the *unpenalized* training log-likelihood while the M-step applies L2 gate regularization and approximate Adam updates, so monotonicity and global optimality are not guaranteed in general.

---

## 2. Experimental Hygiene and Fitting Checks

- **Fixed target split:** 2,000 training (`split == 0`), 800 validation (`split == 1`), 1,200 test (`split == 2`, labels withheld as `NaN`).
- **Baselines (same training split, covariates, and five Stage 1 experts):**
  1. `best_single`: source PRS chosen by 3-fold training-CV MSE (`KFold(3, shuffle=True, random_state=0)`), refit with `LinearRegression`.
  2. `multiprs`: global ridge stacking over `[C, S]` with `StandardScaler` inside CV (`alpha` in `logspace(-1, 3, 9)`).
  3. `genotype_ridge`: ridge on `[C, dosage]` (1,000 typed target variants) with `StandardScaler` inside CV (`alpha` in `logspace(1, 5, 5)`).
  4. `stage2_moe`: frozen `MoEPRS(n_pc=10, l2_gate=0.01)`.
- **Nested sample-size sweep (`250 ⊂ 500 ⊂ 1000 ⊂ 2000`):** One seeded permutation (`seed = 0`) per replicate guarantees identical nested training subsets across all methods while validation and test splits remain fixed. At every size, Stage 1 variant weights are applied to dosages standardized strictly on that subset, scores are standardized strictly on that subset (verified identical to Stage 1 `target_scores.csv` at `n = 2,000`), and CV tuning uses only the allowed training labels.
- **Fitting diagnostics (`160/160` MoE fits across 4 scenarios × 10 replicates × 4 sizes):**
  - All validation and test predictions finite; all `1,200`-row test prediction CSVs verified (`0` missing or invalid files).
  - All gate weights finite, nonnegative, and sum to 1 (`max |rowsum - 1| = 4.44e-16`).
  - `0/160` fits exhibited any negative step in the unpenalized training log-likelihood trace.

---

## 3. Baseline Comparisons (`n = 2,000`, 10 Replicates)

### 3.1 Validation Incremental $R^2$, Frozen MSE, Calibration, and PC1 Terciles

| Scenario | Method | Val Inc. $R^2$ | Val Frozen MSE | 3-Fold CV $R^2$ (CV − Val) | Cal. Slope | PC1 Terciles (T1 / T2 / T3) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`shared_effects`** | Best single | `0.0863 ± 0.0069` | `0.1964 ± 0.0151` | `0.0822` (`-0.0041`) | `0.981` | `0.081 / 0.079 / 0.110` |
| | MultiPRS | `0.1251 ± 0.0105` | `0.1867 ± 0.0145` | `0.1219` (`-0.0032`) | `1.007` | `0.133 / 0.118 / 0.128` |
| | Genotype ridge | `0.0773 ± 0.0074` | `0.2123 ± 0.0164` | `0.0725` (`-0.0048`) | `0.789` | `0.099 / 0.060 / 0.076` |
| | **Stage 2 MoE** | **`0.1301 ± 0.0108`** | **`0.1853 ± 0.0142`** | `0.1217` (`-0.0084`) | `1.016` | `0.140 / 0.119 / 0.137` |
| **`ancestry_dependent`** | Best single | `0.0233 ± 0.0051` | `0.3381 ± 0.0169` | `0.0126` (`-0.0107`) | `0.943` | `0.021 / 0.023 / 0.031` |
| | MultiPRS | `0.0454 ± 0.0082` | `0.3289 ± 0.0165` | `0.0323` (`-0.0131`) | `0.977` | `0.044 / 0.043 / 0.052` |
| | Genotype ridge | **`0.0539 ± 0.0084`** | `0.3477 ± 0.0167` | `0.0449` (`-0.0090`) | `0.833` | `0.051 / 0.061 / 0.053` |
| | **Stage 2 MoE** | `0.0531 ± 0.0086` | **`0.3253 ± 0.0159`** | `0.0407` (`-0.0124`) | `0.958` | `0.046 / 0.047 / 0.065` |
| **`locus_varying`** | Best single | `0.0418 ± 0.0103` | `0.2874 ± 0.0207` | `0.0316` (`-0.0102`) | `0.967` | `0.039 / 0.036 / 0.068` |
| | MultiPRS | `0.0733 ± 0.0136` | `0.2759 ± 0.0198` | `0.0632` (`-0.0101`) | `1.007` | `0.074 / 0.070 / 0.083` |
| | Genotype ridge | `0.0805 ± 0.0094` | `0.2904 ± 0.0200` | `0.0564` (`-0.0240`) | `0.889` | `0.096 / 0.081 / 0.067` |
| | **Stage 2 MoE** | **`0.0807 ± 0.0130`** | **`0.2731 ± 0.0196`** | `0.0718` (`-0.0089`) | `0.992` | `0.080 / 0.073 / 0.097` |
| **`nonlinear_link`** | Best single | `0.0526 ± 0.0080` | `0.2994 ± 0.0280` | `0.0410` (`-0.0116`) | `0.968` | `0.044 / 0.057 / 0.057` |
| | MultiPRS | `0.0779 ± 0.0097` | `0.2900 ± 0.0270` | `0.0596` (`-0.0182`) | `1.024` | `0.076 / 0.077 / 0.078` |
| | Genotype ridge | `0.0393 ± 0.0044` | `0.3201 ± 0.0278` | `0.0236` (`-0.0157`) | `1.413` | `0.042 / 0.035 / 0.047` |
| | **Stage 2 MoE** | **`0.0782 ± 0.0101`** | **`0.2897 ± 0.0268`** | `0.0611` (`-0.0171`) | `0.988` | `0.074 / 0.075 / 0.082` |

### 3.2 Paired Within-Replicate Contrasts (`n = 2,000`, All 10 Reps vs. Non-Dev Reps 1–9)

| Scenario | MoE − Single ($\Delta R^2$, 10 reps) | MoE − MultiPRS ($\Delta R^2$, 10 reps / non-dev 9) | MoE − Ridge ($\Delta R^2$, 10 reps) | MoE − Ridge ($\Delta\text{MSE}$, 10 reps) |
| :--- | :---: | :---: | :---: | :---: |
| **`shared_effects`** | `+0.0438 ± 0.0055` | **`+0.0050 ± 0.0015`** / `+0.0058 ± 0.0014` | `+0.0528 ± 0.0048` | `-0.02702 ± 0.00243` |
| **`ancestry_dependent`** | `+0.0298 ± 0.0046` | **`+0.0077 ± 0.0022`** / `+0.0089 ± 0.0020` | `-0.0008 ± 0.0079` | **`-0.02236 ± 0.00615`** |
| **`locus_varying`** | `+0.0389 ± 0.0047` | **`+0.0074 ± 0.0022`** / `+0.0072 ± 0.0024` | `+0.0002 ± 0.0093` | **`-0.01730 ± 0.00264`** |
| **`nonlinear_link`** | `+0.0256 ± 0.0042` | `+0.0004 ± 0.0030` / `+0.0004 ± 0.0033` | `+0.0389 ± 0.0084` | `-0.03040 ± 0.00323` |

Pooled across all 40 replicates (`paired_contrasts.py`), `stage2_moe − multiprs` = **`+0.0051 ± 0.0012`** ($t = +4.30$).

### 3.3 Interpretation of Positive, Uncertain, and Negative Contrasts
- **Personalization pays off in `ancestry_dependent` and `locus_varying`—and even `shared_effects`:** MoEPRS beats MultiPRS in 9/10 replicates in `ancestry_dependent` (`+0.0077 ± 0.0022`) and `locus_varying` (`+0.0074 ± 0.0022`), where cross-ancestry effect divergence makes PC-dependent weighting directly informative. Notably, MoEPRS also gains `+0.0050 ± 0.0015` (9/10 replicates) in `shared_effects`: even when causal effects are identical, each discovery score tags causal variants best within its own ancestry's LD/MAF structure, so ancestry-aware routing improves prediction.
- **No gain from linear gating in `nonlinear_link` (`+0.0004 ± 0.0030`):** Because causal effects are nearly shared ($r_g = 0.95$) and the planted misspecification is a nonlinear function of genetic liability ($z + 0.4(z^2 - 1) + 0.5 z \cdot \text{age}$), a linear PC-only gate offers essentially no improvement over MultiPRS. This negative/null result directly motivates Stage 3's nonlinear link extensions.
- **Reuse vs. direct refitting (`MoE − Ridge`) — covariate-penalty sensitivity:** Under the starter `stage2_baselines.py` ridge pipeline (which penalizes covariates alongside all 1,000 SNPs), `stage2_moe` beats `genotype_ridge` decisively on frozen MSE in all four scenarios (`-0.0173` to `-0.0304`), largely because heavy ridge penalties shrink covariate effects and distort calibration (`CalSlope = 0.79–0.89` and `1.41`). A sensitivity check leaving covariates unpenalized (`src/analysis/scenario_diagnostics.py`) restores ridge calibration (`0.98–1.04`) and reveals the true split: `stage2_moe` still beats unpenalized-covariate ridge decisively in `shared_effects` (`ΔMSE = -0.01787 ± 0.00222`, `ΔR² = +0.0519 ± 0.0051`) and `nonlinear_link` (`ΔMSE = -0.01427 ± 0.00265`, `ΔR² = +0.0379 ± 0.0079`), whereas in `ancestry_dependent` (`ΔMSE = -0.00281 ± 0.00305`, `ΔR² = -0.0039 ± 0.0084`) and `locus_varying` (`ΔMSE = -0.00566 ± 0.00382`, `ΔR² = -0.0061 ± 0.0105`), MoE and unpenalized-covariate ridge are statistically close at `n = 2,000`.
- **Ancestry tercile fairness (EUR-distance proxy in PC1–PC2) & CV-vs-validation gap:** Because PC1 mainly separates EUR from EAS while AFR loads strongly on PC2 (`-0.76`), PC1 terciles alone do not isolate the least-European individuals. Defining terciles by Euclidean distance from the training EUR corner centroid (top 15% of standardized `PC1 + PC2`; `src/analysis/scenario_diagnostics.py`) cleanly orders European ancestry—`EUR_viprs` validation $R^2$ falls monotonically from `most_EUR` to `least_EUR` in every scenario (e.g., `shared_effects`: `0.1238 → 0.0819 → 0.0552`; `ancestry_dependent`: `0.0539 → 0.0203 → 0.0129`). Across `[most_EUR / mid_EUR / least_EUR]`:
  - `stage2_moe` improves over both `EUR_viprs` and `multiprs` in the **least-European tercile** in `shared_effects` (`0.1238` vs. `0.1126`), `ancestry_dependent` (`0.0476` vs. `0.0410`), and `locus_varying` (`0.0773` vs. `0.0642`).
  - **Loss in `nonlinear_link`:** `stage2_moe` performs **worse** than `multiprs` in the least-European tercile (`0.0552` vs. `0.0578`, and `0.0758` vs. `0.0779` in `mid_EUR`) while gaining only `+0.0004` overall—meaning linear PC gating adds no benefit and slightly degrades the least-European third here.
  - **Where `genotype_ridge` outperforms `stage2_moe` by ancestry tercile:** In `locus_varying`, `genotype_ridge` beats `stage2_moe` in both the `mid_EUR` (`0.0881` vs. `0.0744`) and `least_EUR` (`0.0806` vs. `0.0773`) terciles (while trailing in `most_EUR`, `0.0733` vs. `0.0961`); in `ancestry_dependent`, `genotype_ridge` also beats `stage2_moe` in the `mid_EUR` tercile (`0.0721` vs. `0.0444`). This reinforces that direct target refitting becomes competitive in non-European/admixed strata at `n = 2,000` when cross-ancestry effect sharing is weak.
  - Three-fold training-CV $R^2$ sits `0.003–0.018` below validation $R^2$ because each CV fold fits on $1{,}333$ rather than $2{,}000$ individuals.

### 3.4 Empirical Scenario Diagnostics & Optional Window Comparator (`src/analysis/scenario_diagnostics.py`)
Direct empirical evidence from our fitted Stage 2 models (10 replicates per scenario, independent of `data/README.md`):
- **Locus-varying comparator (`models.fit_window_weights` using `Z` contrasts):** Pairs our Stage 1 genome-wide scores `S` with the **instructor-supplied window contrasts `Z`** from `window_scores.npz` (built from the supplied VIPRS weights; identified explicitly per Section 4). It improves over `multiprs` by **`+0.0135 ± 0.0037`** and over `stage2_moe` by **`+0.0061 ± 0.0038`** (`0.0868` vs. `0.0807`, including `0.0824` vs. `0.0773` in `least_EUR`) **exclusively in `locus_varying`**, while losing to `stage2_moe` in `shared_effects` (`-0.0036 ± 0.0040`), `ancestry_dependent` (`-0.0058 ± 0.0021`), and `nonlinear_link` (`-0.0065 ± 0.0061`). This provides direct evidence of block-varying structure in `locus_varying`.
- **Stage 2 residual structure tests ($z^2$ curvature and $z \cdot \text{age}$ interaction):** In `shared_effects`, `ancestry_dependent`, and `locus_varying`, residual correlations with $z^2$ and $z \cdot \text{age}$ are consistent with noise (`-0.016` to `+0.019`, joint extra $R^2 \le 0.0020$). In **`nonlinear_link` uniquely**, Stage 2 residuals exhibit both significant quadratic genetic curvature (`corr(r, z^2) = +0.0614 ± 0.0166`, extra $R^2 = 0.0053$) and a much larger gene-by-age interaction (`corr(r, z * age) = +0.1533 ± 0.0098`, extra $R^2 = 0.0204$; joint extra $R^2 = 0.0246 ± 0.0045$). Because Stage 3 constraints keep age strictly additive, only the $z^2$ portion is reachable within the permitted MoE link family.

---

## 4. Gate-Weight Structure in PC1–PC2 Space

Across the 10 replicates at `n = 2,000` (`outputs/stage2/figures/gate_weights_pc1_pc2.png`):
- Fitted gate weights track continental ancestry axes consistently (`shared_effects` / `ancestry_dependent` mean correlations):
  - `EUR` weight correlates positively with PC1 (`+0.42` / `+0.47`) and PC2 (`+0.46` / `+0.31`).
  - `EAS` weight correlates strongly negatively with PC1 (`-0.68` / `-0.50`).
  - `AFR` weight correlates strongly negatively with PC2 (`-0.76` / `-0.67`).
- Crucially, the L2-regularized gate retains genuine soft mixtures rather than collapsing to one-hot expert switching: mean validation gate entropy is `1.460` nats (`shared_effects`) and `1.471` nats (`ancestry_dependent`) relative to the uniform maximum $\ln 5 = 1.609$, with mean maximum expert weight `0.376` and `0.366`.

---

## 5. Nested Sample-Size Sweep (`n = 250, 500, 1000, 2000`)

Paired validation incremental $R^2$ contrasts (mean ± SE across 10 replicates; see `outputs/stage2/figures/learning_curves_paired_contrasts.png`):

| Scenario | Contrast | `n = 250` | `n = 500` | `n = 1,000` | `n = 2,000` |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`shared_effects`** | MoE − MultiPRS | `-0.0349 ± 0.0046` | `-0.0140 ± 0.0045` | `-0.0021 ± 0.0026` | **`+0.0050 ± 0.0015`** |
| | MoE − Ridge | `+0.0659 ± 0.0073` | `+0.0821 ± 0.0076` | `+0.0753 ± 0.0060` | `+0.0528 ± 0.0048` |
| **`ancestry_dependent`** | MoE − MultiPRS | `-0.0091 ± 0.0042` | `-0.0015 ± 0.0028` | `+0.0025 ± 0.0021` | **`+0.0077 ± 0.0022`** |
| | MoE − Ridge | `+0.0168 ± 0.0057` | `+0.0206 ± 0.0074` | `+0.0088 ± 0.0071` | `-0.0008 ± 0.0079` |
| **`locus_varying`** | MoE − MultiPRS | `-0.0201 ± 0.0069` | `-0.0025 ± 0.0042` | `+0.0042 ± 0.0033` | **`+0.0074 ± 0.0022`** |
| | MoE − Ridge | `+0.0227 ± 0.0106` | `+0.0298 ± 0.0116` | `+0.0205 ± 0.0092` | `+0.0002 ± 0.0093` |
| **`nonlinear_link`** | MoE − MultiPRS | `-0.0338 ± 0.0056` | `-0.0132 ± 0.0028` | `-0.0037 ± 0.0031` | `+0.0004 ± 0.0030` |
| | MoE − Ridge | `+0.0289 ± 0.0074` | `+0.0449 ± 0.0098` | `+0.0473 ± 0.0098` | `+0.0389 ± 0.0084` |

- **Where gating pays:** At `n = 250–500`, fitting 55 softmax gate parameters ($\theta \in \mathbb{R}^{11 \times 5}$) overfits and loses consistently to MultiPRS. Personalization crosses over around **`n ≈ 1,000`** in `ancestry_dependent` and `locus_varying` and delivers reliable gains (`9/10` replicates) by **`n = 2,000`**.
- **Where reuse beats direct refitting:** At `n = 250–1,000`, reusing fixed Stage 1 scores outperforms genotype ridge in every scenario; direct refitting only catches up on incremental $R^2$ at `n = 2,000` when source-target causal effect correlation is weak (`ancestry_dependent`, `locus_varying`), while remaining substantially worse on frozen-prediction MSE.

---

## 6. Frozen Handoff to Stage 3

Carried unchanged (exact raw-`C` preprocessing, verified across all 40 datasets to `≤ 2.44e-09` on validation predictions and `≤ 1.30e-09` on test predictions) into both Stage 3 controllers (Ollama/Qwen agent and matched seeded random search):
- **Five fixed Stage 1 VIPRS experts:** `outputs/stage1/<scenario>/rep_<r>/target_scores.csv`
- **Frozen Stage 2 incumbent:** `moeprs.MoEPRS(n_pc=10, l2_gate=0.01, n_em=40, tol=1e-6, seed=0, gate="linear", expert="linear")` on raw `C` (note: starter `cv_tools.py` rescales `C`, which shifts validation $R^2$ by `+0.0012 ± 0.0003`; our `src/stage3/evaluator.py` preserves raw `C` so Stage 3's baseline matches Stage 2 identically).
- **Frozen Stage 2 validation/test artifacts:** `outputs/stage2/<scenario>/rep_<r>/`
