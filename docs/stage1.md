# Stage 1: Source PRS Fitting and Cross-Ancestry Portability

This document records the design choices, verification checks, quantitative results, and limitations of the frozen Stage 1 pipeline implemented in `src/stage1/viprs.py` and `src/stage1/run_stage1.py`. All verification checks can be reproduced with:

```bash
.venv/bin/python src/stage1/verify_viprs.py
.venv/bin/python src/stage1/run_stage1.py --out outputs/stage1
```

---

## 1. Adaptations from Assignment 1

`src/stage1/viprs.py` adapts the precision-parameterized spike-and-slab mean-field VI from Assignment 1 (`COMP565_A1_prs.ipynb`) to the 1,000-SNP, 10-block multi-ancestry discovery datasets. The changes fall into four distinct categories:

1. **Exact algebraic implementation choices (identical updates under the same LD matrix):**
   - Pre-extracting block submatrices `R_g` and diagonals `diag(R_g)` once before EM while preserving exact per-SNP diagonals `R[j, j]` in `tau_star_j`.
   - Maintaining an incremental block residual vector `Rq = R_g @ w_g` during coordinate sweeps. Under the same LD matrix, this is algebraically equivalent to direct block-wise dot products `R_g[jj] @ w_g`; both require $O(|B_b|)$ operations per SNP and $O(\sum_b |B_b|^2)$ per sweep, so incremental updates do **not** reduce asymptotic complexity relative to naive block-wise dot products.
   - Correcting the Assignment 1 ELBO entropy term (`compute_elbo`) to use per-SNP posterior precision `tau_star_j` rather than prior `tau_beta`, enabling exact monotonicity checks.
2. **Termination criterion:**
   - Replaced Assignment 1's fixed 10-iteration loop with tolerance-based stopping (`max(|w - w_old|) < 1e-7`, `max_iter = 200`).
3. **Numerical safeguards:**
   - Removed Assignment 1's hard per-SNP `gamma = np.clip(gamma, 0.01, 0.99)` clip, which would force non-causal noise across 1,000 SNPs and prevent $\pi < 0.01$.
   - Clipped sigmoid log-odds `u_j` to `[-30, 30]` to prevent overflow at $N = 20{,}000$.
   - Bounded empirical-Bayes updates from below (`pi >= 1e-4`, `sigma_b2 >= 1e-8` with a `+1e-9` denominator guard).
4. **Statistical approximations and constraints:**
   - **Block-diagonal LD approximation:** Zeroes off-block entries of `data/common/ld_<POP>.npz` using `block_of_snp`, reducing per-sweep work from $O(M^2)$ to $O(\sum_b |B_b|^2)$ and removing out-of-sample off-block LD mismatch.
   - **Active upper constraint `pi <= 0.5`:** Restricts the empirical-Bayes inclusion proportion to at most `0.5` (matching `simulate/prs.py`). Because this bound is frequently reached (Section 3.4), it acts as an active sparsity constraint rather than purely a numerical guard.
   - **Fixed residual precision & mean-field VI:** Fixes $\tau_\epsilon = 1 / (1 - h^2)$ using the public source-only descriptor `h2 = 0.6` (initializing $\tau_\beta = M\pi_{\text{init}} / h^2$ with $\pi_{\text{init}} = 0.01$), applies mean-field factorization $q(\beta, s) = \prod_j q(\beta_j, s_j)$, and uses empirical-Bayes point estimates for $(\tau_\beta, \pi)$.

---

## 2. LD Structure and Provenance Investigation

The student release distributes `simulate/prs.py` but not the genotype/phenotype simulator script, so LD structure and provenance were checked directly against `data/README.md` and the released arrays (`src/stage1/verify_viprs.py`, Check 1):

- **Off-block LD in single-ancestry vs. admixed cohorts:**
  - Across all four single-ancestry reference LD matrices (`EUR`, `AFR`, `EAS`, `SAS` in `data/common/ld_<POP>.npz`) and all five single-ancestry held-out transfer cohorts (`EUR`, `AFR`, `EAS`, `SAS`, `NAT` in `data/common/eval_genotypes.npz`, $n=1{,}500$), empirical off-block $\text{sd}(r)$ and $\text{mean}(|r|)$ match independent-block sampling noise ($1/\sqrt{n}$ and $\sqrt{2/(\pi n)}$) to 3–4 decimal places (e.g., `EUR` $n=20{,}000$: off-block $\text{sd} = 0.00709$ vs. $0.00707$; `EAS` $n=5{,}000$: $0.01414$ vs. $0.01414$).
  - In **admixed `AMR`**, off-block $\text{sd}(r)$ is slightly above $1/\sqrt{n}$ (`0.03288` vs. `0.03162` in `ld_AMR.npz`; `0.02738` vs. `0.02582` in `eval_genotypes.npz`), acknowledging that admixed `AMR` may exhibit genuine weak off-block admixture LD induced by individual variation in global ancestry proportions.
- **Provenance of `data/common/ld_<POP>.npz`:**
  - Running `simulate/prs.py::viprs` (`h2 = 0.6`, block-wise) with `data/common/ld_<POP>.npz` reproduces the supplied `source_weights.npz` to float32 rounding (`max |Δw| = 1.04e-08` to `2.36e-08`) **uniquely on `shared_effects` replicate 0**, while differing by `1.3e-02` to `7.7e-02` on replicate 1 and on replicates 0–1 of `ancestry_dependent`, `locus_varying`, and `nonlinear_link`.
  - This empirical evidence strongly supports that `data/common/ld_<POP>.npz` was estimated from the `shared_effects` replicate 0 discovery cohorts and then shared across all 40 datasets.

---

## 3. Verification Experiments (`src/stage1/verify_viprs.py`)

All verification checks ran strictly on discovery statistics and Stage 1 transfer cohorts (`eval_genotypes.npz`, `eval_phenotypes.npz`), never accessing target validation or test splits.

### 3.1 Naive vs. Incremental Coordinate Updates (Check 2)
Tested on `shared_effects` replicate 0 across all 5 populations under identical LD matrices (`block_ld` and `full_ld`):
- **Numerical equivalence:** Identical iteration counts in all 10/10 runs; `max |Δw|` is `7.63e-17`–`1.28e-16` (`block_ld`) and `2.22e-16`–`3.12e-16` (`full_ld`); `max |ΔELBO|` is `6.82e-13`–`7.28e-12`.
- **Runtime:** For 100-SNP blocks in Python/NumPy, incremental updates (`186–394 ms`) and direct BLAS dot products (`161–340 ms`) have comparable speed (`0.84–0.87x`), confirming no acceleration at block size 100; on `full_ld` ($M = 1{,}000$), incremental updates are `1.11–1.15x` faster.

### 3.2 Full-LD vs. Block-LD on Development Replicates (Check 3)
Compared across replicate 0 of all four scenarios (20 source fits total):

| Subset | Mean `Δ Matched R²` (Block − Full) | Mean `Δ Mean-6 R²` (Block − Full) | Converged ≤200 (Block / Full) | Avg Runtime (Block / Full) |
| :--- | :---: | :---: | :---: | :---: |
| Matched LD (`shared_effects` rep 0, 5 pops) | `-0.0090` | `-0.0085` | **5/5** vs. 4/5 | 273 ms vs. 461 ms |
| Unmatched LD (3 other scenarios rep 0, 15 pops) | **`+0.0244`** (15/15 wins) | **`+0.0074`** (15/15 wins) | **14/15** vs. 5/15 | 303 ms vs. 618 ms |
| All 20 development fits | **`+0.0160`** | **`+0.0035`** | **19/20** vs. 9/20 | 295 ms vs. 579 ms |

On `shared_effects` replicate 0 alone, full LD has a slight edge because the shared LD matrix is in-sample. Across all 15 unmatched-LD fits (representative of 39/40 datasets), block-wise LD wins 15/15 times, converges far more reliably, and prevents severe accuracy collapse in smaller cohorts (e.g., `ancestry_dependent` AMR: `0.0821` vs. `0.0108`; `locus_varying` AMR: `0.0633` vs. `0.0126`).

### 3.3 Empirical-Bayes Bounds (Check 4)
Across the 20 block-LD development fits:
- `pi >= 1e-4` and `sigma_b2 >= 1e-8` were **never reached** (`0/20` fits; minimum `sigma_b2 = 4.82e-04`).
- `pi <= 0.5` was **reached in 11/20 development fits** (and `93/200` across the full batch run). A plausible hypothesis is that because true causal variants are untyped, mean-field VI spreads posterior inclusion probability across multiple correlated LD-tagging SNPs in each block, pushing `mean(gamma)` above `0.5`.
- Diagnostic relaxation of the upper cap (`0.5` → `0.999`) changed matched transfer $R^2$ by `-0.00014` on average (range `-0.00224` to `+0.00174`), showing the `0.5` cap does not degrade predictive performance.

---

## 4. Stage 1 Batch Run Results (`src/stage1/run_stage1.py`)

### 4.1 Hygiene, Alignment, Scoring Convention, and Convergence
- **Runtime:** `62.86 s` for all 4 scenarios × 10 replicates (200 fits).
- **Variant order and allele-orientation check:** Before fitting, `_check_alignment` (`src/stage1/run_stage1.py`) verifies variant count ($M = 1{,}000$), `block_of_snp` length, finite summary statistics and LD entries, and unit LD diagonals (`diag(R) == 1.0`). Across all 200 fitted score columns (`40 datasets × 5 populations`), our `target_scores.csv` columns correlate `r = 0.9409–0.9999` (median `0.9752`, mean `0.9740`; `0.9999` on `shared_effects` replicate 0 where the shared LD matrix is in-sample, and `0.9528–0.9857` on `ancestry_dependent` replicate 3) with the supplied `scores.npz` VIPRS scores, confirming consistent variant order and allele orientation.
- **Hygiene & scoring convention:** Source weights use discovery data only. Whereas the supplied `scores.npz` columns are standardized across all `4,000` target individuals, our Stage 1 `target_scores.csv` standardizes both target genotypes and resulting scores strictly on the `2,000` training individuals (`split == 0`) and reuses those parameters unchanged on validation (`split == 1`) and test (`split == 2`), as required by Section 4. Transfer incremental $R^2$ adjusts strictly for `age` and `sex` from `eval_genotypes.npz`. Separate summary tables are exported for all 10 replicates, development replicate 0, and non-development replicates 1–9 (`outputs/stage1/summary/`).
- **Convergence:** `200/200` fits had strictly monotonic ELBO; `188/200` met `max(|Δw|) < 1e-7` within 200 iterations. The `12/200` nonconverged fits are flagged in `outputs/stage1/summary/nonconverged_fits.csv` (5 `EUR`, 4 `SAS`, 3 `EAS`; final `max_delta` `1.77e-07` to `5.13e-05`, all monotonically ascending in ELBO).

### 4.2 Portability Summary (Mean ± SE across 10 Replicates)

**`shared_effects` ($r_g = 1$):**

| Source | AFR | EUR | SAS | EAS | NAT | AMR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **EUR** | 0.0318 ± 0.0049 | **0.2345 ± 0.0132** | 0.0928 ± 0.0129 | 0.0613 ± 0.0081 | 0.0757 ± 0.0126 | 0.1287 ± 0.0120 |
| **AFR** | **0.1073 ± 0.0091** | 0.0246 ± 0.0041 | 0.0216 ± 0.0053 | 0.0319 ± 0.0091 | 0.0271 ± 0.0092 | 0.0348 ± 0.0071 |
| **EAS** | 0.0250 ± 0.0077 | 0.0468 ± 0.0082 | 0.0421 ± 0.0055 | **0.1971 ± 0.0104** | 0.0953 ± 0.0140 | 0.0561 ± 0.0080 |
| **SAS** | 0.0179 ± 0.0048 | 0.0624 ± 0.0092 | **0.1476 ± 0.0126** | 0.0382 ± 0.0076 | 0.0415 ± 0.0108 | 0.0435 ± 0.0081 |
| **AMR** | 0.0197 ± 0.0044 | 0.0558 ± 0.0053 | 0.0240 ± 0.0058 | 0.0293 ± 0.0057 | 0.0764 ± 0.0095 | **0.0764 ± 0.0078** |

**`ancestry_dependent` ($r_g = 0.25$):**

| Source | AFR | EUR | SAS | EAS | NAT | AMR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **EUR** | 0.0041 ± 0.0013 | **0.2034 ± 0.0108** | 0.0073 ± 0.0032 | 0.0050 ± 0.0012 | 0.0070 ± 0.0036 | 0.0582 ± 0.0098 |
| **AFR** | **0.0943 ± 0.0100** | 0.0065 ± 0.0022 | 0.0055 ± 0.0016 | 0.0107 ± 0.0037 | 0.0050 ± 0.0010 | 0.0106 ± 0.0028 |
| **EAS** | 0.0059 ± 0.0021 | 0.0033 ± 0.0011 | 0.0073 ± 0.0049 | **0.1669 ± 0.0155** | 0.0071 ± 0.0026 | 0.0051 ± 0.0014 |
| **SAS** | 0.0057 ± 0.0019 | 0.0048 ± 0.0022 | **0.1263 ± 0.0176** | 0.0047 ± 0.0019 | 0.0118 ± 0.0050 | 0.0035 ± 0.0011 |
| **AMR** | 0.0033 ± 0.0011 | 0.0274 ± 0.0044 | 0.0033 ± 0.0010 | 0.0029 ± 0.0014 | 0.0236 ± 0.0048 | **0.0795 ± 0.0075** |

- **LD/MAF mismatch alone drives most portability loss:** Under `shared_effects`, EUR retains only `13.5% ± 2.0%` of its EUR accuracy in AFR (`0.0318` vs. `0.2345`; paired drop `0.2027 ± 0.0115`), and mean off-diagonal $R^2$ (`0.0482 ± 0.0063`) is less than one-third of mean diagonal $R^2$ (`0.1526 ± 0.0079`).
- **Effect divergence compounds the drop:** Under `ancestry_dependent`, off-diagonal transfer drops 5× further (`0.0096 ± 0.0011`) and EUR-in-AFR retains only `2.0% ± 0.6%` (`0.0041` vs. `0.2034`).
- **Sample size vs. ancestry match in admixed `AMR`:** Under `shared_effects`, EUR ($n=20{,}000$) outperforms AMR ($n=1{,}000$) by `+0.0523 ± 0.0072`; under `ancestry_dependent`, ancestry match overtakes sample size (`EUR − AMR = -0.0213 ± 0.0123`).
- **Missing `NAT` discovery expert:** Best source in `NAT` reaches `0.1013 ± 0.0128` under `shared_effects` (`EAS`, `AMR`, `EUR`) but drops to `0.0251 ± 0.0051` under `ancestry_dependent` (driven primarily by admixed `AMR` at `0.0236 ± 0.0048`).
- Full tables for `locus_varying` and `nonlinear_link`, plus non-development (`reps 1–9`) summaries, are stored in `outputs/stage1/summary/`.

---

## 5. Limitations

- **Shared reference LD mismatch:** Using one shared `ld_<POP>.npz` across all 40 datasets introduces small within-block finite-sample LD mismatch on 39/40 datasets relative to each replicate's unavailable in-sample discovery LD.
- **Zeroing off-block LD in admixed `AMR`:** Discarding off-block correlations removes any genuine weak cross-block admixture LD in `AMR` alongside finite-sample noise.
- **Active `pi <= 0.5` constraint and fixed `h2 = 0.6`:** Nearly half of fits (`93/200`) terminate at `pi = 0.5`, and residual precision is held fixed at `h2 = 0.6` rather than jointly estimated.
- **Minor nonconvergence at `max_iter = 200`:** `12/200` fits stop at iteration 200 with small remaining weight updates (`1.8e-07`–`5.1e-05`, all monotonically increasing in ELBO).
- **Shared founder pool across replicates:** As noted in `data/README.md`, replicates are independent draws of causal variants, effects, and individuals from one founder haplotype library, so across-replicate standard errors are slightly optimistic relative to independent population histories.
