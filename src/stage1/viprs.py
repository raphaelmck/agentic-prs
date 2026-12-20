"""Mean-field variational inference for spike-and-slab PRS (VIPRS).

Precision-parameterized VIPRS fitted strictly from discovery GWAS summary
statistics and ancestry-specific LD matrices.

Mathematical model (standardized genotypes and phenotype):
    y | beta, s ~ N(X (s * beta), tau_eps^{-1} I_N)
    s_j ~ Bernoulli(pi)
    beta_j | (s_j = 1) ~ N(0, tau_beta^{-1})
    beta_j | (s_j = 0) ~ delta_0

Variational family (mean-field):
    q(beta, s) = prod_j q(s_j) q(beta_j | s_j)
    q(s_j = 1) = gamma_j,   q(beta_j | s_j = 1) = N(mu_j, tau_star_j^{-1})
    Posterior mean weight: w_j = E_q[s_j * beta_j] = gamma_j * mu_j

Inference procedure:
    Alternates block-wise coordinate-ascent E-steps over (mu, tau_star, gamma)
    with empirical-Bayes M-step updates for (tau_beta, pi) until
    max(|w - w_old|) < tol or max_iter is reached.

Assumptions:
    - Standardized summary statistics (X'y / N = beta_marginal, X'X / N = R).
    - Block-diagonal LD structure defined by ``block_of_snp``.
    - Fixed residual precision tau_eps = 1 / (1 - h2) from source-only ``h2``.
    - Bounded empirical-Bayes updates: pi in ``pi_bounds`` and
      sigma_beta^2 >= ``min_sigma_b2``.

See docs/stage1.md for A1 adaptation rationale, verification results, and
limitations.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass
class VIPRSResult:
    """Outputs and diagnostics from a single source VIPRS fit."""

    weights: np.ndarray        # Posterior mean effect sizes: gamma * mu
    mu: np.ndarray             # Posterior slab means (M,)
    tau_star: np.ndarray       # Posterior slab precisions (M,)
    gamma: np.ndarray          # Posterior inclusion probabilities (M,)
    tau_eps: float             # Residual precision 1 / (1 - h2)
    tau_beta: float            # Final empirical-Bayes slab precision
    pi: float                  # Final empirical-Bayes prior inclusion prob
    n_iter: int                # Number of EM iterations executed
    converged: bool            # Whether max |w - w_old| < tol was reached
    max_delta: float           # Final max |w - w_old|
    elbo_trace: np.ndarray     # ELBO per iteration (empty if track_elbo=False)
    elbo_monotonic: bool       # True if ELBO never decreased beyond 1e-6


def _prepare_blocks(
    R: np.ndarray, block_of_snp: np.ndarray | None
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    """Extract per-block SNP index arrays, LD submatrices, and diagonals."""
    m = R.shape[0]
    if block_of_snp is None:
        block_of_snp = np.zeros(m, dtype=int)
    block_of_snp = np.asarray(block_of_snp)
    if block_of_snp.shape != (m,):
        raise ValueError(f"Expected block_of_snp shape ({m},), got {block_of_snp.shape}")

    groups: list[np.ndarray] = []
    ld_blocks: list[np.ndarray] = []
    diag_blocks: list[np.ndarray] = []
    for b in np.unique(block_of_snp):
        g = np.where(block_of_snp == b)[0]
        Rg = np.asarray(R[np.ix_(g, g)], dtype=np.float64)
        groups.append(g)
        ld_blocks.append(Rg)
        diag_blocks.append(np.diag(Rg).copy())
    return groups, ld_blocks, diag_blocks


def init_posterior(m: int, pi_init: float = 0.01) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Initialize variational parameters (mu, tau_star, gamma) for M SNPs."""
    mu = np.zeros(m, dtype=np.float64)
    tau_star = np.ones(m, dtype=np.float64)
    gamma = np.full(m, float(pi_init), dtype=np.float64)
    return mu, tau_star, gamma


def init_hyper(m: int, h2: float = 0.6, pi_init: float = 0.01) -> tuple[float, float, float]:
    """Initialize source-only hyperparameters (tau_eps, tau_beta, pi).

    With standardized phenotype variance = 1 and heritability ``h2``:
        sigma_e^2    = 1 - h2             => tau_eps  = 1 / (1 - h2)
        sigma_beta^2 = h2 / (M * pi_init) => tau_beta = (M * pi_init) / h2
    """
    if not (0.0 < h2 < 1.0):
        raise ValueError(f"h2 must lie strictly in (0, 1), got {h2}")
    if not (0.0 < pi_init < 1.0):
        raise ValueError(f"pi_init must lie strictly in (0, 1), got {pi_init}")
    tau_eps = 1.0 / (1.0 - h2)
    tau_beta = (m * pi_init) / h2
    return float(tau_eps), float(tau_beta), float(pi_init)


def e_step_blocks(
    beta_marginal: np.ndarray,
    groups: list[np.ndarray],
    ld_blocks: list[np.ndarray],
    diag_blocks: list[np.ndarray],
    n: float,
    mu: np.ndarray,
    tau_star: np.ndarray,
    gamma: np.ndarray,
    tau_eps: float,
    tau_beta: float,
    pi: float,
    u_clip: float = 30.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run one block-wise coordinate-ascent E-step over all M SNPs.

    For SNP ``j`` in block ``g``:
        tau_star_j = N * R_jj * tau_eps + tau_beta
        mu_j       = (N * tau_eps / tau_star_j) * (beta_j - sum_{i in g, i != j} R_ji w_i)
        u_j        = log(pi / (1 - pi)) + 0.5 * log(tau_beta / tau_star_j)
                     + 0.5 * tau_star_j * mu_j^2
        gamma_j    = sigmoid(clip(u_j, -u_clip, u_clip))

    Block partitioning restricts sums to block ``g`` (O(|g|) per SNP instead of
    O(M)). Within each block, maintaining ``Rq = R_g @ w_g`` is algebraically
    equivalent to a direct block dot product (both O(|g|) per SNP).
    """
    w = gamma * mu
    log_odds_prior = np.log(pi / (1.0 - pi))
    n_tau_eps = float(n) * tau_eps

    for g, Rg, dg in zip(groups, ld_blocks, diag_blocks):
        bg = beta_marginal[g]
        wg = w[g].copy()
        Rq = Rg @ wg

        # Per-SNP posterior slab precision in this block
        ts_g = n_tau_eps * dg + tau_beta
        log_prec_ratio = 0.5 * np.log(tau_beta / ts_g)

        for jj in range(len(g)):
            # Subtract SNP jj's current contribution so Rq[jj] = sum_{i != j} R_{ji} w_i
            old_w = wg[jj]
            if old_w != 0.0:
                Rq -= Rg[:, jj] * old_w

            ts_j = ts_g[jj]
            residual = bg[jj] - Rq[jj]
            mu_j = (n_tau_eps / ts_j) * residual

            u_j = log_odds_prior + log_prec_ratio[jj] + 0.5 * ts_j * (mu_j ** 2)
            u_j = float(np.clip(u_j, -u_clip, u_clip))
            gamma_j = 1.0 / (1.0 + np.exp(-u_j))

            idx = g[jj]
            tau_star[idx] = ts_j
            mu[idx] = mu_j
            gamma[idx] = gamma_j

            new_w = gamma_j * mu_j
            wg[jj] = new_w
            if new_w != 0.0:
                Rq += Rg[:, jj] * new_w

        w[g] = wg

    return mu, tau_star, gamma, w


def m_step(
    mu: np.ndarray,
    tau_star: np.ndarray,
    gamma: np.ndarray,
    pi_bounds: tuple[float, float] = (1e-4, 0.5),
    min_sigma_b2: float = 1e-8,
) -> tuple[float, float]:
    """Empirical-Bayes M-step for slab precision ``tau_beta`` and ``pi``."""
    gamma_sum = float(np.sum(gamma))
    second_moment = mu ** 2 + 1.0 / tau_star
    sigma_b2 = float(np.sum(gamma * second_moment)) / (gamma_sum + 1e-9)
    sigma_b2 = max(sigma_b2, min_sigma_b2)
    tau_beta = 1.0 / sigma_b2

    pi = float(np.clip(gamma_sum / len(gamma), pi_bounds[0], pi_bounds[1]))
    return tau_beta, pi


def compute_elbo(
    beta_marginal: np.ndarray,
    groups: list[np.ndarray],
    ld_blocks: list[np.ndarray],
    diag_blocks: list[np.ndarray],
    n: float,
    mu: np.ndarray,
    tau_star: np.ndarray,
    gamma: np.ndarray,
    tau_eps: float,
    tau_beta: float,
    pi: float,
) -> float:
    """Compute exact block-diagonal Evidence Lower Bound (ELBO).

    ELBO = E_q[ln p(y | beta, s)] - KL(q(s) || p(s)) - sum_j gamma_j KL(q(beta_j|s_j=1) || p(beta_j|s_j=1))

    Under standardized summary statistics (y'y = N, X'y = N * beta_marginal,
    X'X = N * R_block):
        E_q[||y - X(s*beta)||^2]
            = N - 2 N w' beta_marginal
              + N sum_g [ w_g' R_g w_g + sum_{j in g} R_jj (gamma_j (mu_j^2 + 1/tau_star_j) - w_j^2) ]
    """
    n_f = float(n)
    w = gamma * mu
    second_moment = mu ** 2 + 1.0 / tau_star

    quad_term = 0.0
    for g, Rg, dg in zip(groups, ld_blocks, diag_blocks):
        wg = w[g]
        quad_term += float(wg @ (Rg @ wg))
        quad_term += float(np.sum(dg * (gamma[g] * second_moment[g] - wg ** 2)))

    expected_rss = n_f - 2.0 * n_f * float(w @ beta_marginal) + n_f * quad_term
    loglik = 0.5 * n_f * np.log(tau_eps / (2.0 * np.pi)) - 0.5 * tau_eps * expected_rss

    # Gaussian KL for slab component (weighted by gamma_j)
    kl_beta = 0.5 * float(
        np.sum(gamma * (np.log(tau_star / tau_beta) + tau_beta * second_moment - 1.0))
    )

    # Bernoulli KL for spike-and-slab indicators (safe at gamma in {0, 1})
    g_safe = np.clip(gamma, 1e-300, 1.0 - 1e-16)
    kl_s = float(
        np.sum(
            gamma * (np.log(g_safe) - np.log(pi))
            + (1.0 - gamma) * (np.log(1.0 - g_safe) - np.log(1.0 - pi))
        )
    )

    return float(loglik - kl_beta - kl_s)


def fit_viprs(
    beta_marginal: np.ndarray,
    R: np.ndarray,
    n: float,
    block_of_snp: np.ndarray | None = None,
    h2: float = 0.6,
    pi_init: float = 0.01,
    max_iter: int = 200,
    tol: float = 1e-7,
    pi_bounds: tuple[float, float] = (1e-4, 0.5),
    min_sigma_b2: float = 1e-8,
    track_elbo: bool = True,
) -> VIPRSResult:
    """Fit VIPRS posterior effect weights from discovery summary statistics + LD."""
    beta_marginal = np.asarray(beta_marginal, dtype=np.float64)
    R = np.asarray(R, dtype=np.float64)
    m = len(beta_marginal)
    if R.shape != (m, m):
        raise ValueError(f"Expected LD matrix shape ({m}, {m}), got {R.shape}")

    groups, ld_blocks, diag_blocks = _prepare_blocks(R, block_of_snp)
    mu, tau_star, gamma = init_posterior(m, pi_init=pi_init)
    tau_eps, tau_beta, pi = init_hyper(m, h2=h2, pi_init=pi_init)

    w = gamma * mu
    elbo_list: list[float] = []
    converged = False
    max_delta = float("inf")
    it = 0

    for it in range(1, max_iter + 1):
        w_old = w.copy()
        mu, tau_star, gamma, w = e_step_blocks(
            beta_marginal,
            groups,
            ld_blocks,
            diag_blocks,
            n,
            mu,
            tau_star,
            gamma,
            tau_eps,
            tau_beta,
            pi,
        )
        tau_beta, pi = m_step(
            mu,
            tau_star,
            gamma,
            pi_bounds=pi_bounds,
            min_sigma_b2=min_sigma_b2,
        )
        if track_elbo:
            elbo_list.append(
                compute_elbo(
                    beta_marginal,
                    groups,
                    ld_blocks,
                    diag_blocks,
                    n,
                    mu,
                    tau_star,
                    gamma,
                    tau_eps,
                    tau_beta,
                    pi,
                )
            )
        max_delta = float(np.max(np.abs(w - w_old)))
        if max_delta < tol:
            converged = True
            break

    elbo_trace = np.asarray(elbo_list, dtype=np.float64)
    if len(elbo_trace) >= 2:
        elbo_monotonic = bool(np.all(np.diff(elbo_trace) >= -1e-6))
    else:
        elbo_monotonic = True

    return VIPRSResult(
        weights=w,
        mu=mu,
        tau_star=tau_star,
        gamma=gamma,
        tau_eps=tau_eps,
        tau_beta=tau_beta,
        pi=pi,
        n_iter=it,
        converged=converged,
        max_delta=max_delta,
        elbo_trace=elbo_trace,
        elbo_monotonic=elbo_monotonic,
    )
