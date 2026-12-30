"""Anisotropic Mixed-Norm (gamma_x, gamma_y)-Divergence Cluster-Weighted Models
and Bounded-Influence Inference.

Pure NumPy / SciPy / scikit-learn implementation (zero deep-learning framework
dependencies) providing:
  - Fixed Multivariate Student-t Mixture Sobol QMC outer integration
    (`build_mvt_mixture_qmc`);
  - Exact-gradient L-BFGS-B estimation for shared-covariate (tied covariate density) and
    component-specific (free component covariate densities), supporting both anisotropic
    mixed-norm (unconstrained block-minimum boundary gamma_x = 1 / (p + 1), gamma_y = 1 / 2, and equal-ARE allocations) and exact closed-form
    isotropic joint gamma = 1 CWM (`fit_mixed_norm_cwm`, `predict_mixed_norm_cwm`);
  - Exact-centered bounded-influence assignment-independence score test
    (`assignment_independence_score_test`);
  - Non-singular regular-scaled Godambe gamma-BIC component selection
    (`select_k_gamma_bic`).
"""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.linalg import solve_triangular
from scipy.optimize import minimize
from scipy.special import gammaln, logsumexp
from scipy.stats import chi2, norm, qmc
from sklearn.cluster import KMeans

try:
    import numba as _numba

    HAS_NUMBA = True
except ImportError:  # pragma: no cover
    _numba = None
    HAS_NUMBA = False

LOG2PI = math.log(2.0 * math.pi)
LOG2 = math.log(2.0)
INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)

# Unified Composite Component-Scale Gauss-Legendre (CC-GL) quadrature constants:
# 7 component-scale breakpoints per component and Q = 12 Gauss-Legendre nodes per sub-interval
_CCGL_Q = 12
_CCGL_C = np.array([-10.0, -4.0, -1.5, 0.0, 1.5, 4.0, 10.0], dtype=np.float64)
_CCGL_XI, _CCGL_W = leggauss(_CCGL_Q)
_CCGL_LOG_W = np.log(_CCGL_W)
_CCGL_HALF_1M_XI = 0.5 * (1.0 - _CCGL_XI)
_CCGL_HALF_1P_XI = 0.5 * (1.0 + _CCGL_XI)

# Unified L-BFGS-B convergence tolerances across all solver paths
_LBFGS_FTOL = 1e-9
_LBFGS_GTOL = 1e-5


def _resolve_verified_legit_log_weights(
    n: int,
    verified_legit_idx: np.ndarray | list[int] | None,
    verified_legit_boost: float,
    base_obs_log_weights: np.ndarray | None = None,
) -> tuple[np.ndarray | None, np.ndarray]:
    """Build normalized observation log-weights for verified legitimate minority feedback."""
    if verified_legit_idx is None:
        return base_obs_log_weights, np.empty(0, dtype=np.int64)
    arr = np.asarray(verified_legit_idx)
    if arr.dtype == bool:
        if arr.shape != (n,):
            raise ValueError(
                f"Boolean verified_legit_idx must have shape ({n},), got {arr.shape}."
            )
        idx = np.flatnonzero(arr)
    else:
        idx = np.unique(arr.astype(np.int64).ravel())
        if idx.size > 0 and (int(np.min(idx)) < 0 or int(np.max(idx)) >= n):
            raise ValueError(f"verified_legit_idx values must lie in [0, {n - 1}].")
    if idx.size == 0:
        return base_obs_log_weights, idx
    boost = float(verified_legit_boost)
    if not (boost >= 1.0 and math.isfinite(boost)):
        raise ValueError(
            f"verified_legit_boost must be finite and >= 1.0, got {verified_legit_boost}."
        )
    if base_obs_log_weights is not None:
        log_w = np.asarray(base_obs_log_weights, dtype=np.float64).copy()
    else:
        log_w = np.zeros(n, dtype=np.float64)
    log_w[idx] += math.log(boost)
    log_w = log_w - float(logsumexp(log_w))
    return log_w, idx


# =============================================================================
# 1. Fixed Multivariate Student-t Mixture Sobol QMC Proposal
# =============================================================================
def build_mvt_mixture_qmc(
    X: np.ndarray,
    M_per_comp: int = 512,
    n_comp: int = 3,
    df: float = 5.0,
    scale_mult: float = 1.15,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Build a fixed data-driven Multivariate Student-t mixture Sobol QMC proposal.

    The proposal nodes and exact log-densities are constructed once prior to
    optimization so the outer integral is deterministic and independent of
    optimization iterate t.

    Parameters
    ----------
    X : array-like of shape (n, p) or (n,)
        Observed covariate matrix.
    M_per_comp : int, default=512
        Number of scrambled Sobol nodes per mixture component (power of 2
        recommended for exact balance properties and zero Sobol warnings).
    n_comp : int, default=3
        Number of mixture components in the proposal.
    df : float, default=5.0
        Degrees of freedom of each multivariate Student-t component.
    scale_mult : float, default=1.15
        Scale inflation factor for heavy-tailed support coverage.
    seed : int, default=0
        Random seed for KMeans clustering and scrambled Sobol sequences.

    Returns
    -------
    Z_nodes : ndarray of shape (C * M_per_comp, p)
        Fixed QMC integration nodes.
    log_q : ndarray of shape (C * M_per_comp,)
        Exact log proposal density evaluated at each node.
    """
    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim == 1:
        X_arr = X_arr[:, None]
    n, p = X_arr.shape
    if n < 1 or p < 1:
        raise ValueError("X must be non-empty.")
    if M_per_comp < 1:
        raise ValueError("M_per_comp must be >= 1.")
    if df <= 0.0:
        raise ValueError("df must be strictly positive.")

    # Robust coordinatewise location & scale (50% breakdown) with scale-equivariant floor
    med = np.median(X_arr, axis=0)
    mad = 1.4826 * np.median(np.abs(X_arr - med), axis=0)
    q75, q25 = np.percentile(X_arr, [75.0, 25.0], axis=0)
    iqr_scale = (q75 - q25) / 1.3489795
    rob_scale = np.where(mad > 1e-12, mad, iqr_scale)
    raw_std = np.std(X_arr, axis=0)
    rob_scale = np.where(rob_scale > 1e-12, rob_scale, raw_std)
    global_mad = float(np.median(rob_scale))
    scale_floor = 1e-6 * global_mad if global_mad > 0.0 else 1e-6
    rob_scale = np.maximum(rob_scale, scale_floor)

    # Trim up to top 10% extreme coordinatewise-MAD radial outliers (rad > 8.0) to preserve
    # legitimate minority clusters (e.g. 8% at 4.5 sigma) while rejecting extreme leverage
    C = min(int(n_comp), max(1, n // 20))
    if n >= 10:
        rad = np.sqrt(np.mean(((X_arr - med) / rob_scale) ** 2, axis=1))
        n_keep = max(min(n, max(3, C)), int(math.floor(0.90 * n)))
        order_rad = np.argsort(rad)
        core_mask = np.zeros(n, dtype=bool)
        core_mask[order_rad[:n_keep]] = True
        core_mask |= rad <= 8.0
        X_core = X_arr[core_mask]
    else:
        X_core = X_arr

    if C > 1 and len(X_core) >= C:
        X_core_std = (X_core - med) / rob_scale
        km = KMeans(n_clusters=C, n_init=5, random_state=int(seed)).fit(X_core_std)
        centers = (
            med[None, :]
            + np.asarray(km.cluster_centers_, dtype=np.float64) * rob_scale[None, :]
        )
        labels = km.labels_
    else:
        C = 1
        centers = np.median(X_core, axis=0, keepdims=True)
        labels = np.zeros(len(X_core), dtype=int)

    core_std = np.std(X_core, axis=0)
    global_scale = np.where(
        core_std > scale_floor,
        np.minimum(np.maximum(core_std, 0.5 * rob_scale), 3.0 * rob_scale),
        rob_scale,
    )
    global_scale = np.maximum(global_scale, scale_floor)

    scales = np.empty((C, p), dtype=np.float64)
    for c in range(C):
        pts = X_core[labels == c]
        if len(pts) > 2:
            pts_med = np.median(pts, axis=0)
            pts_mad = 1.4826 * np.median(np.abs(pts - pts_med), axis=0)
            pts_std = np.std(pts, axis=0)
            s_raw = np.where(
                pts_mad > scale_floor, np.minimum(pts_std, 3.0 * pts_mad), pts_std
            )
            s_c = np.maximum(s_raw, 0.25 * global_scale)
        else:
            s_c = global_scale
        scales[c] = float(scale_mult) * s_c

    m_int = max(1, int(M_per_comp))
    m_pow = (m_int - 1).bit_length()

    nodes_list = []
    for c in range(C):
        eng = qmc.Sobol(d=p + 1, scramble=True, seed=int(seed) + 101 * (c + 1))
        u = eng.random_base2(m_pow)
        u = np.clip(u, 1e-6, 1.0 - 1e-6)
        g = norm.ppf(u[:, :p])
        s_chi = chi2.ppf(u[:, p], df=df)
        z_std = g / np.sqrt(s_chi[:, None] / df)
        nodes_list.append(centers[c][None, :] + z_std * scales[c][None, :])

    Z_nodes = np.vstack(nodes_list).astype(np.float64)
    c_mvt = (
        float(gammaln(0.5 * (df + p)))
        - float(gammaln(0.5 * df))
        - 0.5 * p * math.log(df * math.pi)
    )
    log_comps = np.empty((C, Z_nodes.shape[0]), dtype=np.float64)
    for c in range(C):
        diff = (Z_nodes - centers[c][None, :]) / scales[c][None, :]
        d2 = np.sum(diff * diff, axis=1)
        log_comps[c] = (
            c_mvt
            - float(np.sum(np.log(scales[c])))
            - 0.5 * (df + p) * np.log1p(d2 / df)
        )
    log_q = logsumexp(log_comps, axis=0) - math.log(C)
    return Z_nodes, log_q.astype(np.float64)


# =============================================================================
# 1b. Pareto-Optimal Exponent Law & Exact Gaussian GES / ARE Helpers
# =============================================================================
def pareto_optimal_gamma_x(p: int) -> float:
    """Unique B-optimal covariate exponent gamma_x*(p) = 1 / (p + 1)."""
    p_int = int(p)
    if p_int < 1:
        raise ValueError(f"p must be >= 1, got {p}.")
    return 1.0 / (p_int + 1.0)


def pareto_optimal_gamma_y() -> float:
    """Unique B-optimal scalar response exponent gamma_y* = 1 / 2."""
    return 0.5


def gaussian_gamma_ges(gamma: float, p: int) -> float:
    """Exact Mahalanobis-norm Gross-Error Sensitivity of p-dim Gaussian gamma-divergence."""
    g = float(gamma)
    if g <= 0.0:
        raise ValueError("gamma must be > 0.")
    return float(((1.0 + g) ** (0.5 * p + 1.0)) / math.sqrt(math.e * g))


def gaussian_gamma_are(gamma: float, p: int) -> float:
    """Exact Asymptotic Relative Efficiency of p-dim Gaussian gamma-divergence location."""
    g = float(gamma)
    if g < 0.0:
        raise ValueError("gamma must be >= 0.")
    return float(((1.0 + 2.0 * g) ** (0.5 * p + 1.0)) / ((1.0 + g) ** (p + 2.0)))


# =============================================================================
# 2. Parameter Packing / Unpacking & Exact Analytic Objective + Gradient
# =============================================================================
def _softmax_1d(u: np.ndarray) -> np.ndarray:
    u_shift = u - float(np.max(u))
    ex = np.exp(u_shift)
    return ex / float(np.sum(ex))


def _build_L_mats(
    log_diag_L: np.ndarray,
    off_L: np.ndarray | None,
    cov_type: str = "diag",
) -> np.ndarray:
    """Construct (K, p, p) lower-triangular Cholesky matrices L_k."""
    K, p = log_diag_L.shape
    diag_L = np.exp(log_diag_L)
    L = np.zeros((K, p, p), dtype=np.float64)
    idx_d = np.arange(p)
    L[:, idx_d, idx_d] = diag_L
    if cov_type == "full" and p > 1 and off_L is not None:
        ti, tj = np.tril_indices(p, k=-1)
        L[:, ti, tj] = off_L
    return L


def pack_mixed_norm_params(
    pi: np.ndarray,
    mu: np.ndarray,
    log_s: np.ndarray,
    beta0: np.ndarray,
    beta: np.ndarray,
    log_sig: np.ndarray,
    covariate_model: str = "component_specific",
    pi_min: float = 1e-3,
    cov_type: str = "diag",
    off_L: np.ndarray | None = None,
) -> np.ndarray:
    """Pack CWM parameters into an unconstrained/boxed 1D vector.

    When ``cov_type == "diag"``, layout is:
      [u_pi, mu, log_s, beta0, beta, log_sig].
    When ``cov_type == "full"``, ``log_s`` holds log-diagonal Cholesky entries
    and ``off_L`` holds strictly lower-triangular Cholesky entries of shape
    ``(n_x, p*(p-1)//2)``:
      [u_pi, mu, log_diag_L, off_L, beta0, beta, log_sig].
    """
    K = len(pi)
    if K == 1:
        u_pi = np.empty(0, dtype=np.float64)
    else:
        avail = max(1.0 - K * pi_min, 1e-6)
        q = np.clip((np.asarray(pi, dtype=np.float64) - pi_min) / avail, 1e-6, 1.0)
        q = q / np.sum(q)
        u_pi = np.log(q[:-1]) - math.log(float(q[-1]))

    mu_arr = np.asarray(mu, dtype=np.float64)
    ls_arr = np.asarray(log_s, dtype=np.float64)
    if covariate_model == "shared":
        mu_pack = mu_arr[0:1] if mu_arr.ndim == 2 else mu_arr.reshape(1, -1)
        ls_pack = ls_arr[0:1] if ls_arr.ndim == 2 else ls_arr.reshape(1, -1)
    else:
        mu_pack = mu_arr
        ls_pack = ls_arr

    p = mu_pack.shape[1]
    n_x = mu_pack.shape[0]
    parts = [u_pi, mu_pack.ravel(), ls_pack.ravel()]

    if cov_type == "full":
        n_off = p * (p - 1) // 2
        if n_off > 0:
            if off_L is None:
                off_pack = np.zeros((n_x, n_off), dtype=np.float64)
            else:
                off_arr = np.asarray(off_L, dtype=np.float64)
                if covariate_model == "shared":
                    off_pack = (
                        off_arr[0:1] if off_arr.ndim == 2 else off_arr.reshape(1, n_off)
                    )
                else:
                    off_pack = off_arr.reshape(n_x, n_off)
            parts.append(off_pack.ravel())

    parts.extend(
        [
            np.asarray(beta0, dtype=np.float64).ravel(),
            np.asarray(beta, dtype=np.float64).ravel(),
            np.asarray(log_sig, dtype=np.float64).ravel(),
        ]
    )
    return np.concatenate(parts).astype(np.float64)


def unpack_mixed_norm_params(
    vec: np.ndarray,
    K: int,
    p: int,
    covariate_model: str = "component_specific",
    pi_min: float = 1e-3,
    cov_type: str = "diag",
):
    """Unpack parameter vector.

    For ``cov_type == "diag"`` returns the 7-tuple:
      (pi, q_soft, mu, log_s, beta0, beta, log_sig).
    For ``cov_type == "full"`` returns an 8-tuple:
      (pi, q_soft, mu, log_diag_L, off_L, beta0, beta, log_sig).
    """
    idx = 0
    if K == 1:
        q_soft = np.array([1.0], dtype=np.float64)
        pi = np.array([1.0], dtype=np.float64)
    else:
        u_pi = np.concatenate([vec[idx : idx + K - 1], [0.0]])
        idx += K - 1
        q_soft = _softmax_1d(u_pi)
        pi = pi_min + (1.0 - K * pi_min) * q_soft

    n_x = 1 if covariate_model == "shared" else K
    mu_raw = vec[idx : idx + n_x * p].reshape(n_x, p)
    idx += n_x * p
    ls_raw = vec[idx : idx + n_x * p].reshape(n_x, p)
    idx += n_x * p

    off_L = None
    if cov_type == "full":
        n_off = p * (p - 1) // 2
        if n_off > 0:
            off_raw = vec[idx : idx + n_x * n_off].reshape(n_x, n_off)
            idx += n_x * n_off
        else:
            off_raw = np.zeros((n_x, 0), dtype=np.float64)
        if covariate_model == "shared":
            off_L = np.broadcast_to(off_raw, (K, n_off))
        else:
            off_L = off_raw

    if covariate_model == "shared":
        mu = np.broadcast_to(mu_raw, (K, p))
        log_s = np.broadcast_to(ls_raw, (K, p))
    else:
        mu = mu_raw
        log_s = ls_raw

    beta0 = vec[idx : idx + K]
    idx += K
    beta = vec[idx : idx + K * p].reshape(K, p)
    idx += K * p
    log_sig = vec[idx : idx + K]

    if cov_type == "full":
        return pi, q_soft, mu, log_s, off_L, beta0, beta, log_sig
    return pi, q_soft, mu, log_s, beta0, beta, log_sig


def _eval_log_qx_and_cache(
    Z: np.ndarray,
    mu: np.ndarray,
    log_s: np.ndarray,
    off_L: np.ndarray | None = None,
    cov_type: str = "diag",
) -> tuple[np.ndarray, dict[str, Any]]:
    """Evaluate Gaussian covariate log-densities log q_k(z_n) for diag or full Sigma_k."""
    N, p = Z.shape
    K = mu.shape[0]
    if cov_type == "diag":
        inv_s = np.exp(-log_s)
        u_z = (Z[:, None, :] - mu[None, :, :]) * inv_s[None, :, :]  # (N, K, p)
        log_pz = (
            -0.5 * p * LOG2PI
            - np.sum(log_s, axis=1)[None, :]
            - 0.5 * np.sum(u_z * u_z, axis=2)
        )
        return log_pz, {"u_z": u_z, "inv_s": inv_s, "L_mats": None, "cov_type": "diag"}

    L_mats = _build_L_mats(log_s, off_L, cov_type="full")  # (K, p, p)
    u_z = np.empty((N, K, p), dtype=np.float64)
    log_det_L = np.sum(log_s, axis=1)  # (K,)
    for k in range(K):
        diff_k = (Z - mu[k][None, :]).T  # (p, N)
        u_z[:, k, :] = solve_triangular(
            L_mats[k], diff_k, lower=True, check_finite=False
        ).T
    log_pz = -0.5 * p * LOG2PI - log_det_L[None, :] - 0.5 * np.sum(u_z * u_z, axis=2)
    return log_pz, {"u_z": u_z, "inv_s": None, "L_mats": L_mats, "cov_type": "full"}


def _accum_grad_log_qx(
    c_ik: np.ndarray,
    q_cache: dict[str, Any],
    g_mu: np.ndarray,
    g_log_s: np.ndarray,
    g_off_L: np.ndarray | None = None,
) -> None:
    """Accumulate sum_n c_ik[n, k] * grad_(mu_k, L_k) log q_k(z_n)."""
    u_z = q_cache["u_z"]  # (N, K, p)
    if q_cache["cov_type"] == "diag":
        inv_s = q_cache["inv_s"]
        g_mu += np.einsum("nk,nkp->kp", c_ik, u_z) * inv_s
        g_log_s += np.einsum("nk,nkp->kp", c_ik, u_z * u_z - 1.0)
        return

    L_mats = q_cache["L_mats"]  # (K, p, p)
    K, p = g_mu.shape
    ti, tj = np.tril_indices(p, k=-1) if p > 1 else (None, None)
    eye_p = np.eye(p, dtype=np.float64)
    for k in range(K):
        ck = c_ik[:, k]  # (N,)
        ck_sum = float(np.sum(ck))
        if ck_sum == 0.0 and not np.any(ck):
            continue
        uk = u_z[:, k, :]  # (N, p)
        Lk = L_mats[k]
        # g_mu_k = L_k^{-T} (sum_n c_{nk} u_{nk})
        sum_cu = ck @ uk  # (p,)
        g_mu[k] += solve_triangular(
            Lk, sum_cu, lower=True, trans="T", check_finite=False
        )
        # G_{L_k} = L_k^{-T} (sum_n c_{nk} u_{nk} u_{nk}^T - (sum_n c_{nk}) I_p)
        M_k = (uk.T * ck[None, :]) @ uk - ck_sum * eye_p  # (p, p)
        G_Lk = solve_triangular(Lk, M_k, lower=True, trans="T", check_finite=False)
        g_log_s[k] += np.diag(Lk) * np.diag(G_Lk)
        if p > 1 and g_off_L is not None:
            g_off_L[k] += G_Lk[ti, tj]


def _eval_log_phi1_and_cache(
    Z: np.ndarray,
    pi: np.ndarray,
    mu: np.ndarray,
    log_s: np.ndarray,
    beta0: np.ndarray,
    beta: np.ndarray,
    log_sig: np.ndarray,
    off_L: np.ndarray | None = None,
    cov_type: str = "diag",
) -> tuple[np.ndarray, dict[str, Any]]:
    """Evaluate exact closed-form log Phi_1(z; theta) = log int p_theta(z, y)^2 dy."""
    N, p = Z.shape
    K = len(pi)
    sig2 = np.exp(2.0 * log_sig)

    log_pz, q_cache = _eval_log_qx_and_cache(
        Z, mu, log_s, off_L=off_L, cov_type=cov_type
    )
    log_w = np.log(pi)[None, :] + log_pz  # (N, K)

    mu_y = beta0[None, :] + Z @ beta.T  # (N, K)
    dy = mu_y[:, :, None] - mu_y[:, None, :]  # (N, K, K)
    v_sum = sig2[:, None] + sig2[None, :]  # (K, K)
    inv_v = 1.0 / v_sum
    log_I = (
        -0.5 * (LOG2PI + np.log(v_sum))[None, :, :]
        - 0.5 * (dy * dy) * inv_v[None, :, :]
    )
    T = log_w[:, :, None] + log_w[:, None, :] + log_I  # (N, K, K)
    log_phi1 = logsumexp(T.reshape(N, K * K), axis=1)

    cache = {
        "q_cache": q_cache,
        "diff_z": q_cache["u_z"],
        "inv_s": q_cache["inv_s"],
        "sig2": sig2,
        "log_pz": log_pz,
        "mu_y": mu_y,
        "dy": dy,
        "inv_v": inv_v,
        "T": T,
        "log_phi1": log_phi1,
    }
    return log_phi1, cache


def _accum_grad_log_phi1(
    Z: np.ndarray,
    weights_phi: np.ndarray,
    cache: dict[str, Any],
    g_log_pi: np.ndarray,
    g_mu: np.ndarray,
    g_log_s: np.ndarray,
    g_beta0: np.ndarray,
    g_beta: np.ndarray,
    g_log_sig: np.ndarray,
    g_off_L: np.ndarray | None = None,
) -> None:
    """Accumulate sum_i weights_phi[i] * grad_theta log Phi_1(z_i; theta)."""
    T = cache["T"]
    log_phi1 = cache["log_phi1"]
    P = np.exp(T - log_phi1[:, None, None])  # (N, K, K), symmetric in (j, l)

    M_ik = 2.0 * np.sum(P, axis=2)  # (N, K)
    c_ik = weights_phi[:, None] * M_ik  # (N, K)

    g_log_pi += np.sum(c_ik, axis=0)
    _accum_grad_log_qx(c_ik, cache["q_cache"], g_mu, g_log_s, g_off_L=g_off_L)

    dy = cache["dy"]
    inv_v = cache["inv_v"]
    sig2 = cache["sig2"]

    g_muy = -2.0 * weights_phi[:, None] * np.sum(P * dy * inv_v[None, :, :], axis=2)
    g_beta0 += np.sum(g_muy, axis=0)
    g_beta += g_muy.T @ Z

    quad_v = (dy * dy) * inv_v[None, :, :] - 1.0
    term_sig = np.sum(P * inv_v[None, :, :] * quad_v, axis=2)
    g_log_sig += 2.0 * sig2 * np.sum(weights_phi[:, None] * term_sig, axis=0)


def _eval_log_phi_gy_and_cache(
    Z: np.ndarray,
    pi: np.ndarray,
    mu: np.ndarray,
    log_s: np.ndarray,
    beta0: np.ndarray,
    beta: np.ndarray,
    log_sig: np.ndarray,
    gamma_y: float = 0.5,
    off_L: np.ndarray | None = None,
    cov_type: str = "diag",
) -> tuple[np.ndarray, dict[str, Any]]:
    """Evaluate log Phi_{gamma_y}(z; theta) = log int p_theta(z, y)^{1+gamma_y} dy.

    Uses exact closed form when gamma_y == 1.0 or K == 1, and vectorized Composite
    Component-Scale Gauss-Legendre (CC-GL) quadrature in log-space for general
    gamma_y in (0, 1) and K >= 2: union of 7 component-scale breakpoints
    c = (-10, -4, -1.5, 0, 1.5, 4, 10) per component with Q = 12 Gauss-Legendre
    nodes per sorted sub-interval.
    """
    if abs(gamma_y - 1.0) < 1e-12:
        log_phi1, cache = _eval_log_phi1_and_cache(
            Z, pi, mu, log_s, beta0, beta, log_sig, off_L=off_L, cov_type=cov_type
        )
        cache["exact_phi1"] = True
        return log_phi1, cache

    N, _ = Z.shape
    K = len(pi)
    log_pz, q_cache = _eval_log_qx_and_cache(
        Z, mu, log_s, off_L=off_L, cov_type=cov_type
    )
    log_w = np.log(pi)[None, :] + log_pz  # (N, K)

    # Exact closed form for K == 1
    if K == 1:
        mu_y = beta0[None, :] + Z @ beta.T  # (N, 1)
        log_I0 = (
            -0.5 * math.log(1.0 + gamma_y)
            - 0.5 * gamma_y * LOG2PI
            - gamma_y * float(log_sig[0])
        )
        log_phi = (1.0 + gamma_y) * log_w[:, 0] + log_I0
        cache = {
            "exact_phi1": False,
            "exact_k1": True,
            "q_cache": q_cache,
            "log_pz": log_pz,
            "mu_y": mu_y,
            "gamma_y": gamma_y,
            "log_phi": log_phi,
        }
        return log_phi, cache

    sig = np.exp(log_sig)  # (K,)
    inv_sig = np.exp(-log_sig)  # (K,)
    mu_y = beta0[None, :] + Z @ beta.T  # (N, K)

    # Sorted union of component-scale breakpoints: (N, K, 7) -> (N, 7*K)
    bp = mu_y[:, :, None] + sig[None, :, None] * _CCGL_C[None, None, :]
    bp_flat = bp.reshape(N, -1)
    order = np.argsort(bp_flat, axis=1)
    b_sorted = np.take_along_axis(bp_flat, order, axis=1)  # (N, 7*K)

    # Sub-interval half-widths and midpoints: (N, M) where M = 7*K - 1
    h = 0.5 * (b_sorted[:, 1:] - b_sorted[:, :-1])
    mid = 0.5 * (b_sorted[:, 1:] + b_sorted[:, :-1])
    valid = h > 0.0
    h_safe = np.where(valid, h, 1.0)
    log_h = np.where(valid, np.log(h_safe), -np.inf)

    M = h.shape[1]
    Q = len(_CCGL_XI)
    # Composite Gauss-Legendre nodes flattened to (N, S) with S = M * Q
    y_nodes = (mid[:, :, None] + h[:, :, None] * _CCGL_XI[None, None, :]).reshape(
        N, M * Q
    )
    # Standardized residuals: (N, S, K)
    r_nsk = (y_nodes[:, :, None] - mu_y[:, None, :]) * inv_sig[None, None, :]
    base_nk = log_w - 0.5 * LOG2PI - log_sig[None, :]  # (N, K)
    log_p_nsk = base_nk[:, None, :] - 0.5 * (r_nsk * r_nsk)  # (N, S, K)
    if K == 2:
        log_P_ns = np.logaddexp(log_p_nsk[:, :, 0], log_p_nsk[:, :, 1])
    else:
        m_p = np.max(log_p_nsk, axis=2)
        log_P_ns = m_p + np.log(np.sum(np.exp(log_p_nsk - m_p[:, :, None]), axis=2))

    log_T_ns = (log_h[:, :, None] + _CCGL_LOG_W[None, None, :]).reshape(N, M * Q) + (
        1.0 + gamma_y
    ) * log_P_ns
    m_t = np.max(log_T_ns, axis=1)
    exp_T = np.exp(log_T_ns - m_t[:, None])
    sum_T = np.sum(exp_T, axis=1)
    log_phi = m_t + np.log(sum_T)
    A_ns = exp_T / sum_T[:, None]  # (N, S)

    cache = {
        "exact_phi1": False,
        "exact_k1": False,
        "q_cache": q_cache,
        "log_pz": log_pz,
        "mu_y": mu_y,
        "sig": sig,
        "inv_sig": inv_sig,
        "order": order,
        "valid": valid,
        "h_safe": h_safe,
        "M": M,
        "Q": Q,
        "r_nsk": r_nsk,
        "log_p_nsk": log_p_nsk,
        "log_P_ns": log_P_ns,
        "A_ns": A_ns,
        "log_phi": log_phi,
        "gamma_y": gamma_y,
    }
    return log_phi, cache


def _per_obs_grad_log_phi_gy_ccgl(
    weights_phi: np.ndarray,
    cache: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-observation exact Leibniz analytic gradient of weights_phi[n] * log Phi_{gamma_y}(z_n)
    under CC-GL quadrature (or exact K=1 closed form), returning (c_ik, g_muy, g_lsig_n) of shape (N, K)."""
    gamma_y = float(cache["gamma_y"])
    if cache.get("exact_k1", False):
        N = len(weights_phi)
        c_ik = ((1.0 + gamma_y) * weights_phi)[:, None]
        g_muy = np.zeros((N, 1), dtype=np.float64)
        g_lsig_n = (-gamma_y * weights_phi)[:, None]
        return c_ik, g_muy, g_lsig_n

    sig = cache["sig"]  # (K,)
    inv_sig = cache["inv_sig"]  # (K,)
    order = cache["order"]  # (N, 7*K)
    valid = cache["valid"]  # (N, M)
    h_safe = cache["h_safe"]  # (N, M)
    M = cache["M"]
    Q = cache["Q"]
    r_nsk = cache["r_nsk"]  # (N, S, K)
    A_ns = cache["A_ns"]  # (N, S)
    N = r_nsk.shape[0]
    K = len(sig)
    n_c = len(_CCGL_C)

    Q_nsk = np.exp(cache["log_p_nsk"] - cache["log_P_ns"][:, :, None])  # (N, S, K)
    B_nsk = ((weights_phi * (1.0 + gamma_y))[:, None] * A_ns)[
        :, :, None
    ] * Q_nsk  # (N, S, K)

    # Weight on log w_{n, k} = log pi_k + log q_k(z_n)
    c_ik = np.sum(B_nsk, axis=1)  # (N, K)

    # Direct integrand derivatives at fixed nodes y_{n,m,q}
    Br_inv = B_nsk * r_nsk * inv_sig[None, None, :]  # (N, S, K)
    g_muy_dir = np.sum(Br_inv, axis=1)  # (N, K)
    g_lsig_dir = np.sum(B_nsk * (r_nsk * r_nsk - 1.0), axis=1)  # (N, K)

    # Exact Leibniz boundary / node-movement chain rule through b_{n,m} = mu_y[n,k] + c_r * sig[k]
    g_y_nmq = (-np.sum(Br_inv, axis=2)).reshape(N, M, Q)  # (N, M, Q)
    sum_A_nm = np.sum(A_ns.reshape(N, M, Q), axis=2)  # (N, M)
    g_h_nm = np.where(valid, (weights_phi[:, None] * sum_A_nm) / h_safe, 0.0)  # (N, M)

    g_b_left = -0.5 * g_h_nm + g_y_nmq @ _CCGL_HALF_1M_XI
    g_b_right = 0.5 * g_h_nm + g_y_nmq @ _CCGL_HALF_1P_XI

    g_b_sorted = np.zeros((N, K * n_c), dtype=np.float64)
    g_b_sorted[:, :-1] += g_b_left
    g_b_sorted[:, 1:] += g_b_right

    g_bp_flat = np.empty_like(g_b_sorted)
    np.put_along_axis(g_bp_flat, order, g_b_sorted, axis=1)
    g_bp = g_bp_flat.reshape(N, K, n_c)

    g_muy_leib = np.sum(g_bp, axis=2)  # (N, K)
    g_lsig_leib = sig[None, :] * (g_bp @ _CCGL_C)  # (N, K)
    return c_ik, g_muy_dir + g_muy_leib, g_lsig_dir + g_lsig_leib


def _accum_grad_log_phi_gy(
    Z: np.ndarray,
    weights_phi: np.ndarray,
    cache: dict[str, Any],
    g_log_pi: np.ndarray,
    g_mu: np.ndarray,
    g_log_s: np.ndarray,
    g_beta0: np.ndarray,
    g_beta: np.ndarray,
    g_log_sig: np.ndarray,
    g_off_L: np.ndarray | None = None,
) -> None:
    """Accumulate sum_n weights_phi[n] * grad_theta log Phi_{gamma_y}(z_n; theta)."""
    if cache.get("exact_phi1", True):
        _accum_grad_log_phi1(
            Z,
            weights_phi,
            cache,
            g_log_pi,
            g_mu,
            g_log_s,
            g_beta0,
            g_beta,
            g_log_sig,
            g_off_L=g_off_L,
        )
        return

    c_ik, g_muy, g_lsig_n = _per_obs_grad_log_phi_gy_ccgl(weights_phi, cache)
    g_log_pi += np.sum(c_ik, axis=0)
    _accum_grad_log_qx(c_ik, cache["q_cache"], g_mu, g_log_s, g_off_L=g_off_L)
    g_beta0 += np.sum(g_muy, axis=0)
    g_beta += g_muy.T @ Z
    g_log_sig += np.sum(g_lsig_n, axis=0)


def eval_exact_log_B11(
    pi: np.ndarray,
    mu: np.ndarray,
    log_s: np.ndarray,
    beta0: np.ndarray,
    beta: np.ndarray,
    log_sig: np.ndarray,
    return_grad: bool = False,
):
    """Exact closed-form log B_{1,1}(theta) = log int int p_theta(x, y)^2 dx dy
    for diagonal-covariance CWM with arbitrary K >= 1, and optional analytic gradient."""
    K, p = mu.shape
    s2 = np.exp(2.0 * log_s)  # (K, p)
    sig2 = np.exp(2.0 * log_sig)  # (K,)
    log_pi = np.log(pi)

    S = s2[:, None, :] + s2[None, :, :]  # (K, K, p)
    inv_S = 1.0 / S
    dmu = mu[:, None, :] - mu[None, :, :]  # (K, K, p)
    log_phi_x = -0.5 * (
        p * LOG2PI + np.sum(np.log(S), axis=2) + np.sum((dmu * dmu) * inv_S, axis=2)
    )  # (K, K)

    V = (s2[:, None, :] * s2[None, :, :]) * inv_S  # (K, K, p)
    m = (
        s2[None, :, :] * mu[:, None, :] + s2[:, None, :] * mu[None, :, :]
    ) * inv_S  # (K, K, p)

    db0 = beta0[:, None] - beta0[None, :]  # (K, K)
    db = beta[:, None, :] - beta[None, :, :]  # (K, K, p)
    u = db0 + np.sum(db * m, axis=2)  # (K, K)
    v_y = sig2[:, None] + sig2[None, :] + np.sum((db * db) * V, axis=2)  # (K, K)
    inv_vy = 1.0 / v_y
    log_phi_y = -0.5 * (LOG2PI + np.log(v_y) + (u * u) * inv_vy)

    log_J = log_pi[:, None] + log_pi[None, :] + log_phi_x + log_phi_y
    log_B11 = float(logsumexp(log_J.ravel()))
    if not return_grad:
        return log_B11

    W = np.exp(log_J - log_B11)  # (K, K), symmetric

    g_log_pi = 2.0 * np.sum(W, axis=1)

    g_u = -W * u * inv_vy
    g_vy = 0.5 * W * inv_vy * ((u * u) * inv_vy - 1.0)

    g_beta0 = 2.0 * np.sum(g_u, axis=1)
    g_log_sig = 2.0 * sig2 * (2.0 * np.sum(g_vy, axis=1))
    g_beta = 2.0 * np.sum(g_u[:, :, None] * m + 2.0 * g_vy[:, :, None] * db * V, axis=1)

    g_m = g_u[:, :, None] * db
    g_V = g_vy[:, :, None] * (db * db)

    g_mu_x = -W[:, :, None] * dmu * inv_S
    g_mu_m = g_m * (s2[None, :, :] * inv_S)
    g_mu = 2.0 * np.sum(g_mu_x + g_mu_m, axis=1)

    g_S_x = 0.5 * W[:, :, None] * ((dmu * dmu) * (inv_S * inv_S) - inv_S)
    g_s2_V = g_V * ((s2[None, :, :] * inv_S) ** 2)
    g_s2_m = g_m * (s2[None, :, :] * (-dmu) * (inv_S * inv_S))

    g_s2 = 2.0 * np.sum(g_S_x + g_s2_V + g_s2_m, axis=1)
    g_log_s = 2.0 * s2 * g_s2

    return log_B11, (g_log_pi, g_mu, g_log_s, g_beta0, g_beta, g_log_sig)


def _eval_log_B_cv_and_accum_grad(
    Z_qmc: np.ndarray | None,
    log_q: np.ndarray | None,
    pi: np.ndarray,
    mu: np.ndarray,
    log_s: np.ndarray,
    off_L: np.ndarray | None,
    beta0: np.ndarray,
    beta: np.ndarray,
    log_sig: np.ndarray,
    gamma_x: float,
    gamma_y: float,
    cov_type: str,
    g_log_pi: np.ndarray,
    g_mu: np.ndarray,
    g_log_s: np.ndarray,
    g_off_L: np.ndarray | None,
    g_beta0: np.ndarray,
    g_beta: np.ndarray,
    g_log_sig: np.ndarray,
) -> float:
    """Zero-Variance Control-Variate QMC evaluation of term2 = log(B_hat) / (1 + gamma_x)
    and exact analytic gradient accumulation into (-term2) accumulators.

    Decomposes B_{gamma_x, gamma_y}(theta) = B_S(theta) + R(theta), where
      B_S(theta) = sum_k pi_k^{1+gamma_x} I_{k,gamma_y}^kappa (1+gamma_x)^{-p/2}
                   * (2*pi)^{-p*gamma_x/2} |Sigma_k|^{-gamma_x/2}
    is 100% exact in closed form for full Sigma_k = L_k L_k^T.
    """
    K, p = mu.shape
    kappa = (1.0 + gamma_x) / (1.0 + gamma_y)
    log_pi = np.log(pi)
    log_I = (
        -0.5 * math.log(1.0 + gamma_y) - 0.5 * gamma_y * LOG2PI - gamma_y * log_sig
    )  # (K,)
    log_det_L = np.sum(log_s, axis=1)  # (K,)

    log_BS_k = (
        (1.0 + gamma_x) * log_pi
        + kappa * log_I
        - 0.5 * p * math.log(1.0 + gamma_x)
        - 0.5 * p * gamma_x * LOG2PI
        - gamma_x * log_det_L
    )  # (K,)
    log_BS = float(logsumexp(log_BS_k))
    w_BS = np.exp(log_BS_k - log_BS)  # (K,)

    inv_1pgx = 1.0 / (1.0 + gamma_x)

    # For K == 1, Phi_{gamma_y}(x)^kappa === S(x) identically -> exact closed form!
    if K == 1:
        # d(-term2)/d(log BS) = -1 / (1 + gamma_x)
        g_log_pi -= inv_1pgx * ((1.0 + gamma_x) * w_BS)
        g_log_s -= inv_1pgx * (-gamma_x * w_BS[:, None])
        g_log_sig -= inv_1pgx * (-kappa * gamma_y * w_BS)
        return log_BS * inv_1pgx

    if Z_qmc is None or log_q is None:
        raise ValueError("Z_qmc and log_q are required for K > 1 control-variate QMC.")

    M = Z_qmc.shape[0]
    log_phi_q, cache_q = _eval_log_phi_gy_and_cache(
        Z_qmc,
        pi,
        mu,
        log_s,
        beta0,
        beta,
        log_sig,
        gamma_y=gamma_y,
        off_L=off_L,
        cov_type=cov_type,
    )
    log_pz_q = cache_q["log_pz"]  # (M, K)

    # Baseline S(z_m) = sum_k exp((1+gamma_x)*(log_pi_k + log_pz_q[m,k]) + kappa*log_I_k)
    log_S_mk = (1.0 + gamma_x) * (log_pi[None, :] + log_pz_q) + kappa * log_I[
        None, :
    ]  # (M, K)
    log_S_m = logsumexp(log_S_mk, axis=1)  # (M,)
    P_S_mk = np.exp(log_S_mk - log_S_m[:, None])  # (M, K)

    # Self-normalized multiplicative ratio control variate:
    #   log B_ratio = log B_diag + logsumexp_m(kappa * log Phi_gy(z_m) - log q(z_m))
    #                            - logsumexp_m(log S(z_m) - log q(z_m))
    # Strictly C^infinity, zero positivity floor, deterministic sandwich
    # K^{(kappa - 1)_-} <= B_ratio / B_diag <= K^{gamma_x} for all QMC nodes and q > 0.
    log_num_m = kappa * log_phi_q - log_q  # (M,)
    log_den_m = log_S_m - log_q  # (M,)
    lse_num = float(logsumexp(log_num_m))
    lse_den = float(logsumexp(log_den_m))
    w_num = np.exp(log_num_m - lse_num)  # (M,), sums to 1
    w_den = np.exp(log_den_m - lse_den)  # (M,), sums to 1

    # Accumulate d(-term2) = -(1/(1+gamma_x)) * [d log B_diag + sum_m w_num * kappa * d log Phi - sum_m w_den * d log S]
    g_log_pi -= inv_1pgx * ((1.0 + gamma_x) * w_BS)
    g_log_s -= inv_1pgx * (-gamma_x * w_BS[:, None])
    g_log_sig -= inv_1pgx * (-kappa * gamma_y * w_BS)

    w_phi = -(inv_1pgx * kappa) * w_num  # = -(1 / (1 + gamma_y)) * w_num
    _accum_grad_log_phi_gy(
        Z_qmc,
        w_phi,
        cache_q,
        g_log_pi,
        g_mu,
        g_log_s,
        g_beta0,
        g_beta,
        g_log_sig,
        g_off_L=g_off_L,
    )

    w_S = inv_1pgx * w_den  # positive sign because -(-d lse_den)
    c_S_mk = w_S[:, None] * P_S_mk  # (M, K)
    g_log_pi += (1.0 + gamma_x) * np.sum(c_S_mk, axis=0)
    _accum_grad_log_qx(
        (1.0 + gamma_x) * c_S_mk, cache_q["q_cache"], g_mu, g_log_s, g_off_L=g_off_L
    )
    g_log_sig += (-kappa * gamma_y) * np.sum(c_S_mk, axis=0)

    log_B_hat = log_BS + (lse_num - lse_den)
    return float(log_B_hat * inv_1pgx)


def _eval_kl_barycenter_and_grad(
    pi: np.ndarray,
    mu: np.ndarray,
    log_s: np.ndarray,
    off_L: np.ndarray | None,
    cov_type: str = "full",
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """Exact KL-barycenter penalty P_KL = sum_k pi_k D_KL(q_k || q_bar)
    = 0.5 * (log |Sigma_bar| - sum_k pi_k log |Sigma_k|) and exact analytic gradients.

    Returns (P_kl, g_log_pi, g_mu, g_log_s, g_off_L) where g_log_pi = pi * dP_KL/dpi.
    """
    K, p = mu.shape
    n_off = p * (p - 1) // 2
    g_log_pi = np.zeros(K, dtype=np.float64)
    g_mu = np.zeros((K, p), dtype=np.float64)
    g_log_s = np.zeros((K, p), dtype=np.float64)
    g_off_L = np.zeros((K, n_off), dtype=np.float64) if cov_type == "full" else None

    if K == 1:
        return 0.0, g_log_pi, g_mu, g_log_s, g_off_L

    mu_bar = pi @ mu  # (p,)
    d_mu = mu - mu_bar[None, :]  # (K, p)

    if cov_type == "full":
        L_mats = _build_L_mats(log_s, off_L, cov_type="full")  # (K, p, p)
        Sig_k = np.einsum("kij,klj->kil", L_mats, L_mats)  # (K, p, p)
    else:
        s2 = np.exp(2.0 * log_s)  # (K, p)
        Sig_k = np.zeros((K, p, p), dtype=np.float64)
        idx_d = np.arange(p)
        Sig_k[:, idx_d, idx_d] = s2
        L_mats = None

    M_k = Sig_k + d_mu[:, :, None] * d_mu[:, None, :]  # (K, p, p)
    Sig_bar = np.tensordot(pi, M_k, axes=([0], [0]))  # (p, p)
    Sig_bar = 0.5 * (Sig_bar + Sig_bar.T)
    L_bar = np.linalg.cholesky(Sig_bar)
    log_det_bar = 2.0 * float(np.sum(np.log(np.diag(L_bar))))
    log_det_k = 2.0 * np.sum(log_s, axis=1)  # (K,)
    P_kl = max(0.0, 0.5 * (log_det_bar - float(np.dot(pi, log_det_k))))

    # A = Sig_bar^{-1}
    inv_L_bar = solve_triangular(
        L_bar, np.eye(p, dtype=np.float64), lower=True, check_finite=False
    )
    A = inv_L_bar.T @ inv_L_bar  # (p, p)

    # dP_KL / d mu_k = pi_k * A @ d_mu_k
    g_mu = (pi[:, None]) * (d_mu @ A)

    # dP_KL / d log pi_k = pi_k * 0.5 * (tr(A M_k) - log |Sig_k|)
    tr_AM = np.einsum("ij,kji->k", A, M_k)
    g_log_pi = 0.5 * pi * (tr_AM - log_det_k)

    if cov_type == "full":
        ti, tj = np.tril_indices(p, k=-1) if p > 1 else (None, None)
        for k in range(K):
            AL = A @ L_mats[k]  # (p, p)
            g_log_s[k] = pi[k] * (np.diag(L_mats[k]) * np.diag(AL) - 1.0)
            if p > 1 and g_off_L is not None:
                g_off_L[k] = pi[k] * AL[ti, tj]
    else:
        diag_A = np.diag(A)  # (p,)
        g_log_s = pi[:, None] * (np.exp(2.0 * log_s) * diag_A[None, :] - 1.0)

    return float(P_kl), g_log_pi, g_mu, g_log_s, g_off_L


def _pack_grads(
    K: int,
    p: int,
    covariate_model: str,
    cov_type: str,
    pi: np.ndarray,
    q_soft: np.ndarray,
    pi_min: float,
    g_log_pi: np.ndarray,
    g_mu: np.ndarray,
    g_log_s: np.ndarray,
    g_off_L: np.ndarray | None,
    g_beta0: np.ndarray,
    g_beta: np.ndarray,
    g_log_sig: np.ndarray,
) -> np.ndarray:
    """Map component-level gradients back into the packed 1D parameter vector."""
    if K == 1:
        g_u_pi = np.empty(0, dtype=np.float64)
    else:
        g_pi = g_log_pi / pi
        g_u_pi = ((1.0 - K * pi_min) * q_soft * (g_pi - float(np.dot(q_soft, g_pi))))[
            :-1
        ]

    if covariate_model == "shared":
        g_mu_pack = np.sum(g_mu, axis=0, keepdims=True)
        g_ls_pack = np.sum(g_log_s, axis=0, keepdims=True)
        g_off_pack = (
            np.sum(g_off_L, axis=0, keepdims=True)
            if (cov_type == "full" and g_off_L is not None and g_off_L.shape[1] > 0)
            else None
        )
    else:
        g_mu_pack = g_mu
        g_ls_pack = g_log_s
        g_off_pack = (
            g_off_L
            if (cov_type == "full" and g_off_L is not None and g_off_L.shape[1] > 0)
            else None
        )

    parts = [g_u_pi, g_mu_pack.ravel(), g_ls_pack.ravel()]
    if g_off_pack is not None:
        parts.append(g_off_pack.ravel())
    parts.extend([g_beta0.ravel(), g_beta.ravel(), g_log_sig.ravel()])
    return np.concatenate(parts)


def mixed_norm_objective_and_grad(
    vec: np.ndarray,
    X: np.ndarray,
    y: np.ndarray,
    K: int,
    gamma_x: float,
    covariate_model: str = "component_specific",
    Z_qmc: np.ndarray | None = None,
    log_q: np.ndarray | None = None,
    pi_min: float = 1e-3,
    gamma_y: float = 1.0,
    cov_type: str = "diag",
    use_control_variate: bool = False,
    lam_kl: float = 0.0,
    obs_log_weights: np.ndarray | None = None,
) -> tuple[float, np.ndarray]:
    """Negative Mixed-Norm (gamma_x, gamma_y) CWM objective (with optional KL-barycenter
    shrinkage) and exact analytic gradient.

    Minimizing this function maximizes J_lam(theta) = L_{gamma_x, gamma_y}(theta) - lam_kl * P_KL(theta).
    Defaults (gamma_y=1.0, cov_type='diag', use_control_variate=False, lam_kl=0.0)
    preserve backwards compatibility with diagonal-covariance callers.
    """
    if not (np.isfinite(gamma_x) and gamma_x > 0.0):
        raise ValueError(f"gamma_x must be finite and strictly positive, got {gamma_x}")
    if not (np.isfinite(gamma_y) and gamma_y > 0.0):
        raise ValueError(f"gamma_y must be finite and strictly positive, got {gamma_y}")
    if not (np.all(np.isfinite(X)) and np.all(np.isfinite(y))):
        raise ValueError("X and y must contain only finite values (no NaN or Inf)")
    n, p = X.shape
    if cov_type == "full":
        pi, q_soft, mu, log_s, off_L, beta0, beta, log_sig = unpack_mixed_norm_params(
            vec,
            K=K,
            p=p,
            covariate_model=covariate_model,
            pi_min=pi_min,
            cov_type="full",
        )
    else:
        pi, q_soft, mu, log_s, beta0, beta, log_sig = unpack_mixed_norm_params(
            vec,
            K=K,
            p=p,
            covariate_model=covariate_model,
            pi_min=pi_min,
            cov_type="diag",
        )
        off_L = None

    inv_sig = np.exp(-log_sig)
    kappa = (1.0 + gamma_x) / (1.0 + gamma_y)
    alpha_phi = 1.0 - kappa  # = (gamma_y - gamma_x) / (1 + gamma_y)

    # Forward pass on observed data (X, y)
    log_phi_x, cache_x = _eval_log_phi_gy_and_cache(
        X,
        pi,
        mu,
        log_s,
        beta0,
        beta,
        log_sig,
        gamma_y=gamma_y,
        off_L=off_L,
        cov_type=cov_type,
    )
    log_pz_x = cache_x["log_pz"]  # (n, K)
    mu_y_x = cache_x["mu_y"]  # (n, K)
    r_y = (y[:, None] - mu_y_x) * inv_sig[None, :]  # (n, K)
    log_py_x = -0.5 * LOG2PI - log_sig[None, :] - 0.5 * (r_y * r_y)  # (n, K)

    log_joint = np.log(pi)[None, :] + log_pz_x + log_py_x  # (n, K)
    log_p = logsumexp(log_joint, axis=1)  # (n,)

    # Term 1: (1 / gamma_x) * log( sum_i w_i exp(gamma_y * log_p - alpha_phi * log_phi_x) )
    log_num_terms = gamma_y * log_p - alpha_phi * log_phi_x
    if obs_log_weights is not None:
        log_num_terms = log_num_terms + obs_log_weights
        lse_num = float(logsumexp(log_num_terms))
        term1 = lse_num / gamma_x
    else:
        lse_num = float(logsumexp(log_num_terms))
        term1 = (lse_num - math.log(n)) / gamma_x
    a_i = np.exp(log_num_terms - lse_num)  # (n,), sums to 1

    # Allocate gradient accumulators (for MAXIMIZING J = term1 - term2 - lam_kl * P_KL)
    n_off = p * (p - 1) // 2
    g_log_pi = np.zeros(K, dtype=np.float64)
    g_mu = np.zeros((K, p), dtype=np.float64)
    g_log_s = np.zeros((K, p), dtype=np.float64)
    g_off_L = np.zeros((K, n_off), dtype=np.float64) if cov_type == "full" else None
    g_beta0 = np.zeros(K, dtype=np.float64)
    g_beta = np.zeros((K, p), dtype=np.float64)
    g_log_sig = np.zeros(K, dtype=np.float64)

    # Gradient from Term 1 -> gamma_y * log_p
    w_p = (gamma_y / gamma_x) * a_i  # (n,)
    tau = np.exp(log_joint - log_p[:, None])  # (n, K)
    c_ik = w_p[:, None] * tau  # (n, K)

    g_log_pi += np.sum(c_ik, axis=0)
    _accum_grad_log_qx(c_ik, cache_x["q_cache"], g_mu, g_log_s, g_off_L=g_off_L)
    c_ry = c_ik * (r_y * inv_sig[None, :])
    g_beta0 += np.sum(c_ry, axis=0)
    g_beta += c_ry.T @ X
    g_log_sig += np.sum(c_ik * (r_y * r_y - 1.0), axis=0)

    # Gradient from Term 1 -> -alpha_phi * log_phi_x
    if abs(alpha_phi) > 0.0:
        w_phi_x = -(alpha_phi / gamma_x) * a_i
        _accum_grad_log_phi_gy(
            X,
            w_phi_x,
            cache_x,
            g_log_pi,
            g_mu,
            g_log_s,
            g_beta0,
            g_beta,
            g_log_sig,
            g_off_L=g_off_L,
        )

    # Term 2 & its gradient
    use_exact_iso = (
        (cov_type == "diag")
        and (abs(gamma_x - 1.0) < 1e-12)
        and (abs(gamma_y - 1.0) < 1e-12)
    )
    if use_exact_iso:
        log_B11, grads_B = eval_exact_log_B11(
            pi, mu, log_s, beta0, beta, log_sig, return_grad=True
        )
        term2 = 0.5 * log_B11
        gb_lpi, gb_mu, gb_ls, gb_b0, gb_b, gb_lsig = grads_B
        g_log_pi -= 0.5 * gb_lpi
        g_mu -= 0.5 * gb_mu
        g_log_s -= 0.5 * gb_ls
        g_beta0 -= 0.5 * gb_b0
        g_beta -= 0.5 * gb_b
        g_log_sig -= 0.5 * gb_lsig
    elif use_control_variate:
        term2 = _eval_log_B_cv_and_accum_grad(
            Z_qmc,
            log_q,
            pi,
            mu,
            log_s,
            off_L,
            beta0,
            beta,
            log_sig,
            gamma_x=gamma_x,
            gamma_y=gamma_y,
            cov_type=cov_type,
            g_log_pi=g_log_pi,
            g_mu=g_mu,
            g_log_s=g_log_s,
            g_off_L=g_off_L,
            g_beta0=g_beta0,
            g_beta=g_beta,
            g_log_sig=g_log_sig,
        )
    else:
        if Z_qmc is None or log_q is None:
            raise ValueError(
                "Z_qmc and log_q are required when not using exact B_{1,1}."
            )
        M = Z_qmc.shape[0]
        log_phi_q, cache_q = _eval_log_phi_gy_and_cache(
            Z_qmc,
            pi,
            mu,
            log_s,
            beta0,
            beta,
            log_sig,
            gamma_y=gamma_y,
            off_L=off_L,
            cov_type=cov_type,
        )
        log_den_terms = kappa * log_phi_q - log_q
        lse_den = float(logsumexp(log_den_terms))
        term2 = (lse_den - math.log(M)) / (1.0 + gamma_x)
        b_m = np.exp(log_den_terms - lse_den)
        # d(-term2)/d(log_phi_q) = -(kappa / (1 + gamma_x)) * b_m = -(1 / (1 + gamma_y)) * b_m
        _accum_grad_log_phi_gy(
            Z_qmc,
            -(1.0 / (1.0 + gamma_y)) * b_m,
            cache_q,
            g_log_pi,
            g_mu,
            g_log_s,
            g_beta0,
            g_beta,
            g_log_sig,
            g_off_L=g_off_L,
        )

    # Optional KL-barycenter gating shrinkage penalty (only active for component_specific with K > 1)
    pen_val = 0.0
    if lam_kl > 0.0 and covariate_model == "component_specific" and K > 1:
        P_kl, gp_lpi, gp_mu, gp_ls, gp_off = _eval_kl_barycenter_and_grad(
            pi, mu, log_s, off_L, cov_type=cov_type
        )
        pen_val = float(lam_kl) * P_kl
        g_log_pi -= float(lam_kl) * gp_lpi
        g_mu -= float(lam_kl) * gp_mu
        g_log_s -= float(lam_kl) * gp_ls
        if cov_type == "full" and g_off_L is not None and gp_off is not None:
            g_off_L -= float(lam_kl) * gp_off

    grad_L = _pack_grads(
        K,
        p,
        covariate_model,
        cov_type,
        pi,
        q_soft,
        pi_min,
        g_log_pi,
        g_mu,
        g_log_s,
        g_off_L,
        g_beta0,
        g_beta,
        g_log_sig,
    )
    L_val = term1 - term2 - pen_val
    return float(-L_val), (-grad_L).astype(np.float64)


def _mixed_norm_per_obs_scores(
    vec: np.ndarray,
    X: np.ndarray,
    y: np.ndarray,
    K: int,
    gamma_x: float,
    gamma_y: float = 0.5,
    covariate_model: str = "component_specific",
    cov_type: str = "full",
    Z_qmc: np.ndarray | None = None,
    log_q: np.ndarray | None = None,
    use_control_variate: bool = True,
    pi_min: float = 1e-3,
) -> np.ndarray:
    """Compute (n, d_theta) matrix of per-observation estimating-equation scores s_i(theta)
    such that mean_i s_i(theta) == grad_theta L_{gamma_x, gamma_y}(theta) identically."""
    n, p = X.shape
    d_th = len(vec)
    if cov_type == "full":
        pi, q_soft, mu, log_s, off_L, beta0, beta, log_sig = unpack_mixed_norm_params(
            vec,
            K=K,
            p=p,
            covariate_model=covariate_model,
            pi_min=pi_min,
            cov_type="full",
        )
    else:
        pi, q_soft, mu, log_s, beta0, beta, log_sig = unpack_mixed_norm_params(
            vec,
            K=K,
            p=p,
            covariate_model=covariate_model,
            pi_min=pi_min,
            cov_type="diag",
        )
        off_L = None

    inv_sig = np.exp(-log_sig)
    kappa = (1.0 + gamma_x) / (1.0 + gamma_y)
    alpha_phi = 1.0 - kappa

    log_phi_x, cache_x = _eval_log_phi_gy_and_cache(
        X,
        pi,
        mu,
        log_s,
        beta0,
        beta,
        log_sig,
        gamma_y=gamma_y,
        off_L=off_L,
        cov_type=cov_type,
    )
    log_pz_x = cache_x["log_pz"]
    mu_y_x = cache_x["mu_y"]
    r_y = (y[:, None] - mu_y_x) * inv_sig[None, :]
    log_py_x = -0.5 * LOG2PI - log_sig[None, :] - 0.5 * (r_y * r_y)
    log_joint = np.log(pi)[None, :] + log_pz_x + log_py_x
    log_p = logsumexp(log_joint, axis=1)

    log_num_terms = gamma_y * log_p - alpha_phi * log_phi_x
    lse_num = float(logsumexp(log_num_terms))
    a_i = np.exp(log_num_terms - lse_num)  # (n,)
    tau = np.exp(log_joint - log_p[:, None])  # (n, K)

    # Term 2 constant gradient across observations (subtracted from each s_i)
    n_off = p * (p - 1) // 2
    g2_lpi = np.zeros(K, dtype=np.float64)
    g2_mu = np.zeros((K, p), dtype=np.float64)
    g2_ls = np.zeros((K, p), dtype=np.float64)
    g2_off = np.zeros((K, n_off), dtype=np.float64) if cov_type == "full" else None
    g2_b0 = np.zeros(K, dtype=np.float64)
    g2_b = np.zeros((K, p), dtype=np.float64)
    g2_lsig = np.zeros(K, dtype=np.float64)

    use_exact_iso = (
        (cov_type == "diag")
        and (abs(gamma_x - 1.0) < 1e-12)
        and (abs(gamma_y - 1.0) < 1e-12)
    )
    if use_exact_iso:
        _, grads_B = eval_exact_log_B11(
            pi, mu, log_s, beta0, beta, log_sig, return_grad=True
        )
        g2_lpi -= 0.5 * grads_B[0]
        g2_mu -= 0.5 * grads_B[1]
        g2_ls -= 0.5 * grads_B[2]
        g2_b0 -= 0.5 * grads_B[3]
        g2_b -= 0.5 * grads_B[4]
        g2_lsig -= 0.5 * grads_B[5]
    elif use_control_variate:
        _eval_log_B_cv_and_accum_grad(
            Z_qmc,
            log_q,
            pi,
            mu,
            log_s,
            off_L,
            beta0,
            beta,
            log_sig,
            gamma_x=gamma_x,
            gamma_y=gamma_y,
            cov_type=cov_type,
            g_log_pi=g2_lpi,
            g_mu=g2_mu,
            g_log_s=g2_ls,
            g_off_L=g2_off,
            g_beta0=g2_b0,
            g_beta=g2_b,
            g_log_sig=g2_lsig,
        )
    else:
        assert Z_qmc is not None and log_q is not None
        log_phi_q, cache_q = _eval_log_phi_gy_and_cache(
            Z_qmc,
            pi,
            mu,
            log_s,
            beta0,
            beta,
            log_sig,
            gamma_y=gamma_y,
            off_L=off_L,
            cov_type=cov_type,
        )
        log_den_terms = kappa * log_phi_q - log_q
        lse_den = float(logsumexp(log_den_terms))
        b_m = np.exp(log_den_terms - lse_den)
        _accum_grad_log_phi_gy(
            Z_qmc,
            -(1.0 / (1.0 + gamma_y)) * b_m,
            cache_q,
            g2_lpi,
            g2_mu,
            g2_ls,
            g2_b0,
            g2_b,
            g2_lsig,
            g_off_L=g2_off,
        )

    grad_term2_neg = _pack_grads(
        K,
        p,
        covariate_model,
        cov_type,
        pi,
        q_soft,
        pi_min,
        g2_lpi,
        g2_mu,
        g2_ls,
        g2_off,
        g2_b0,
        g2_b,
        g2_lsig,
    )

    # Per-observation Term 1 gradients: (n * a_i / gamma_x) * (gamma_y * grad log p_i - alpha_phi * grad log Phi_i)
    w_p_i = (n * gamma_y / gamma_x) * a_i  # (n,)
    w_phi_i = -(n * alpha_phi / gamma_x) * a_i  # (n,)

    # Precompute per-observation weights on log w_{i,k}, mu_y_{i,k}, log_sig_k from log_phi_x
    if abs(alpha_phi) > 0.0:
        if cache_x.get("exact_phi1", True):
            P_phi = np.exp(cache_x["T"] - cache_x["log_phi1"][:, None, None])
            c_phi_ik = w_phi_i[:, None] * (2.0 * np.sum(P_phi, axis=2))
            dy_x = cache_x["dy"]
            inv_v_x = cache_x["inv_v"]
            sig2_x = cache_x["sig2"]
            g_muy_phi = (
                -2.0
                * w_phi_i[:, None]
                * np.sum(P_phi * dy_x * inv_v_x[None, :, :], axis=2)
            )
            quad_v_x = (dy_x * dy_x) * inv_v_x[None, :, :] - 1.0
            g_lsig_phi = (
                2.0
                * sig2_x[None, :]
                * w_phi_i[:, None]
                * np.sum(P_phi * inv_v_x[None, :, :] * quad_v_x, axis=2)
            )
        else:
            c_phi_ik, g_muy_phi, g_lsig_phi = _per_obs_grad_log_phi_gy_ccgl(
                w_phi_i, cache_x
            )
    else:
        c_phi_ik = np.zeros((n, K), dtype=np.float64)
        g_muy_phi = np.zeros((n, K), dtype=np.float64)
        g_lsig_phi = np.zeros((n, K), dtype=np.float64)

    c_tot_ik = w_p_i[:, None] * tau + c_phi_ik  # (n, K)
    g_lpi_i = c_tot_ik  # (n, K)
    g_muy_i = (w_p_i[:, None] * tau) * (r_y * inv_sig[None, :]) + g_muy_phi  # (n, K)
    g_b0_i = g_muy_i  # (n, K)
    g_b_i = g_muy_i[:, :, None] * X[:, None, :]  # (n, K, p)
    g_lsig_i = (w_p_i[:, None] * tau) * (r_y * r_y - 1.0) + g_lsig_phi  # (n, K)

    # Per-observation covariate gradients (g_mu_i, g_ls_i, g_off_i)
    u_z = cache_x["q_cache"]["u_z"]  # (n, K, p)
    if cov_type == "diag":
        inv_s = cache_x["q_cache"]["inv_s"]
        g_mu_i = c_tot_ik[:, :, None] * u_z * inv_s[None, :, :]  # (n, K, p)
        g_ls_i = c_tot_ik[:, :, None] * (u_z * u_z - 1.0)  # (n, K, p)
        g_off_i = None
    else:
        L_mats = cache_x["q_cache"]["L_mats"]  # (K, p, p)
        g_mu_i = np.empty((n, K, p), dtype=np.float64)
        g_ls_i = np.empty((n, K, p), dtype=np.float64)
        g_off_i = np.empty((n, K, n_off), dtype=np.float64)
        ti, tj = np.tril_indices(p, k=-1) if p > 1 else (None, None)
        for k in range(K):
            Lk = L_mats[k]
            uk = u_z[:, k, :]  # (n, p)
            # v_i = L_k^{-T} u_i  -> (n, p)
            vk = solve_triangular(Lk, uk.T, lower=True, trans="T", check_finite=False).T
            ck = c_tot_ik[:, k]  # (n,)
            g_mu_i[:, k, :] = ck[:, None] * vk
            # G_{L_k, i} = c_{ik} * (v_i u_i^T - L_k^{-T})
            inv_Lt = solve_triangular(
                Lk,
                np.eye(p, dtype=np.float64),
                lower=True,
                trans="T",
                check_finite=False,
            )
            # Diagonal: L_{k,jj} * (v_{ij} u_{ij} - 1/L_{k,jj}) = L_{k,jj} v_{ij} u_{ij} - 1
            g_ls_i[:, k, :] = ck[:, None] * (np.diag(Lk)[None, :] * vk * uk - 1.0)
            if p > 1:
                # Off-diagonal (i > j): inv_Lt[i, j] == 0 since inv_Lt is upper-triangular!
                g_off_i[:, k, :] = ck[:, None] * (vk[:, ti] * uk[:, tj])

    # Assemble (n, d_th) matrix
    if K == 1:
        s_upi = np.empty((n, 0), dtype=np.float64)
    else:
        g_pi_i = g_lpi_i / pi[None, :]
        dot_i = np.sum(g_pi_i * q_soft[None, :], axis=1, keepdims=True)
        s_upi = ((1.0 - K * pi_min) * q_soft[None, :] * (g_pi_i - dot_i))[:, :-1]

    if covariate_model == "shared":
        s_mu = np.sum(g_mu_i, axis=1)  # (n, p)
        s_ls = np.sum(g_ls_i, axis=1)  # (n, p)
        s_off = np.sum(g_off_i, axis=1) if (cov_type == "full" and n_off > 0) else None
    else:
        s_mu = g_mu_i.reshape(n, K * p)
        s_ls = g_ls_i.reshape(n, K * p)
        s_off = (
            g_off_i.reshape(n, K * n_off)
            if (cov_type == "full" and n_off > 0)
            else None
        )

    parts = [s_upi, s_mu, s_ls]
    if s_off is not None:
        parts.append(s_off)
    parts.extend([g_b0_i, g_b_i.reshape(n, K * p), g_lsig_i])
    S_term1 = np.hstack(parts)
    return S_term1 + grad_term2_neg[None, :]


# =============================================================================
# 3. Multi-Start Fitting & Prediction for Mixed-Norm CWM
# =============================================================================
def _robust_x_standardize(
    Z: np.ndarray, subset_idx: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Coordinatewise robust median/MAD standardization with std fallback."""
    Z_ref = Z if subset_idx is None else Z[subset_idx]
    med = np.median(Z_ref, axis=0)
    mad_raw = 1.4826 * np.median(np.abs(Z_ref - med), axis=0)
    std_raw = np.std(Z_ref, axis=0)
    scale = np.where(mad_raw > 1e-12, mad_raw, np.where(std_raw > 1e-12, std_raw, 1.0))
    scale = np.maximum(scale, 1e-12)
    Z_std = (Z - med[None, :]) / scale[None, :]
    return Z_std, med, scale


def _fit_chol_subset(
    X_sub: np.ndarray,
    x_mad: np.ndarray,
    ls_lo: float,
    ls_hi: float,
    off_bound: float = 5.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute regularized lower-triangular Cholesky (log_diag_L, off_L) on subset X_sub."""
    n_sub, p = X_sub.shape
    sc_k = np.maximum(np.std(X_sub, axis=0), 0.25 * x_mad)
    n_off = p * (p - 1) // 2
    if p == 1 or n_sub <= p + 2:
        ls_k = np.clip(np.log(sc_k), ls_lo + 1e-2, ls_hi - 1e-2)
        return ls_k, np.zeros(n_off, dtype=np.float64)

    C_emp = np.cov(X_sub, rowvar=False)
    if C_emp.ndim == 0:
        C_emp = np.array([[float(C_emp)]])
    C_diag = np.diag(sc_k * sc_k)
    C_reg = 0.85 * C_emp + 0.15 * C_diag
    C_reg = 0.5 * (C_reg + C_reg.T)
    eig_lo = math.exp(2.0 * (ls_lo + 0.05))
    eig_hi = math.exp(2.0 * (ls_hi - 0.05))
    vals, vecs = np.linalg.eigh(C_reg)
    vals = np.clip(vals, eig_lo, eig_hi)
    C_spd = (vecs * vals[None, :]) @ vecs.T
    L = np.linalg.cholesky(C_spd)
    log_diag = np.clip(np.log(np.diag(L)), ls_lo + 1e-2, ls_hi - 1e-2)
    ti, tj = np.tril_indices(p, k=-1)
    off = np.clip(L[ti, tj], -off_bound + 1e-2, off_bound - 1e-2)
    return log_diag, off


def _generate_cwm_starts(
    X: np.ndarray,
    y: np.ndarray,
    K: int,
    covariate_model: str,
    n_init: int,
    seed: int,
    log_s_bounds: tuple[float, float],
    log_sig_bounds: tuple[float, float],
    cov_type: str = "diag",
    off_bound: float = 5.0,
):
    """Deterministic multi-start initialization covering clean and contaminated regimes."""
    n, p = X.shape
    rng = np.random.default_rng(seed)
    x_med = np.median(X, axis=0)
    x_mad_raw = np.median(np.abs(X - x_med), axis=0) * 1.4826
    x_mad = np.where(x_mad_raw > 1e-12, x_mad_raw, np.maximum(np.std(X, axis=0), 1e-6))
    y_med = float(np.median(y))
    y_mad_raw = float(np.median(np.abs(y - y_med)) * 1.4826)
    if y_mad_raw > 1e-12:
        y_mad = y_mad_raw
    else:
        y_iqr = float((np.percentile(y, 75.0) - np.percentile(y, 25.0)) / 1.3489795)
        if y_iqr > 1e-12:
            y_mad = y_iqr
        else:
            y_q80 = float((np.percentile(y, 90.0) - np.percentile(y, 10.0)) / 2.5631031)
            y_mad = y_q80 if y_q80 > 1e-12 else max(float(np.std(y)), 1e-6)
    X_des = np.column_stack([np.ones(n, dtype=np.float64), X])

    ls_lo, ls_hi = log_s_bounds
    lsig_lo, lsig_hi = log_sig_bounds
    n_off = p * (p - 1) // 2

    if n >= max(K + 2, 10):
        rad_x = np.sqrt(np.mean(((X - x_med) / x_mad) ** 2, axis=1))
        rad_y = np.abs(y - y_med) / y_mad
        joint_inlier = (rad_x <= 4.5) & (rad_y <= 12.0)
        min_core = min(n, max(K + 2, p + 3, 10))
        n_inlier = int(np.sum(joint_inlier))
        if n_inlier >= min_core:
            core_mask = joint_inlier
            inlier_idx = np.where(joint_inlier)[0]
            order_inlier = inlier_idx[np.argsort(rad_x[inlier_idx])]
            n_strict = max(min_core, min(n_inlier, int(math.floor(0.90 * n))))
            strict_core_idx = order_inlier[:n_strict]
        else:
            rad_joint = np.maximum(rad_x / 4.5, rad_y / 12.0)
            order_rad = np.argsort(rad_joint)
            n_core = max(min_core, int(math.floor(0.90 * n)))
            core_mask = np.zeros(n, dtype=bool)
            core_mask[order_rad[:n_core]] = True
            strict_core_idx = order_rad[:n_core]

        # Strict covariate-only core: inner 88% by rad_x (excludes <=10% bad leverage at +6.5 MAD)
        order_x_all = np.argsort(rad_x)
        n_strict_x = max(min_core, int(math.floor(0.88 * n)))
        x_core_mask = np.zeros(n, dtype=bool)
        x_core_mask[order_x_all[:n_strict_x]] = True

        # Tight MAD-trimmed y-core intersected with strict X-core (excludes both +6.5 BL and +8 VO)
        y_trim_inlier = x_core_mask & (rad_y <= 4.5)
        if int(np.sum(y_trim_inlier)) >= min_core:
            y_trim_mask = y_trim_inlier
        else:
            rad_yt = np.maximum(
                rad_x / max(float(np.quantile(rad_x, 0.88)), 1e-6), rad_y / 4.5
            )
            order_yt = np.argsort(rad_yt)
            n_yt = max(min_core, int(math.floor(0.80 * n)))
            y_trim_mask = np.zeros(n, dtype=bool)
            y_trim_mask[order_yt[:n_yt]] = True
    else:
        core_mask = np.ones(n, dtype=bool)
        strict_core_idx = np.arange(n)
        y_trim_mask = np.ones(n, dtype=bool)
        x_core_mask = np.ones(n, dtype=bool)

    core_idx = np.where(core_mask)[0]
    y_trim_idx = np.where(y_trim_mask)[0]
    x_core_idx = np.where(x_core_mask)[0]
    X_core = X[core_idx]
    mu_lo = np.percentile(X_core, 1.0, axis=0)
    mu_hi = np.percentile(X_core, 99.0, axis=0)

    def _fit_subset(mask: np.ndarray, use_y_trim: bool = False):
        x_mask_ref = x_core_mask if use_y_trim else core_mask
        y_mask_ref = y_trim_mask if use_y_trim else core_mask
        fallback_x = x_core_idx if use_y_trim else core_idx
        fallback_y = y_trim_idx if use_y_trim else core_idx

        mk_x = mask & x_mask_ref
        if int(np.sum(mk_x)) < p + 2:
            sz = min(len(fallback_x), max(p + 3, 8))
            idx_x = rng.choice(fallback_x, size=sz, replace=False)
        else:
            idx_x = np.where(mk_x)[0]

        mk_y = mask & y_mask_ref
        if int(np.sum(mk_y)) < p + 2:
            sz = min(len(fallback_y), max(p + 3, 8))
            idx_y = rng.choice(fallback_y, size=sz, replace=False)
        else:
            idx_y = np.where(mk_y)[0]

        X_sub = X[idx_x]
        mu_k = np.clip(np.mean(X_sub, axis=0), mu_lo, mu_hi)
        if cov_type == "full":
            ls_k, off_k = _fit_chol_subset(
                X_sub, x_mad, ls_lo, ls_hi, off_bound=off_bound
            )
        else:
            sc_k = np.maximum(np.std(X_sub, axis=0), 0.25 * x_mad)
            ls_k = np.clip(np.log(sc_k), ls_lo + 1e-2, ls_hi - 1e-2)
            off_k = np.zeros(n_off, dtype=np.float64)

        Xd_sub = X_des[idx_y]
        y_sub = y[idx_y]
        reg = 1e-3 * np.eye(p + 1)
        reg[0, 0] = 1e-6
        coef = np.linalg.solve(Xd_sub.T @ Xd_sub + reg, Xd_sub.T @ y_sub)
        resid = y_sub - Xd_sub @ coef
        if use_y_trim and len(resid) >= p + 4:
            r_med = float(np.median(resid))
            r_mad = float(1.4826 * np.median(np.abs(resid - r_med)))
            if r_mad > 1e-12:
                keep = np.abs(resid - r_med) <= 3.5 * r_mad
                if int(np.sum(keep)) >= p + 2:
                    Xd_k = Xd_sub[keep]
                    y_k = y_sub[keep]
                    coef = np.linalg.solve(Xd_k.T @ Xd_k + reg, Xd_k.T @ y_k)
                    resid = y_k - Xd_k @ coef
        sig_k = max(float(np.std(resid)), 0.15 * y_mad, 1e-6)
        lsig_k = float(np.clip(math.log(sig_k), lsig_lo + 1e-2, lsig_hi - 1e-2))
        return mu_k, ls_k, off_k, float(coef[0]), coef[1:], lsig_k

    if K == 1:
        mu0, ls0, off0, b0, b, lsig = _fit_subset(y_trim_mask, use_y_trim=True)
        if cov_type == "full":
            return [
                (
                    np.array([1.0]),
                    mu0[None, :],
                    ls0[None, :],
                    off0[None, :],
                    np.array([b0]),
                    b[None, :],
                    np.array([lsig]),
                )
            ]
        return [
            (
                np.array([1.0]),
                mu0[None, :],
                ls0[None, :],
                np.array([b0]),
                b[None, :],
                np.array([lsig]),
            )
        ]

    feat_x = (X - x_med) / x_mad
    feat = np.column_stack([feat_x, (y - y_med) / y_mad])
    starts = []

    if cov_type == "full" and covariate_model == "shared":
        ls_w1_core, off_w1_core = _fit_chol_subset(
            X_core, x_mad, ls_lo, ls_hi, off_bound=off_bound
        )
    else:
        ls_w1_core, off_w1_core = None, None

    def _from_labels(
        labels: np.ndarray, chosen_clusters: list[int], use_y_trim: bool = False
    ):
        mus = np.empty((K, p), dtype=np.float64)
        lss = np.empty((K, p), dtype=np.float64)
        offs = np.empty((K, n_off), dtype=np.float64)
        b0s = np.empty(K, dtype=np.float64)
        bs = np.empty((K, p), dtype=np.float64)
        lsigs = np.empty(K, dtype=np.float64)
        counts = np.empty(K, dtype=np.float64)
        ref_mask = x_core_mask if use_y_trim else core_mask
        for k, cid in enumerate(chosen_clusters):
            mk = (labels == cid) & ref_mask
            counts[k] = max(float(np.sum(mk)), 1.0)
            mus[k], lss[k], offs[k], b0s[k], bs[k], lsigs[k] = _fit_subset(
                mk, use_y_trim=use_y_trim
            )
        pi = np.clip(counts / np.sum(counts), 0.03, 0.97)
        pi /= np.sum(pi)
        if covariate_model == "shared":
            mus = np.broadcast_to(np.clip(x_med, mu_lo, mu_hi)[None, :], (K, p)).copy()
            if cov_type == "full":
                lss = np.broadcast_to(ls_w1_core[None, :], (K, p)).copy()
                offs = np.broadcast_to(off_w1_core[None, :], (K, n_off)).copy()
            else:
                lss = np.broadcast_to(
                    np.clip(np.log(x_mad), ls_lo + 1e-2, ls_hi - 1e-2)[None, :], (K, p)
                ).copy()
        if cov_type == "full":
            return (pi, mus, lss, offs, b0s, bs, lsigs)
        return (pi, mus, lss, b0s, bs, lsigs)

    # Start 0: Covariate-only (X-only) KMeans on strict 88% X-core + MAD-trimmed regression (component_specific)
    #          or KMeans on strict 90% radial core (shared, preserves heavy-y regimes like Insurance+BL)
    if covariate_model == "component_specific" and len(x_core_idx) >= K:
        km_x = KMeans(
            n_clusters=K, n_init=5, random_state=int(rng.integers(0, 10**6))
        ).fit(feat_x[x_core_idx])
        lbl_x = np.full(n, -1, dtype=int)
        lbl_x[x_core_idx] = km_x.labels_
        starts.append(_from_labels(lbl_x, list(range(K)), use_y_trim=True))
    elif len(strict_core_idx) >= K:
        km_sc = KMeans(
            n_clusters=K, n_init=5, random_state=int(rng.integers(0, 10**6))
        ).fit(feat[strict_core_idx])
        lbl_sc = np.full(n, -1, dtype=int)
        lbl_sc[strict_core_idx] = km_sc.labels_
        starts.append(_from_labels(lbl_sc, list(range(K)), use_y_trim=False))

    # Start 1: Strict y-trimmed joint KMeans (excludes both <=10% BL and +8 MAD VO)
    if len(y_trim_idx) >= K and len(starts) < n_init:
        km_yt = KMeans(
            n_clusters=K, n_init=5, random_state=int(rng.integers(0, 10**6))
        ).fit(feat[y_trim_idx])
        lbl_yt = np.full(n, -1, dtype=int)
        lbl_yt[y_trim_idx] = km_yt.labels_
        starts.append(_from_labels(lbl_yt, list(range(K)), use_y_trim=True))

    # Start 2: Standard KMeans(K) on radially trimmed core [X, y] (component_specific, preserves rare 8% minority regimes)
    #          or MAD-trimmed residual-quantile slice (shared)
    if len(starts) < n_init:
        if covariate_model == "component_specific" and len(core_idx) >= K:
            km = KMeans(
                n_clusters=K, n_init=5, random_state=int(rng.integers(0, 10**6))
            ).fit(feat[core_idx])
            lbl0 = np.full(n, -1, dtype=int)
            lbl0[core_idx] = km.labels_
            starts.append(_from_labels(lbl0, list(range(K)), use_y_trim=False))
        else:
            idx_res = y_trim_idx if len(y_trim_idx) >= p + 2 else strict_core_idx
            Xd_core = X_des[idx_res]
            y_core = y[idx_res]
            reg = 1e-3 * np.eye(p + 1)
            reg[0, 0] = 1e-6
            b_ols = np.linalg.solve(Xd_core.T @ Xd_core + reg, Xd_core.T @ y_core)
            res_core = y_core - Xd_core @ b_ols
            qs = np.quantile(res_core, np.linspace(0.0, 1.0, K + 1))
            lbl = np.full(n, -1, dtype=int)
            lbl_c = np.zeros(len(idx_res), dtype=int)
            for k in range(K):
                lbl_c[(res_core >= qs[k]) & (res_core <= qs[k + 1])] = k
            lbl[idx_res] = lbl_c
            starts.append(_from_labels(lbl, list(range(K)), use_y_trim=True))

    # Start 3: KMeans(K) on strict 90% coordinatewise-MAD radial core (component_specific) or core [X, y] (shared)
    if len(starts) < n_init:
        idx_s3 = (
            strict_core_idx if covariate_model == "component_specific" else core_idx
        )
        if len(idx_s3) >= K:
            km1 = KMeans(
                n_clusters=K, n_init=5, random_state=int(rng.integers(0, 10**6))
            ).fit(feat[idx_s3])
            lbl_s3 = np.full(n, -1, dtype=int)
            lbl_s3[idx_s3] = km1.labels_
            starts.append(_from_labels(lbl_s3, list(range(K)), use_y_trim=False))

    # Start 4: Residual-quantile slice from MAD-trimmed core OLS (component_specific) or strict_core OLS (shared)
    if len(starts) < n_init:
        idx_res = (
            y_trim_idx
            if (covariate_model == "component_specific" and len(y_trim_idx) >= p + 2)
            else strict_core_idx
        )
        Xd_core = X_des[idx_res]
        y_core = y[idx_res]
        reg = 1e-3 * np.eye(p + 1)
        reg[0, 0] = 1e-6
        b_ols = np.linalg.solve(Xd_core.T @ Xd_core + reg, Xd_core.T @ y_core)
        res_core = y_core - Xd_core @ b_ols
        qs = np.quantile(res_core, np.linspace(0.0, 1.0, K + 1))
        lbl = np.full(n, -1, dtype=int)
        lbl_c = np.zeros(len(idx_res), dtype=int)
        for k in range(K):
            lbl_c[(res_core >= qs[k]) & (res_core <= qs[k + 1])] = k
        lbl[idx_res] = lbl_c
        starts.append(
            _from_labels(
                lbl,
                list(range(K)),
                use_y_trim=(covariate_model == "component_specific"),
            )
        )

    while len(starts) < n_init:
        if len(core_idx) >= K + 1 and len(starts) == 5 and K == 2:
            km2 = KMeans(
                n_clusters=3, n_init=5, random_state=int(rng.integers(0, 10**6))
            ).fit(feat[core_idx])
            lbl2 = np.full(n, -1, dtype=int)
            lbl2[core_idx] = km2.labels_
            sizes = [int(np.sum(km2.labels_ == c)) for c in range(3)]
            order = list(np.argsort(sizes)[::-1])
            starts.append(_from_labels(lbl2, [order[0], order[2]], use_y_trim=False))
        else:
            lbl = np.full(n, -1, dtype=int)
            lbl[y_trim_idx] = rng.integers(0, K, size=len(y_trim_idx))
            starts.append(_from_labels(lbl, list(range(K)), use_y_trim=True))

    return starts[:n_init]


def _resolve_exponents_and_cv(
    p: int,
    gamma_0: float | None,
    gamma_x: float | None,
    gamma_y: float | None,
    use_control_variate: bool | None,
) -> tuple[float, float, bool]:
    """Resolve (gamma_x, gamma_y, use_control_variate) using Pareto-optimal defaults
    while preserving backwards compatibility with legacy gamma_0 and isotropic callers."""
    if gamma_0 is not None:
        # Legacy call pattern: gamma_0 explicitly specified
        gx = float(min(float(gamma_0) / p, 1.0)) if gamma_x is None else float(gamma_x)
        gy = 1.0 if gamma_y is None else float(gamma_y)
        use_cv = False if use_control_variate is None else bool(use_control_variate)
    elif gamma_x is not None and abs(float(gamma_x) - 1.0) < 1e-12 and gamma_y is None:
        # Isotropic gamma=1 call pattern
        gx = 1.0
        gy = 1.0
        use_cv = False if use_control_variate is None else bool(use_control_variate)
    else:
        # Pareto-optimal defaults: gamma_x* = 1/(p+1), gamma_y* = 0.5, CV-QMC enabled
        gx = pareto_optimal_gamma_x(p) if gamma_x is None else float(gamma_x)
        gy = pareto_optimal_gamma_y() if gamma_y is None else float(gamma_y)
        use_cv = True if use_control_variate is None else bool(use_control_variate)

    if not (0.0 < gx <= 1.0 + 1e-12):
        raise ValueError(f"gamma_x must be in (0, 1], got {gx}.")
    if not (0.0 < gy <= 1.0 + 1e-12):
        raise ValueError(f"gamma_y must be in (0, 1], got {gy}.")
    return min(gx, 1.0), min(gy, 1.0), use_cv


def fit_mixed_norm_cwm(
    X: np.ndarray,
    y: np.ndarray,
    K: int = 2,
    gamma_0: float | None = None,
    gamma_x: float | None = None,
    gamma_y: float | None = None,
    covariate_model: str = "component_specific",
    cov_type: str = "diag",
    use_control_variate: bool | None = None,
    lam_kl: float = 0.0,
    n_init: int = 5,
    M_per_comp: int = 512,
    maxiter: int = 120,
    seed: int = 0,
    verified_legit_idx: np.ndarray | list[int] | None = None,
    verified_legit_boost: float = 2.0,
    _shared_qmc: tuple[np.ndarray, np.ndarray] | None = None,
    _extra_starts: list[tuple[Any, ...]] | None = None,
    _obs_log_weights: np.ndarray | None = None,
    pi_min_override: float | None = None,
    log_s_bounds_override: tuple[float, float] | None = None,
    log_sig_bounds_override: tuple[float, float] | None = None,
    exact_starts_override: list[tuple[Any, ...]] | None = None,
    skip_internal_standardize: bool = False,
    _respect_maxiter: bool = False,
) -> dict[str, Any]:
    """[Note: _respect_maxiter=False (default) raises L-BFGS-B maxiter to >=300 for full-cov p>=8 or >=150 otherwise.] Fit Anisotropic Mixed-Norm (gamma_x, gamma_y)-Divergence CWM via L-BFGS-B.

    Defaults to Pareto-optimal (gamma_x*, gamma_y*) = (1/(p+1), 0.5) with
    Zero-Variance Control-Variate QMC when gamma_0/gamma_x/gamma_y are omitted.
    Supports both diagonal ('diag') and full Cholesky ('full') covariate covariances
    and optional continuous KL-barycenter gating shrinkage (lam_kl >= 0).
    """
    _X_chk = np.asarray(X, dtype=np.float64)
    _y_chk = np.asarray(y, dtype=np.float64).ravel()
    if not (np.all(np.isfinite(_X_chk)) and np.all(np.isfinite(_y_chk))):
        raise ValueError(
            "Input X and y must contain only finite values (no NaN or Inf)."
        )
    t0 = time.perf_counter()
    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim == 1:
        X_arr = X_arr[:, None]
    y_arr = np.asarray(y, dtype=np.float64).ravel()
    n, p = X_arr.shape
    if len(y_arr) != n:
        raise ValueError(f"X has {n} rows but y has length {len(y_arr)}.")
    if covariate_model not in ("shared", "component_specific"):
        raise ValueError(
            f"covariate_model must be 'shared' or 'component_specific', got {covariate_model!r}."
        )
    if cov_type not in ("diag", "full"):
        raise ValueError(f"cov_type must be 'diag' or 'full', got {cov_type!r}.")
    if lam_kl < 0.0:
        raise ValueError(f"lam_kl must be >= 0, got {lam_kl}.")

    gx, gy, use_cv = _resolve_exponents_and_cv(
        p, gamma_0, gamma_x, gamma_y, use_control_variate
    )
    eff_obs_log_weights, verified_idx_arr = _resolve_verified_legit_log_weights(
        n,
        verified_legit_idx,
        verified_legit_boost,
        base_obs_log_weights=_obs_log_weights,
    )

    pi_min = 1e-3 if pi_min_override is None else float(pi_min_override)
    if K > 1 and K * pi_min >= 1.0:
        raise ValueError("K * pi_min must be < 1.")

    # Internal coordinatewise robust (X, y)-standardization for exact scale/affine equivariance
    if skip_internal_standardize:
        X_work = X_arr.copy()
        x_med_s = np.zeros(p, dtype=np.float64)
        x_scale_s = np.ones(p, dtype=np.float64)
        log_det_sx = 0.0
        y_med = 0.0
        y_scale = 1.0
        y_work = y_arr.copy()
    else:
        X_work, x_med_s, x_scale_s = _robust_x_standardize(X_arr)
        log_det_sx = float(np.sum(np.log(x_scale_s)))

        y_med = float(np.median(y_arr))
        y_scale = float(np.median(np.abs(y_arr - y_med)) * 1.4826)
        if y_scale < 1e-12:
            y_scale = float(np.std(y_arr))
        if y_scale < 1e-12:
            y_scale = 1.0
        y_work = (y_arr - y_med) / y_scale

    use_exact_iso = (
        (cov_type == "diag") and (abs(gx - 1.0) < 1e-12) and (abs(gy - 1.0) < 1e-12)
    )
    if use_exact_iso or (use_cv and K == 1):
        Z_qmc, log_q = None, None
    elif _shared_qmc is not None:
        Z_qmc, log_q = _shared_qmc
    else:
        Z_qmc, log_q = build_mvt_mixture_qmc(
            X_work, M_per_comp=M_per_comp, n_comp=3, df=5.0, scale_mult=1.15, seed=seed
        )

    if log_s_bounds_override is not None:
        ls_lo, ls_hi = float(log_s_bounds_override[0]), float(log_s_bounds_override[1])
    else:
        ls_lo, ls_hi = -3.0, 3.0
    if log_sig_bounds_override is not None:
        lsig_lo, lsig_hi = (
            float(log_sig_bounds_override[0]),
            float(log_sig_bounds_override[1]),
        )
    else:
        if gamma_0 is None:
            # Scale-equivariant asymptotically vanishing Hathaway hyperplane-collapse guard
            r_df = (p + 1.0) / max(n / (5.0 * max(K, 1)), float(p + 2))
            lsig_lo = math.log(max(0.05, min(0.20, 0.75 * r_df)))
        else:
            lsig_lo = -3.0
        lsig_hi = 3.0
    off_bound = 5.0
    n_off = p * (p - 1) // 2

    n_x = 1 if covariate_model == "shared" else K
    bounds: list[tuple[float | None, float | None]] = []
    if K > 1:
        bounds.extend([(-8.0, 8.0)] * (K - 1))
    bounds.extend([(None, None)] * (n_x * p))  # mu
    bounds.extend([(ls_lo, ls_hi)] * (n_x * p))  # log_s / log_diag_L
    if cov_type == "full" and n_off > 0:
        bounds.extend([(-off_bound, off_bound)] * (n_x * n_off))
    bounds.extend([(None, None)] * K)  # beta0
    bounds.extend([(None, None)] * (K * p))  # beta
    bounds.extend([(lsig_lo, lsig_hi)] * K)  # log_sig

    if exact_starts_override is not None:
        starts = list(exact_starts_override)
    else:
        starts = _generate_cwm_starts(
            X_work,
            y_work,
            K=K,
            covariate_model=covariate_model,
            n_init=max(1, int(n_init)),
            seed=seed,
            log_s_bounds=(ls_lo, ls_hi),
            log_sig_bounds=(lsig_lo, lsig_hi),
            cov_type=cov_type,
            off_bound=off_bound,
        )

    # Verified-minority-seeded warm start: when verified legitimate minority indices
    # are supplied, add a deterministic start placing one component on the verified subset
    # so L-BFGS-B actively explores the minority-retaining basin during training.
    if verified_idx_arr.size >= 2 and K >= 2:
        mask_v = np.zeros(n, dtype=bool)
        mask_v[verified_idx_arr] = True
        idx_rest = np.flatnonzero(~mask_v)
        if idx_rest.size >= max(K, p + 2):
            pi_v = np.full(K, 1.0 / K, dtype=np.float64)
            v_frac = float(
                np.clip(
                    (verified_idx_arr.size * float(verified_legit_boost)) / max(n, 1),
                    0.05,
                    0.45,
                )
            )
            pi_v[:-1] = (1.0 - v_frac) / (K - 1)
            pi_v[-1] = v_frac
            mu_v = np.zeros((n_x, p), dtype=np.float64)
            ls_v = np.zeros((n_x, p), dtype=np.float64)
            off_v = np.zeros((n_x, n_off), dtype=np.float64)
            b0_v = np.zeros(K, dtype=np.float64)
            b_v = np.zeros((K, p), dtype=np.float64)
            lsig_v = np.zeros(K, dtype=np.float64)
            if covariate_model == "shared":
                mu_v[0] = np.median(X_work, axis=0)
                sd_all = np.maximum(np.std(X_work, axis=0), 0.2)
                ls_v[0] = np.clip(np.log(sd_all), ls_lo + 0.1, ls_hi - 0.1)
            else:
                for k_i in range(K - 1):
                    sub_i = idx_rest[k_i :: (K - 1)] if K > 2 else idx_rest
                    mu_v[k_i] = np.median(X_work[sub_i], axis=0)
                    ls_v[k_i] = np.clip(
                        np.log(np.maximum(np.std(X_work[sub_i], axis=0), 0.2)),
                        ls_lo + 0.1,
                        ls_hi - 0.1,
                    )
                mu_v[K - 1] = np.median(X_work[verified_idx_arr], axis=0)
                ls_v[K - 1] = np.clip(
                    np.log(np.maximum(np.std(X_work[verified_idx_arr], axis=0), 0.2)),
                    ls_lo + 0.1,
                    ls_hi - 0.1,
                )
            for k_i in range(K):
                sub_i = (
                    verified_idx_arr
                    if k_i == K - 1
                    else (idx_rest[k_i :: (K - 1)] if K > 2 else idx_rest)
                )
                X_sub = X_work[sub_i]
                y_sub = y_work[sub_i]
                Xd_sub = np.column_stack([np.ones(len(sub_i), dtype=np.float64), X_sub])
                reg_eye = 1e-2 * np.eye(p + 1, dtype=np.float64)
                reg_eye[0, 0] = 0.0
                coef_sub = np.linalg.solve(
                    Xd_sub.T @ Xd_sub + reg_eye, Xd_sub.T @ y_sub
                )
                b0_v[k_i] = float(coef_sub[0])
                b_v[k_i] = coef_sub[1:]
                res_sub = y_sub - Xd_sub @ coef_sub
                sig_sub = max(float(np.std(res_sub)), 0.15)
                lsig_v[k_i] = float(
                    np.clip(math.log(sig_sub), lsig_lo + 0.05, lsig_hi - 0.1)
                )
            if cov_type == "full":
                starts.append((pi_v, mu_v, ls_v, off_v, b0_v, b_v, lsig_v))
            else:
                starts.append((pi_v, mu_v, ls_v, b0_v, b_v, lsig_v))

    # High-dimensional full-Cholesky (p >= 5): add a fast diag warm-start
    # lifted to L_k = diag(sigma_{x,k}) so L-BFGS-B does not stall on O(K p^2) parameters.
    if cov_type == "full" and p >= 5:
        diag_fit = fit_mixed_norm_cwm(
            X_work,
            y_work,
            K=K,
            gamma_0=gamma_0,
            gamma_x=gamma_x,
            gamma_y=gamma_y,
            covariate_model=covariate_model,
            cov_type="diag",
            use_control_variate=use_cv,
            lam_kl=lam_kl,
            n_init=min(3, max(1, int(n_init))),
            M_per_comp=min(256, int(M_per_comp)),
            maxiter=min(80, int(maxiter)),
            seed=seed,
            _shared_qmc=(Z_qmc, log_q)
            if (Z_qmc is not None and log_q is not None)
            else None,
            _obs_log_weights=eff_obs_log_weights,
            pi_min_override=pi_min_override,
            log_s_bounds_override=log_s_bounds_override,
            log_sig_bounds_override=log_sig_bounds_override,
            skip_internal_standardize=True,
            _respect_maxiter=True,
        )
        pi_d, _, mu_d, ls_d, b0_d, b_d, lsig_d = unpack_mixed_norm_params(
            diag_fit["_work_vec"],
            K=K,
            p=p,
            covariate_model=covariate_model,
            pi_min=pi_min,
            cov_type="diag",
        )
        off_zero = np.zeros((n_x, n_off), dtype=np.float64)
        starts.append(
            (
                pi_d.copy(),
                mu_d.copy(),
                ls_d.copy(),
                off_zero,
                b0_d.copy(),
                b_d.copy(),
                lsig_d.copy(),
            )
        )

    if _extra_starts:
        starts.extend(_extra_starts)

    best_obj = -np.inf
    best_res = None
    best_drops = 0

    for st in starts:
        if cov_type == "full":
            pi0, mu0, ls0, off0, b00, b0, lsig0 = st
            v0 = pack_mixed_norm_params(
                pi0,
                mu0,
                ls0,
                b00,
                b0,
                lsig0,
                covariate_model=covariate_model,
                pi_min=pi_min,
                cov_type="full",
                off_L=off0,
            )
        else:
            v0 = pack_mixed_norm_params(
                *st, covariate_model=covariate_model, pi_min=pi_min, cov_type="diag"
            )

        for j, (lo, hi) in enumerate(bounds):
            if lo is not None and v0[j] < lo:
                v0[j] = lo
            if hi is not None and v0[j] > hi:
                v0[j] = hi

        accepted_objs: list[float] = []
        f0, _ = mixed_norm_objective_and_grad(
            v0,
            X_work,
            y_work,
            K=K,
            gamma_x=gx,
            covariate_model=covariate_model,
            Z_qmc=Z_qmc,
            log_q=log_q,
            pi_min=pi_min,
            gamma_y=gy,
            cov_type=cov_type,
            use_control_variate=use_cv,
            lam_kl=lam_kl,
            obs_log_weights=eff_obs_log_weights,
        )
        accepted_objs.append(-f0)

        last_eval: list[Any] = [v0.copy(), f0]

        def _fun_grad(v: np.ndarray) -> tuple[float, np.ndarray]:
            fv, gv = mixed_norm_objective_and_grad(
                v,
                X_work,
                y_work,
                K=K,
                gamma_x=gx,
                covariate_model=covariate_model,
                Z_qmc=Z_qmc,
                log_q=log_q,
                pi_min=pi_min,
                gamma_y=gy,
                cov_type=cov_type,
                use_control_variate=use_cv,
                lam_kl=lam_kl,
                obs_log_weights=eff_obs_log_weights,
            )
            last_eval[0] = v.copy()
            last_eval[1] = fv
            return fv, gv

        def _cb(xk: np.ndarray) -> None:
            if np.array_equal(xk, last_eval[0]):
                accepted_objs.append(-float(last_eval[1]))
            else:
                fk, _ = _fun_grad(xk)
                accepted_objs.append(-fk)

        res = minimize(
            _fun_grad,
            v0,
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            callback=_cb,
            options={
                "maxiter": int(maxiter)
                if _respect_maxiter
                else (
                    max(int(maxiter), 300)
                    if (cov_type == "full" and p >= 8)
                    else max(int(maxiter), 150)
                ),
                "ftol": _LBFGS_FTOL,
                "gtol": _LBFGS_GTOL,
                "maxcor": 10,
            },
        )
        obj_val = -float(res.fun)
        drops = sum(1 for a, b in zip(accepted_objs, accepted_objs[1:]) if b < a - 1e-6)
        if np.isfinite(obj_val) and obj_val > best_obj:
            best_obj = obj_val
            best_res = res
            best_drops = drops

    # Tight stationary-point polish on the winning start for machine-precision equivariance
    if (
        best_res is not None
        and best_res.success
        and float(np.max(np.abs(best_res.jac))) > 1e-7
    ):

        def _in_bounds(xv: np.ndarray) -> bool:
            for j, (lo, hi) in enumerate(bounds):
                if lo is not None and xv[j] < lo:
                    return False
                if hi is not None and xv[j] > hi:
                    return False
            return True

        if _in_bounds(best_res.x):
            pol = minimize(
                lambda v: mixed_norm_objective_and_grad(
                    v,
                    X_work,
                    y_work,
                    K=K,
                    gamma_x=gx,
                    covariate_model=covariate_model,
                    Z_qmc=Z_qmc,
                    log_q=log_q,
                    pi_min=pi_min,
                    gamma_y=gy,
                    cov_type=cov_type,
                    use_control_variate=use_cv,
                    lam_kl=lam_kl,
                    obs_log_weights=eff_obs_log_weights,
                ),
                best_res.x.copy(),
                method="BFGS",
                jac=True,
                options={"maxiter": 20, "gtol": 1e-8},
            )
            if (
                np.isfinite(pol.fun)
                and -float(pol.fun) >= best_obj
                and _in_bounds(pol.x)
            ):
                best_obj = -float(pol.fun)
                best_res.x = pol.x
                best_res.fun = pol.fun
                if getattr(pol, "jac", None) is not None:
                    best_res.jac = pol.jac

    if cov_type == "full":
        pi, _, mu_s, log_s_s, off_L_s, beta0_s, beta_s, log_sig = (
            unpack_mixed_norm_params(
                best_res.x,
                K=K,
                p=p,
                covariate_model=covariate_model,
                pi_min=pi_min,
                cov_type="full",
            )
        )
        off_L_s = np.array(off_L_s, dtype=np.float64, copy=True)
    else:
        pi, _, mu_s, log_s_s, beta0_s, beta_s, log_sig = unpack_mixed_norm_params(
            best_res.x,
            K=K,
            p=p,
            covariate_model=covariate_model,
            pi_min=pi_min,
            cov_type="diag",
        )
        off_L_s = None

    mu_s = np.array(mu_s, dtype=np.float64, copy=True)
    log_s_s = np.array(log_s_s, dtype=np.float64, copy=True)
    scales_s = np.exp(log_s_s)
    sigma_s = np.exp(np.array(log_sig, dtype=np.float64, copy=True))

    # Sort components by descending mixing proportion for canonical ordering
    order = np.argsort(-pi)
    pi = pi[order]
    mu_s = mu_s[order]
    log_s_s = log_s_s[order]
    scales_s = scales_s[order]
    if off_L_s is not None:
        off_L_s = off_L_s[order]
    beta0_s = beta0_s[order]
    beta_s = beta_s[order]
    sigma_s = sigma_s[order]

    # KL-barycenter penalty value at optimum
    kl_bary, _, _, _, _ = _eval_kl_barycenter_and_grad(
        pi, mu_s, log_s_s, off_L_s, cov_type=cov_type
    )

    # Importance sampling ESS diagnostics in standardized space
    if use_exact_iso or (use_cv and K == 1):
        ess_total_pct = 100.0
        ess_min_pct = 100.0
    else:
        assert Z_qmc is not None and log_q is not None
        kappa = (1.0 + gx) / (1.0 + gy)
        lp_tot, _ = _eval_log_phi_gy_and_cache(
            Z_qmc,
            pi,
            mu_s,
            log_s_s,
            beta0_s,
            beta_s,
            np.log(sigma_s),
            gamma_y=gy,
            off_L=off_L_s,
            cov_type=cov_type,
        )
        lw_tot = kappa * lp_tot - log_q
        w_tot = np.exp(lw_tot - float(np.max(lw_tot)))
        ess_total_pct = float(
            (np.sum(w_tot) ** 2) / np.sum(w_tot * w_tot) / len(w_tot) * 100.0
        )

        k_min = int(np.argmin(pi))
        lp_min, _ = _eval_log_phi_gy_and_cache(
            Z_qmc,
            np.array([1.0]),
            mu_s[k_min : k_min + 1],
            log_s_s[k_min : k_min + 1],
            beta0_s[k_min : k_min + 1],
            beta_s[k_min : k_min + 1],
            np.log(sigma_s[k_min : k_min + 1]),
            gamma_y=gy,
            off_L=off_L_s[k_min : k_min + 1] if off_L_s is not None else None,
            cov_type=cov_type,
        )
        lw_min = kappa * lp_min - log_q
        w_min = np.exp(lw_min - float(np.max(lw_min)))
        ess_min_pct = float(
            (np.sum(w_min) ** 2) / np.sum(w_min * w_min) / len(w_min) * 100.0
        )

    # Exact algebraic back-transformation to original (X, y) units
    mu_out = x_med_s[None, :] + mu_s * x_scale_s[None, :]
    beta = beta_s * (y_scale / x_scale_s[None, :])
    beta0 = y_med + y_scale * beta0_s - beta @ x_med_s
    sigma_out = sigma_s * y_scale
    obj_shift = log_det_sx / (1.0 + gx) + (gy / (gx * (1.0 + gy))) * math.log(y_scale)
    obj_orig = float(best_obj) - obj_shift

    out: dict[str, Any] = {
        "pi": pi.copy(),
        "mu": mu_out,
        "beta0": beta0.copy(),
        "beta": beta.copy(),
        "sigma": sigma_out,
        "objective": obj_orig,
        "objective_work": float(best_obj),
        "kl_barycenter": float(kl_bary),
        "lam_kl": float(lam_kl),
        "n_monotone_drops": int(best_drops),
        "ess_total_pct": ess_total_pct,
        "ess_min_pct": ess_min_pct,
        "covariate_model": covariate_model,
        "cov_type": cov_type,
        "use_control_variate": bool(use_cv),
        "gamma_x": float(gx),
        "gamma_y": float(gy),
        "converged": bool(best_res.success),
        "n_iter": int(getattr(best_res, "nit", 0)),
        "nit": int(getattr(best_res, "nit", 0)),
        "optim_message": (
            best_res.message.decode("utf-8", errors="replace")
            if isinstance(getattr(best_res, "message", ""), bytes)
            else str(getattr(best_res, "message", ""))
        ),
        "verified_legit_count": int(verified_idx_arr.size),
        "verified_legit_boost": float(verified_legit_boost),
        "runtime_sec": float(time.perf_counter() - t0),
    }

    if cov_type == "full":
        L_work = _build_L_mats(log_s_s, off_L_s, cov_type="full")  # (K, p, p)
        L_out = (
            x_scale_s[None, :, None] * L_work
        )  # D @ L_work (still lower-triangular!)
        cov_out = np.einsum("kij,klj->kil", L_out, L_out)
        scales_out = np.sqrt(np.maximum(np.diagonal(cov_out, axis1=1, axis2=2), 1e-30))
        out["scales"] = scales_out
        out["L"] = L_out
        out["cov"] = cov_out
    else:
        out["scales"] = scales_s * x_scale_s[None, :]

    # Store standardized-space canonical vector for downstream native inference
    out["_work_vec"] = pack_mixed_norm_params(
        pi,
        mu_s,
        log_s_s,
        beta0_s,
        beta_s,
        np.log(sigma_s),
        covariate_model=covariate_model,
        pi_min=pi_min,
        cov_type=cov_type,
        off_L=off_L_s,
    )
    out["_x_med"] = x_med_s
    out["_x_scale"] = x_scale_s
    out["_y_med"] = y_med
    out["_y_scale"] = y_scale

    # Standardized working-scale optimizer box-bound diagnostics (strictly on [ls_lo, ls_hi]=[-3, 3])
    work_log_chol_min = float(np.min(log_s_s))
    work_log_chol_max = float(np.max(log_s_s))
    work_log_sig_min = float(np.min(np.log(np.maximum(sigma_s, 1e-30))))
    work_log_sig_max = float(np.max(np.log(np.maximum(sigma_s, 1e-30))))
    work_boundary_hits: list[str] = []
    if K > 1 and float(np.min(pi)) <= pi_min + 1e-4:
        work_boundary_hits.append("pi_floor_1e-3")
    if K > 1 and float(np.max(pi)) >= 1.0 - pi_min - 1e-4:
        work_boundary_hits.append("pi_ceiling")
    if work_log_sig_min <= lsig_lo + 0.05:
        work_boundary_hits.append("work_log_sig_floor")
    if work_log_sig_max >= lsig_hi - 0.05:
        work_boundary_hits.append("work_log_sig_ceiling")
    if work_log_chol_min <= ls_lo + 0.05:
        work_boundary_hits.append("work_chol_logdiag_floor")
    if work_log_chol_max >= ls_hi - 0.05:
        work_boundary_hits.append("work_chol_logdiag_ceiling")
    out["work_chol_log_diag_min"] = work_log_chol_min
    out["work_chol_log_diag_max"] = work_log_chol_max
    out["work_log_sig_min"] = work_log_sig_min
    out["work_log_sig_max"] = work_log_sig_max
    out["boundary_hits_working_"] = work_boundary_hits
    return out


def predict_mixed_norm_cwm(
    model: dict[str, Any],
    X_new: np.ndarray,
    y_new: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute conditional predictions, predictive log-likelihood, and responsibilities.

    Supports both diagonal-covariance and full-covariance ('L' / 'cov') models.
    """
    X_arr = np.asarray(X_new, dtype=np.float64)
    if X_arr.ndim == 1:
        X_arr = X_arr[:, None]
    n, p = X_arr.shape

    pi = np.asarray(model["pi"], dtype=np.float64)
    mu = np.asarray(model["mu"], dtype=np.float64)
    beta0 = np.asarray(model["beta0"], dtype=np.float64)
    beta = np.asarray(model["beta"], dtype=np.float64)
    sigma = np.asarray(model["sigma"], dtype=np.float64)
    K = len(pi)

    if model.get("cov_type") == "full" and "L" in model:
        L_mats = np.asarray(model["L"], dtype=np.float64)
        log_qx = np.empty((n, K), dtype=np.float64)
        for k in range(K):
            Lk = L_mats[k]
            diff_k = (X_arr - mu[k][None, :]).T  # (p, n)
            uk = solve_triangular(
                Lk, diff_k, lower=True, check_finite=False
            ).T  # (n, p)
            log_det_L = float(np.sum(np.log(np.maximum(np.diag(Lk), 1e-30))))
            log_qx[:, k] = -0.5 * p * LOG2PI - log_det_L - 0.5 * np.sum(uk * uk, axis=1)
    else:
        scales = np.asarray(model["scales"], dtype=np.float64)
        diff_x = (X_arr[:, None, :] - mu[None, :, :]) / scales[None, :, :]
        log_qx = (
            -0.5 * p * LOG2PI
            - np.sum(np.log(scales), axis=1)[None, :]
            - 0.5 * np.sum(diff_x * diff_x, axis=2)
        )

    log_gate_unnorm = np.log(np.maximum(pi, 1e-15))[None, :] + log_qx
    log_gate = log_gate_unnorm - logsumexp(log_gate_unnorm, axis=1, keepdims=True)
    gate = np.exp(log_gate)

    mu_y = beta0[None, :] + X_arr @ beta.T  # (n, K)
    y_pred = np.sum(gate * mu_y, axis=1)

    if y_new is None:
        return {
            "y_pred": y_pred,
            "pred_ll": None,
            "responsibilities": gate,
        }

    y_arr = np.asarray(y_new, dtype=np.float64).ravel()
    r_y = (y_arr[:, None] - mu_y) / sigma[None, :]
    log_py = -0.5 * LOG2PI - np.log(sigma)[None, :] - 0.5 * (r_y * r_y)
    log_joint_cond = log_gate + log_py
    pred_ll = logsumexp(log_joint_cond, axis=1)
    resp = np.exp(log_joint_cond - pred_ll[:, None])
    return {
        "y_pred": y_pred,
        "pred_ll": pred_ll,
        "responsibilities": resp,
    }


# =============================================================================
# 4. Bounded-Influence Assignment-Independence Score Test & Non-Singular gamma-BIC
# =============================================================================
def _robust_mahalanobis(
    Z: np.ndarray, max_iter: int = 25
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """High-breakdown redescending M-estimator of covariate location and scatter."""
    n, p = Z.shape
    if p == 1:
        med = float(np.median(Z[:, 0]))
        mad = max(float(np.median(np.abs(Z[:, 0] - med)) * 1.4826), 1e-6)
        dm = np.abs(Z[:, 0] - med) / mad
        return dm, np.array([med]), np.array([[mad**2]])

    mu = np.median(Z, axis=0)
    mad = np.maximum(np.median(np.abs(Z - mu), axis=0) * 1.4826, 1e-6)
    cov = np.diag(mad**2)
    c_huber = float(p + 2.0)
    c_tukey = float(math.sqrt(chi2.ppf(0.995, df=p))) + 1.0
    med_chi2 = float(chi2.ppf(0.5, df=p))

    for _ in range(max_iter):
        diff = Z - mu
        inv_c = np.linalg.inv(cov + 1e-6 * np.eye(p))
        d2 = np.sum((diff @ inv_c) * diff, axis=1)
        u = np.sqrt(np.maximum(d2, 0.0)) / c_tukey
        wt = np.where(u < 1.0, (1.0 - u * u) ** 2, 0.0)
        if int(np.sum(wt > 0.0)) < max(int(0.55 * n), p + 2):
            wt = np.where(d2 > c_huber, c_huber / np.maximum(d2, 1e-12), 1.0)
        wsum = float(np.sum(wt))
        mu_new = (wt @ Z) / wsum
        diff = Z - mu_new
        cov_new = (diff.T * wt) @ diff / wsum + 1e-6 * np.eye(p)
        inv_n = np.linalg.inv(cov_new)
        d2_n = np.sum((diff @ inv_n) * diff, axis=1)
        scale = float(np.median(d2_n)) / med_chi2
        cov_new = cov_new * max(scale, 1e-4)
        if float(np.max(np.abs(mu_new - mu))) < 1e-5:
            mu, cov = mu_new, cov_new
            break
        mu, cov = mu_new, cov_new

    diff = Z - mu
    inv_c = np.linalg.inv(cov + 1e-6 * np.eye(p))
    dm = np.sqrt(np.maximum(np.sum((diff @ inv_c) * diff, axis=1), 0.0))
    return dm, mu, cov


def _tukey_biweight(dm: np.ndarray, p: int, tukey_c: float = 4.685) -> np.ndarray:
    c_eff = (
        float(tukey_c)
        if p <= 3
        else max(float(tukey_c), float(math.sqrt(chi2.ppf(0.999, df=p))) + 0.5)
    )
    u = dm / c_eff
    return np.where(u < 1.0, (1.0 - u * u) ** 2, 0.0)


def _huberized_covariates(
    Z: np.ndarray, mu: np.ndarray, cov: np.ndarray, c_h: float = 2.5
) -> np.ndarray:
    vals, vecs = np.linalg.eigh(cov)
    vals = np.maximum(vals, 1e-8)
    inv_sqrt = (vecs / np.sqrt(vals)) @ vecs.T
    Z_std = (Z - mu) @ inv_sqrt
    norms = np.linalg.norm(Z_std, axis=1, keepdims=True)
    scale = np.minimum(1.0, c_h / np.maximum(norms, 1e-12))
    return Z_std * scale


def _pack_cond_fmr(pi: np.ndarray, betas: np.ndarray, sigmas: np.ndarray) -> np.ndarray:
    K = len(pi)
    if K == 1:
        return np.concatenate([betas.ravel(), np.log(sigmas)])
    eta = np.log(np.maximum(pi[:-1], 1e-12)) - math.log(max(float(pi[-1]), 1e-12))
    return np.concatenate([eta, betas.ravel(), np.log(sigmas)])


def _unpack_cond_fmr(
    theta: np.ndarray, K: int, d: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if K == 1:
        return (
            np.array([1.0]),
            theta[:d].reshape(1, d),
            np.exp(np.clip(theta[d : d + 1], -30.0, 30.0)),
        )
    eta = np.concatenate([theta[: K - 1], [0.0]])
    eta = eta - float(np.max(eta))
    ex = np.exp(eta)
    pi = ex / float(np.sum(ex))
    betas = theta[K - 1 : K - 1 + K * d].reshape(K, d)
    sigmas = np.exp(np.clip(theta[K - 1 + K * d :], -30.0, 30.0))
    return pi, betas, sigmas


def _gamma1_cond_eval(
    theta: np.ndarray,
    X_des: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    K: int,
    return_scores: bool = False,
):
    n, d = X_des.shape
    pi, betas, sigmas = _unpack_cond_fmr(theta, K, d)
    eta_mat = X_des @ betas.T
    inv_sig = 1.0 / sigmas
    resid = (y[:, None] - eta_mat) * inv_sig[None, :]
    phi = (INV_SQRT_2PI * inv_sig[None, :]) * np.exp(-0.5 * resid * resid)
    A_i = phi @ pi
    A_bar = float(np.mean(w * A_i))
    if A_bar <= 1e-300:
        return (
            (-1e6, np.zeros((n, len(theta))))
            if return_scores
            else (-1e6, np.zeros(len(theta)))
        )

    sig2 = sigmas * sigmas
    v_kj = sig2[:, None] + sig2[None, :]
    inv_v = 1.0 / v_kj
    delta = eta_mat[:, :, None] - eta_mat[:, None, :]
    I_kj = (INV_SQRT_2PI * np.sqrt(inv_v))[None, :, :] * np.exp(
        -0.5 * (delta * delta) * inv_v[None, :, :]
    )
    W_kj = I_kj * (pi[:, None] * pi[None, :])[None, :, :]
    B_i = np.sum(W_kj, axis=(1, 2))
    B_bar = float(np.mean(w * B_i))
    if B_bar <= 1e-300:
        return (
            (-1e6, np.zeros((n, len(theta))))
            if return_scores
            else (-1e6, np.zeros(len(theta)))
        )

    L_val = float(math.log(A_bar) - 0.5 * math.log(B_bar))

    dB_dpi = 2.0 * np.sum(I_kj * pi[None, None, :], axis=2)
    cA_beta = pi[None, :] * phi * (resid * inv_sig[None, :])
    cB_beta = -2.0 * np.sum(W_kj * delta * inv_v[None, :, :], axis=2)
    dA_dzeta = pi[None, :] * phi * (resid * resid - 1.0)
    dB_dzeta = 2.0 * np.sum(
        W_kj
        * ((sig2[:, None] * inv_v)[None, :, :])
        * ((delta * delta) * inv_v[None, :, :] - 1.0),
        axis=2,
    )

    wA = w / A_bar
    wB = 0.5 * w / B_bar
    s_pi = wA[:, None] * phi - wB[:, None] * dB_dpi
    c_beta = wA[:, None] * cA_beta - wB[:, None] * cB_beta
    s_zeta = wA[:, None] * dA_dzeta - wB[:, None] * dB_dzeta

    if not return_scores:
        g_beta = (c_beta.T @ X_des).ravel() / n
        g_zeta = np.mean(s_zeta, axis=0)
        if K > 1:
            s_pi_dot = np.sum(s_pi * pi[None, :], axis=1, keepdims=True)
            g_eta = np.mean(pi[None, :-1] * (s_pi[:, :-1] - s_pi_dot), axis=0)
            return L_val, np.concatenate([g_eta, g_beta, g_zeta])
        return L_val, np.concatenate([g_beta, g_zeta])

    s_beta = (c_beta[:, :, None] * X_des[:, None, :]).reshape(n, K * d)
    if K > 1:
        s_pi_dot = np.sum(s_pi * pi[None, :], axis=1, keepdims=True)
        s_eta = pi[None, :-1] * (s_pi[:, :-1] - s_pi_dot)
        return L_val, np.hstack([s_eta, s_beta, s_zeta])
    return L_val, np.hstack([s_beta, s_zeta])


def _gamma_gen_cond_eval(
    theta: np.ndarray,
    X_des: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    K: int,
    gamma: float = 0.3,
    return_scores: bool = False,
):
    if abs(gamma - 1.0) < 1e-12:
        return _gamma1_cond_eval(theta, X_des, y, w, K, return_scores=return_scores)

    n, d = X_des.shape
    pi, betas, sigmas = _unpack_cond_fmr(theta, K, d)
    inv_sig = 1.0 / sigmas
    eta_mat = X_des @ betas.T
    resid = (y[:, None] - eta_mat) * inv_sig[None, :]
    phi = (INV_SQRT_2PI * inv_sig[None, :]) * np.exp(-0.5 * resid * resid)
    f_i = np.maximum(phi @ pi, 1e-300)
    f_gm1 = f_i ** (gamma - 1.0)
    A_bar = float(np.mean(w * f_i * f_gm1))
    if A_bar <= 1e-300:
        return (
            (-1e6, np.zeros((n, len(theta))))
            if return_scores
            else (-1e6, np.zeros(len(theta)))
        )

    # 7-breakpoint CC-GL Q=12 quadrature for B_i = int f(y|x_i)^{1+gamma} dy
    bp = eta_mat[:, :, None] + sigmas[None, :, None] * _CCGL_C[None, None, :]
    b_sorted = np.sort(bp.reshape(n, -1), axis=1)
    h = 0.5 * (b_sorted[:, 1:] - b_sorted[:, :-1])
    mid = 0.5 * (b_sorted[:, 1:] + b_sorted[:, :-1])
    valid = h > 0.0
    M_sub = h.shape[1]
    Q = len(_CCGL_XI)
    S_tot = M_sub * Q
    y_nodes = (mid[:, :, None] + h[:, :, None] * _CCGL_XI[None, None, :]).reshape(
        n, S_tot
    )
    dw_ns = (np.where(valid, h, 0.0)[:, :, None] * _CCGL_W[None, None, :]).reshape(
        n, S_tot
    )

    r_q = (y_nodes[:, :, None] - eta_mat[:, None, :]) * inv_sig[None, None, :]
    phi_q = (INV_SQRT_2PI * inv_sig[None, None, :]) * np.exp(-0.5 * r_q * r_q)
    f_q = np.maximum(phi_q @ pi, 1e-300)
    f_q_g = f_q**gamma
    B_i = np.sum(dw_ns * (f_q * f_q_g), axis=1)
    B_bar = float(np.mean(w * B_i))
    if B_bar <= 1e-300:
        return (
            (-1e6, np.zeros((n, len(theta))))
            if return_scores
            else (-1e6, np.zeros(len(theta)))
        )

    L_val = float(
        (1.0 / gamma) * math.log(A_bar) - (1.0 / (1.0 + gamma)) * math.log(B_bar)
    )

    wA = (w * f_gm1) / A_bar
    alpha_q = (w / B_bar)[:, None] * dw_ns * f_q_g

    s_pi = wA[:, None] * phi - np.sum(alpha_q[:, :, None] * phi_q, axis=1)
    cA_beta = pi[None, :] * phi * (resid * inv_sig[None, :])
    cB_beta = (
        pi[None, :]
        * inv_sig[None, :]
        * np.sum(alpha_q[:, :, None] * phi_q * r_q, axis=1)
    )
    c_beta = wA[:, None] * cA_beta - cB_beta
    s_zeta = wA[:, None] * pi[None, :] * phi * (resid * resid - 1.0) - pi[
        None, :
    ] * np.sum(alpha_q[:, :, None] * phi_q * (r_q * r_q - 1.0), axis=1)

    if not return_scores:
        g_beta = (c_beta.T @ X_des).ravel() / n
        g_zeta = np.mean(s_zeta, axis=0)
        if K > 1:
            s_pi_dot = np.sum(s_pi * pi[None, :], axis=1, keepdims=True)
            g_eta = np.mean(pi[None, :-1] * (s_pi[:, :-1] - s_pi_dot), axis=0)
            return L_val, np.concatenate([g_eta, g_beta, g_zeta])
        return L_val, np.concatenate([g_beta, g_zeta])

    s_beta = (c_beta[:, :, None] * X_des[:, None, :]).reshape(n, K * d)
    if K > 1:
        s_pi_dot = np.sum(s_pi * pi[None, :], axis=1, keepdims=True)
        s_eta = pi[None, :-1] * (s_pi[:, :-1] - s_pi_dot)
        return L_val, np.hstack([s_eta, s_beta, s_zeta])
    return L_val, np.hstack([s_beta, s_zeta])


def _fit_cond_gamma_fmr(
    X_des: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    K: int,
    gamma: float = 1.0,
    n_init: int = 3,
    seed: int = 0,
    prev_fit: dict[str, Any] | None = None,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    n, d = X_des.shape
    w_pos = np.where(w > 1e-6)[0]
    if len(w_pos) < max(K * d + 2, 10):
        w_pos = np.arange(n)

    # Internally standardize y and non-intercept X columns by robust median/MAD
    has_intercept = bool(np.allclose(X_des[:, 0], 1.0))
    if has_intercept and d > 1:
        Z_sub_s, x_med_c, x_scale_c = _robust_x_standardize(
            X_des[:, 1:], subset_idx=w_pos
        )
        if (
            float(np.max(np.abs(x_med_c))) > 2.0
            or float(np.min(x_scale_c)) < 0.2
            or float(np.max(x_scale_c)) > 5.0
        ):
            x_med, x_scale = x_med_c, x_scale_c
            X_s = np.column_stack([np.ones(n, dtype=np.float64), Z_sub_s])
        else:
            x_med = np.zeros(d - 1, dtype=np.float64)
            x_scale = np.ones(d - 1, dtype=np.float64)
            X_s = X_des
    elif not has_intercept:
        X_ref = X_des[w_pos]
        mad_x = 1.4826 * np.median(np.abs(X_ref - np.median(X_ref, axis=0)), axis=0)
        std_x = np.std(X_ref, axis=0)
        x_scale = np.maximum(
            np.where(mad_x > 1e-12, mad_x, np.where(std_x > 1e-12, std_x, 1.0)), 1e-12
        )
        x_med = np.zeros(d, dtype=np.float64)
        X_s = X_des / x_scale[None, :]
    else:
        x_med = np.zeros(0, dtype=np.float64)
        x_scale = np.ones(0, dtype=np.float64)
        X_s = X_des

    y_med = float(np.median(y[w_pos])) if has_intercept else 0.0
    y_mad_raw = float(np.median(np.abs(y[w_pos] - np.median(y[w_pos]))) * 1.4826)
    if y_mad_raw > 1e-12:
        y_scale = y_mad_raw
    else:
        y_std_raw = float(np.std(y[w_pos]))
        y_scale = y_std_raw if y_std_raw > 1e-12 else 1.0
    y_s = (y - y_med) / y_scale

    sig_lo = 0.08
    sig_hi = 10.0
    zeta_lo, zeta_hi = math.log(sig_lo), math.log(sig_hi)

    bounds: list[tuple[float | None, float | None]] = []
    if K > 1:
        bounds.extend([(-4.0, 4.0)] * (K - 1))
    bounds.extend([(None, None)] * (K * d))
    bounds.extend([(zeta_lo, zeta_hi)] * K)

    def neg_obj_grad(th: np.ndarray):
        L_val, g = _gamma_gen_cond_eval(
            th, X_s, y_s, w, K, gamma=gamma, return_scores=False
        )
        return -L_val, -g

    def _map_back(pi_s: np.ndarray, betas_s: np.ndarray, sigmas_s: np.ndarray):
        if has_intercept and d > 1:
            betas_orig = np.empty_like(betas_s)
            betas_orig[:, 1:] = betas_s[:, 1:] * (y_scale / x_scale[None, :])
            betas_orig[:, 0] = (
                betas_s[:, 0] * y_scale + y_med - betas_orig[:, 1:] @ x_med
            )
        elif not has_intercept:
            betas_orig = betas_s * (y_scale / x_scale[None, :])
        else:
            betas_orig = betas_s * y_scale + y_med
        sigmas_orig = sigmas_s * y_scale
        th_orig = _pack_cond_fmr(pi_s, betas_orig, sigmas_orig)
        L_orig, s_orig = _gamma_gen_cond_eval(
            th_orig, X_des, y, w, K, gamma=gamma, return_scores=True
        )
        return {
            "theta": th_orig,
            "pi": pi_s,
            "betas": betas_orig,
            "sigmas": sigmas_orig,
            "L": L_orig,
            "s_i": s_orig,
        }

    sw_all = np.sqrt(w[w_pos])
    beta_ols, *_ = np.linalg.lstsq(
        X_s[w_pos] * sw_all[:, None], y_s[w_pos] * sw_all, rcond=None
    )
    res_ols = y_s[w_pos] - X_s[w_pos] @ beta_ols
    sig_ols = max(
        float(np.median(np.abs(res_ols - np.median(res_ols))) * 1.4826), sig_lo
    )

    if K == 1:
        th0 = _pack_cond_fmr(np.array([1.0]), beta_ols[None, :], np.array([sig_ols]))
        res = minimize(
            neg_obj_grad,
            th0,
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options={
                "maxiter": 60,
                "maxcor": 10,
                "ftol": _LBFGS_FTOL,
                "gtol": _LBFGS_GTOL,
            },
        )
        pi_s, betas_s, sigmas_s = _unpack_cond_fmr(res.x, 1, d)
        return _map_back(pi_s, betas_s, sigmas_s)

    starts = []
    if prev_fit is not None:
        pi_p = prev_fit["pi"]
        bp_orig = prev_fit["betas"]
        if has_intercept and d > 1:
            b_p = np.empty_like(bp_orig)
            b_p[:, 1:] = bp_orig[:, 1:] * (x_scale[None, :] / y_scale)
            b_p[:, 0] = (bp_orig[:, 0] + bp_orig[:, 1:] @ x_med - y_med) / y_scale
        elif not has_intercept:
            b_p = bp_orig * (x_scale[None, :] / y_scale)
        else:
            b_p = (bp_orig - y_med) / y_scale
        s_p = prev_fit["sigmas"] / y_scale
        pi_new = np.concatenate([[0.7 * pi_p[0], 0.3 * pi_p[0]], pi_p[1:]])
        b_new = np.vstack(
            [
                b_p[0] + rng.normal(0.0, 0.25, d),
                b_p[0] - rng.normal(0.0, 0.25, d),
                b_p[1:],
            ]
        )
        s_new = np.concatenate([[s_p[0], s_p[0]], s_p[1:]])
        starts.append(_pack_cond_fmr(pi_new, b_new, np.clip(s_new, sig_lo, sig_hi)))

    if K == 2:
        thr = float(np.quantile(np.abs(res_ols), 0.84))
        m_min = np.abs(res_ols) >= thr
        betas_init = np.zeros((2, d))
        sigmas_init = np.full(2, max(0.5 * sig_ols, sig_lo))
        for k, mask in enumerate([~m_min, m_min]):
            idx_k = w_pos[mask]
            if len(idx_k) >= d + 2:
                sw = np.sqrt(w[idx_k])
                betas_init[k], *_ = np.linalg.lstsq(
                    X_s[idx_k] * sw[:, None], y_s[idx_k] * sw, rcond=None
                )
                sigmas_init[k] = float(
                    np.clip(
                        np.std(y_s[idx_k] - X_s[idx_k] @ betas_init[k]), sig_lo, sig_hi
                    )
                )
            else:
                betas_init[k] = beta_ols
        starts.append(_pack_cond_fmr(np.array([0.85, 0.15]), betas_init, sigmas_init))

    qs = np.quantile(res_ols, np.linspace(0.0, 1.0, K + 1))
    betas_q = np.zeros((K, d))
    sigmas_q = np.full(K, max(0.5 * sig_ols, sig_lo))
    for k in range(K):
        mask = (res_ols >= qs[k] - 1e-9) & (res_ols <= qs[k + 1] + 1e-9)
        if int(np.sum(mask)) >= d + 2:
            idx_k = w_pos[mask]
            sw = np.sqrt(w[idx_k])
            betas_q[k], *_ = np.linalg.lstsq(
                X_s[idx_k] * sw[:, None], y_s[idx_k] * sw, rcond=None
            )
            sigmas_q[k] = float(
                np.clip(
                    np.std(y_s[idx_k] - X_s[idx_k] @ betas_q[k]) + 1e-3, sig_lo, sig_hi
                )
            )
        else:
            betas_q[k] = beta_ols + rng.normal(0.0, 0.5, size=d)
    starts.append(_pack_cond_fmr(np.full(K, 1.0 / K), betas_q, sigmas_q))

    while len(starts) < n_init:
        betas_r = np.zeros((K, d))
        sub_sz = min(max(d + 3, 8), len(w_pos))
        for k in range(K):
            idx_k = rng.choice(w_pos, size=sub_sz, replace=False)
            betas_r[k], *_ = np.linalg.lstsq(X_s[idx_k], y_s[idx_k], rcond=None)
        pi_r = np.clip(rng.dirichlet(np.ones(K) * 2.0), 0.08, 0.92)
        pi_r /= np.sum(pi_r)
        starts.append(
            _pack_cond_fmr(pi_r, betas_r, np.full(K, max(0.5 * sig_ols, sig_lo)))
        )

    best_res = None
    best_L = -np.inf
    for th0 in starts[:n_init]:
        res = minimize(
            neg_obj_grad,
            th0,
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options={
                "maxiter": 60,
                "maxcor": 10,
                "ftol": _LBFGS_FTOL,
                "gtol": _LBFGS_GTOL,
            },
        )
        L_cand = -float(res.fun)
        pi_c, _, _ = _unpack_cond_fmr(res.x, K, d)
        if L_cand > best_L and float(np.min(pi_c)) >= 0.02:
            best_L = L_cand
            best_res = res

    if best_res is None:
        best_res = minimize(
            neg_obj_grad,
            starts[0],
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options={"maxiter": 60},
        )

    pi_s, betas_s, sigmas_s = _unpack_cond_fmr(best_res.x, K, d)
    order = np.argsort(-pi_s)
    pi_s, betas_s, sigmas_s = pi_s[order], betas_s[order], sigmas_s[order]
    return _map_back(pi_s, betas_s, sigmas_s)


def _compute_ai_score_terms(
    theta: np.ndarray,
    X_des: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    psi_c: np.ndarray,
    K: int,
    exact_center: bool = True,
) -> np.ndarray:
    """Compute per-observation assignment-independence score vectors u_i(theta)."""
    n, d = X_des.shape
    pi, betas, sigmas = _unpack_cond_fmr(theta, K, d)
    eta_mat = X_des @ betas.T
    resid = (y[:, None] - eta_mat) / sigmas[None, :]
    phi = (INV_SQRT_2PI / sigmas[None, :]) * np.exp(-0.5 * resid * resid)
    comp = phi * pi[None, :]
    f_i = np.sum(comp, axis=1)
    r_i = comp / np.maximum(f_i[:, None], 1e-300)

    if exact_center:
        sig2 = sigmas * sigmas
        v_kj = sig2[:, None] + sig2[None, :]
        inv_v = 1.0 / v_kj
        delta = eta_mat[:, :, None] - eta_mat[:, None, :]
        I_kj = (INV_SQRT_2PI * np.sqrt(inv_v))[None, :, :] * np.exp(
            -0.5 * (delta * delta) * inv_v[None, :, :]
        )
        W_kj = I_kj * (pi[:, None] * pi[None, :])[None, :, :]
        N_ik = np.sum(W_kj, axis=2)
        B_i = np.sum(N_ik, axis=1, keepdims=True)
        mu_i = N_ik / np.maximum(B_i, 1e-300)
    else:
        mu_i = np.broadcast_to(pi[None, :], (n, K))

    diff_r = r_i[:, : K - 1] - mu_i[:, : K - 1]
    wt = (w * f_i)[:, None, None]
    return (wt * diff_r[:, :, None] * psi_c[:, None, :]).reshape(
        n, (K - 1) * psi_c.shape[1]
    )


def assignment_independence_score_test(
    X: np.ndarray,
    y: np.ndarray,
    K: int = 2,
    gamma: float = 1.0,
    tukey_c: float = 4.685,
    seed: int = 0,
) -> dict[str, Any]:
    """Exact-centered bounded-influence score test S_{n,1}^{AI} for H_0: C perp X.

    Uses exact closed-form gamma=1 escort centering mu_{k,1}(x_i), compactly
    supported Tukey biweight covariate weights w(x_i) via robust Mahalanobis
    distance, and the empirical sandwich variance estimator Sigma_U.

    Parameters
    ----------
    X : array-like of shape (n, p) or (n,)
        Raw covariates (without intercept column).
    y : array-like of shape (n,)
        Response vector.
    K : int, default=2
        Number of mixture components (must be >= 2).
    gamma : float, default=1.0
        Divergence exponent (1.0 uses exact closed-form escort centering).
    tukey_c : float, default=4.685
        Tukey biweight cutoff constant.
    seed : int, default=0
        Random seed for null FMR fit.

    Returns
    -------
    dict
        Keys: statistic, df, p_value, reject_05, n_eff_weight.
    """
    if K < 2:
        raise ValueError("K must be >= 2 for assignment-independence testing.")
    if abs(float(gamma) - 1.0) > 1e-12:
        raise ValueError("Exact escort centering requires gamma == 1.0")
    Z_raw = np.asarray(X, dtype=np.float64)
    if Z_raw.ndim == 1:
        Z_raw = Z_raw[:, None]
    y_arr = np.asarray(y, dtype=np.float64).ravel()
    n, p = Z_raw.shape
    # Coordinatewise robust X-standardization for exact affine invariance
    Z, _, _ = _robust_x_standardize(Z_raw)
    X_des = np.column_stack([np.ones(n, dtype=np.float64), Z])

    dm, mu_z, cov_z = _robust_mahalanobis(Z)
    w = _tukey_biweight(dm, p, tukey_c=tukey_c)
    w_sum = float(np.sum(w))
    w_sq_sum = float(np.sum(w * w))
    n_eff_weight = float((w_sum**2) / max(w_sq_sum, 1e-12))

    psi = _huberized_covariates(Z, mu_z, cov_z, c_h=2.5)
    psi_bar = np.sum(w[:, None] * psi, axis=0) / max(w_sum, 1e-12)
    psi_c = psi - psi_bar[None, :]

    # Standardize y by robust median/MAD on active-weight core for exact scale invariance
    w_pos = np.where(w > 1e-6)[0]
    if len(w_pos) < max(K * (p + 1) + 2, 10):
        w_pos = np.arange(n)
    y_med = float(np.median(y_arr[w_pos]))
    y_mad_raw = float(np.median(np.abs(y_arr[w_pos] - y_med)) * 1.4826)
    if y_mad_raw > 1e-12:
        y_scale = y_mad_raw
    else:
        y_std_raw = float(np.std(y_arr[w_pos]))
        y_scale = y_std_raw if y_std_raw > 1e-12 else 1.0
    y_work = (y_arr - y_med) / y_scale

    fit_out = _fit_cond_gamma_fmr(
        X_des, y_work, w, K=K, gamma=gamma, n_init=3, seed=seed
    )
    th = fit_out["theta"]
    s_i = fit_out["s_i"]
    d_th = len(th)

    u_i = _compute_ai_score_terms(th, X_des, y_work, w, psi_c, K=K, exact_center=True)
    m = u_i.shape[1]
    U_bar = np.mean(u_i, axis=0)

    eps = 1e-5
    J_th = np.zeros((d_th, d_th), dtype=np.float64)
    G_U = np.zeros((m, d_th), dtype=np.float64)
    for j in range(d_th):
        e = np.zeros(d_th, dtype=np.float64)
        e[j] = eps
        _, gp = _gamma_gen_cond_eval(
            th + e, X_des, y_work, w, K, gamma=gamma, return_scores=False
        )
        _, gm = _gamma_gen_cond_eval(
            th - e, X_des, y_work, w, K, gamma=gamma, return_scores=False
        )
        J_th[:, j] = -(gp - gm) / (2.0 * eps)

        up = np.mean(
            _compute_ai_score_terms(
                th + e, X_des, y_work, w, psi_c, K=K, exact_center=True
            ),
            axis=0,
        )
        um = np.mean(
            _compute_ai_score_terms(
                th - e, X_des, y_work, w, psi_c, K=K, exact_center=True
            ),
            axis=0,
        )
        G_U[:, j] = (up - um) / (2.0 * eps)

    J_th = 0.5 * (J_th + J_th.T)
    eigvals, eigvecs = np.linalg.eigh(J_th)
    eigvals_reg = np.maximum(eigvals, 1e-6 * max(float(np.max(eigvals)), 1.0))
    J_inv = (eigvecs / eigvals_reg) @ eigvecs.T

    u_tilde = u_i + s_i @ (G_U @ J_inv).T
    u_tilde_c = u_tilde - np.mean(u_tilde, axis=0, keepdims=True)
    Sigma_U = (u_tilde_c.T @ u_tilde_c) / n
    Sigma_U = 0.5 * (Sigma_U + Sigma_U.T) + 1e-10 * np.eye(m)

    stat = float(n * U_bar @ np.linalg.solve(Sigma_U, U_bar))
    pval = float(chi2.sf(stat, df=m))
    return {
        "statistic": stat,
        "df": int(m),
        "p_value": pval,
        "reject_05": bool(pval < 0.05),
        "n_eff_weight": n_eff_weight,
    }


def select_k_gamma_bic(
    X: np.ndarray,
    y: np.ndarray,
    K_grid: tuple[int, ...] = (1, 2, 3, 4),
    gamma: float = 0.3,
    covariate_model: str = "shared",
    seed: int = 0,
) -> dict[str, Any]:
    """Non-singular gamma-BIC component selection using bounded regular-scaled Godambe factor.

    Avoids singular empirical Hessian inversions J_{gamma, K}^{-1} on overfitted
    K > K_0 boundary models by using the regular-scaled Godambe effective degrees
    of freedom df_eff(K) = kappa_gamma * d_K, where
        kappa_gamma = ((1 + gamma)^2 / (1 + 2*gamma)^{3/2}) * (n / n_eff).

    Parameters
    ----------
    X : array-like of shape (n, p) or (n,)
        Raw covariate matrix (no intercept column).
    y : array-like of shape (n,)
        Response vector.
    K_grid : sequence of int, default=(1, 2, 3, 4)
        Candidate component counts.
    gamma : float, default=0.3
        Moderate divergence exponent.
    covariate_model : {"shared", "component_specific"}, default="shared"
        Model covariate_model specification.
    seed : int, default=0
        Random seed.

    Returns
    -------
    dict
        Keys: best_K, scores, df_eff, n_bad_df.
    """
    Z_raw = np.asarray(X, dtype=np.float64)
    if Z_raw.ndim == 1:
        Z_raw = Z_raw[:, None]
    y_arr = np.asarray(y, dtype=np.float64).ravel()
    n, p = Z_raw.shape
    Z_std, z_med, z_sc = _robust_x_standardize(Z_raw)
    if (
        float(np.max(np.abs(z_med))) > 5.0
        or float(np.min(z_sc)) < 0.1
        or float(np.max(z_sc)) > 10.0
    ):
        Z = Z_std
    else:
        Z = Z_raw
    X_des = np.column_stack([np.ones(n, dtype=np.float64), Z])

    dm, _, _ = _robust_mahalanobis(Z)
    w = _tukey_biweight(dm, p)
    w_sum = float(np.sum(w))
    w_sq_sum = float(np.sum(w * w))
    n_eff = float((w_sum**2) / max(w_sq_sum, 1e-12))
    w_infl = n / max(n_eff, 1.0)
    kappa_g = float(((1.0 + gamma) ** 2) / ((1.0 + 2.0 * gamma) ** 1.5)) * w_infl

    scores: dict[int, float] = {}
    df_eff: dict[int, float] = {}
    n_bad_df = 0
    prev_fit = None

    for K in sorted(int(k) for k in K_grid):
        if covariate_model == "component_specific":
            fit_w2 = fit_mixed_norm_cwm(
                Z,
                y_arr,
                K=K,
                gamma_0=gamma * p,
                gamma_x=min(gamma, 1.0),
                covariate_model="component_specific",
                n_init=3 if K > 1 else 1,
                M_per_comp=256,
                maxiter=80,
                seed=seed + 17 * K,
            )
            d_K = (K - 1) + K * (3 * p + 2)
            df_val = float(kappa_g * d_K)
            L_val = float(fit_w2["objective"])
        else:
            fit = _fit_cond_gamma_fmr(
                X_des,
                y_arr,
                w,
                K=K,
                gamma=gamma,
                n_init=3 if K > 1 else 1,
                seed=seed + 17 * K,
                prev_fit=prev_fit,
            )
            prev_fit = fit
            d_K = len(fit["theta"])
            df_val = float(kappa_g * d_K)
            L_val = float(fit["L"])

        if (not np.isfinite(df_val)) or df_val <= 0.0:
            n_bad_df += 1
        df_eff[K] = df_val
        scores[K] = float(-2.0 * n * L_val + df_val * math.log(max(n_eff, 2.0)))

    best_K = int(min(scores, key=scores.get))
    return {
        "best_K": best_K,
        "scores": scores,
        "df_eff": df_eff,
        "n_bad_df": int(n_bad_df),
    }


# =============================================================================
# 5. Unified Native Mixed-Norm Inference
#    - Native Self-Bounded Mixed-Norm Rao Score Test S_{n,MN}^{AI}
#    - Continuous KL-Barycenter Gating Shrinkage Estimator
#    - Ridge-Stabilized Influence-Function Order Selection MN-IC(K)
# =============================================================================
def _native_mn_score_terms(
    vec_w1: np.ndarray,
    X_work: np.ndarray,
    y_work: np.ndarray,
    K: int,
    gamma_x: float,
    gamma_y: float = 0.5,
    cov_type: str = "full",
    pi_min: float = 1e-3,
) -> tuple[np.ndarray, float]:
    """Compute per-observation native self-bounded Mixed-Norm Rao score vectors u_i(theta_0)
    with respect to gating contrasts delta_k = mu_k - mu_bar at the shared-covariate null:

      u_{i,k}^{MN}(theta) = w_{MN}(x_i, y_i) * (Delta r_k(x_i, y_i) - Delta mu_{k,gamma_y}(x_i))
                            * (Sigma_bar^{-1}(x_i - mu_bar) - g_bar_w),   k = 1, ..., K-1,

    where Delta r_k = r_k - (pi_k/pi_K) r_K, Delta mu_{k,gamma_y} = mu_{k,gamma_y} - (pi_k/pi_K) mu_{K,gamma_y},
    w_{MN}(x_i, y_i) = q(x_i)^{gamma_x} f(y_i|x_i)^{gamma_y} B_{gamma_y}(x_i)^{kappa - 1},
    and g_bar_w = sum_j q(x_j)^{gamma_x} Sigma_bar^{-1}(x_j - mu_bar) / sum_j q(x_j)^{gamma_x}.
    This is the exact conditionally-centered first term of Eq. (S18), satisfying
    E_{H_0}[u_{i,k}^{MN}(theta_0) | X_1,...,X_n] = 0 identically for any covariate distribution
    (zero QMC error and zero external Tukey/Huber cutoffs).
    """
    n, p = X_work.shape
    if cov_type == "full":
        pi, _, mu, log_s, off_L, beta0, beta, log_sig = unpack_mixed_norm_params(
            vec_w1, K=K, p=p, covariate_model="shared", pi_min=pi_min, cov_type="full"
        )
        L0 = _build_L_mats(log_s[0:1], off_L[0:1], cov_type="full")[0]  # (p, p)
        z_std = solve_triangular(
            L0, (X_work - mu[0][None, :]).T, lower=True, check_finite=False
        ).T
        g_x = solve_triangular(
            L0.T, z_std.T, lower=False, check_finite=False
        ).T  # Sigma_bar^{-1}(x - mu_bar)
        log_det_L = float(np.sum(log_s[0]))
    else:
        pi, _, mu, log_s, beta0, beta, log_sig = unpack_mixed_norm_params(
            vec_w1, K=K, p=p, covariate_model="shared", pi_min=pi_min, cov_type="diag"
        )
        inv_s0 = np.exp(-log_s[0])[None, :]
        z_std = (X_work - mu[0][None, :]) * inv_s0
        g_x = z_std * inv_s0  # Sigma_bar^{-1}(x - mu_bar)
        log_det_L = float(np.sum(log_s[0]))

    log_q_x = (
        -0.5 * p * LOG2PI - log_det_L - 0.5 * np.sum(z_std * z_std, axis=1)
    )  # (n,)
    inv_sig = np.exp(-log_sig)
    sig = np.exp(log_sig)
    mu_y = beta0[None, :] + X_work @ beta.T  # (n, K)
    r_y = (y_work[:, None] - mu_y) * inv_sig[None, :]
    log_phi_y = -0.5 * LOG2PI - log_sig[None, :] - 0.5 * (r_y * r_y)
    log_comp = np.log(pi)[None, :] + log_phi_y  # (n, K)
    log_f = logsumexp(log_comp, axis=1)  # (n,)
    r_ik = np.exp(log_comp - log_f[:, None])  # (n, K)

    # Exact gamma_y-escort conditional expectation mu_{k, gamma_y}(x_i)
    # and conditional norm Phi_{f, gamma_y}(x_i) = int f(y|x_i)^{1+gamma_y} dy
    if abs(gamma_y - 1.0) < 1e-12:
        sig2 = sig * sig
        v_sum = sig2[:, None] + sig2[None, :]
        inv_v = 1.0 / v_sum
        dy = mu_y[:, :, None] - mu_y[:, None, :]
        log_I = (
            -0.5 * (LOG2PI + np.log(v_sum))[None, :, :]
            - 0.5 * (dy * dy) * inv_v[None, :, :]
        )
        log_W = (
            np.log(pi)[None, :, None] + np.log(pi)[None, None, :] + log_I
        )  # (n, K, K)
        log_N_ik = logsumexp(log_W, axis=2)  # (n, K)
        log_phi_f = logsumexp(log_N_ik, axis=1)  # (n,)
        mu_escort = np.exp(log_N_ik - log_phi_f[:, None])  # (n, K)
    else:
        # 7-breakpoint CC-GL Q=12 quadrature in log-space
        bp = mu_y[:, :, None] + sig[None, :, None] * _CCGL_C[None, None, :]
        b_sorted = np.sort(bp.reshape(n, -1), axis=1)  # (n, 7*K)
        h = 0.5 * (b_sorted[:, 1:] - b_sorted[:, :-1])
        mid = 0.5 * (b_sorted[:, 1:] + b_sorted[:, :-1])
        valid = h > 0.0
        h_safe = np.where(valid, h, 1.0)
        log_h = np.where(valid, np.log(h_safe), -np.inf)
        M_sub = h.shape[1]
        Q = len(_CCGL_XI)
        S_tot = M_sub * Q
        y_nodes = (mid[:, :, None] + h[:, :, None] * _CCGL_XI[None, None, :]).reshape(
            n, S_tot
        )
        r_nsk = (y_nodes[:, :, None] - mu_y[:, None, :]) * inv_sig[None, None, :]
        base_nk = np.log(pi)[None, :] - 0.5 * LOG2PI - log_sig[None, :]
        log_p_nsk = base_nk[:, None, :] - 0.5 * (r_nsk * r_nsk)
        if K == 2:
            log_f_ns = np.logaddexp(log_p_nsk[:, :, 0], log_p_nsk[:, :, 1])
        else:
            m_p = np.max(log_p_nsk, axis=2)
            log_f_ns = m_p + np.log(np.sum(np.exp(log_p_nsk - m_p[:, :, None]), axis=2))
        log_T_ns = (log_h[:, :, None] + _CCGL_LOG_W[None, None, :]).reshape(
            n, S_tot
        ) + (1.0 + gamma_y) * log_f_ns
        log_phi_f = logsumexp(log_T_ns, axis=1)  # (n,)
        A_ns = np.exp(log_T_ns - log_phi_f[:, None])  # (n, S_tot)
        Q_nsk = np.exp(log_p_nsk - log_f_ns[:, :, None])  # (n, S_tot, K)
        mu_escort = np.einsum("ns,nsk->nk", A_ns, Q_nsk)  # (n, K)

    kappa = (1.0 + gamma_x) / (1.0 + gamma_y)
    # Native mixed-norm observation weight: q(x_i)^{gamma_x} * f(y_i|x_i)^{gamma_y} * Phi_f(x_i)^{kappa - 1}
    # Shift by max(log_q_x) for scale invariance and overflow safety
    log_q_shift = log_q_x - float(np.max(log_q_x))
    log_wt = gamma_x * log_q_shift + gamma_y * log_f + (kappa - 1.0) * log_phi_f
    wt = np.exp(np.clip(log_wt - float(np.max(log_wt)), -700.0, 0.0))  # (n,)

    # Native covariate weight for centering g_x = Sigma_bar^{-1}(x_i - mu_bar): w_x(x_i) = q(x_i)^{gamma_x}
    wx = np.exp(np.clip(gamma_x * log_q_shift, -700.0, 0.0))
    wx_sum = float(np.sum(wx))
    wx_sq_sum = float(np.sum(wx * wx))
    n_eff = float((wx_sum * wx_sum) / max(wx_sq_sum, 1e-12))
    g_bar = (wx @ g_x) / max(wx_sum, 1e-12)
    g_c = g_x - g_bar[None, :]  # (n, p)

    # Exact contrast Delta r_k - Delta mu_{k,gamma_y} with Delta h_k = h_k - (pi_k / pi_K) h_K
    ratio_pi = pi[: K - 1] / pi[K - 1]
    raw_diff = r_ik - mu_escort  # (n, K)
    diff_r = (
        raw_diff[:, : K - 1] - ratio_pi[None, :] * raw_diff[:, K - 1 : K]
    )  # (n, K - 1)
    u_i = (wt[:, None, None] * diff_r[:, :, None] * g_c[:, None, :]).reshape(
        n, (K - 1) * p
    )
    return u_i, n_eff


def native_mixed_norm_rao_score_test(
    X: np.ndarray,
    y: np.ndarray,
    K: int = 2,
    gamma_x: float | None = None,
    gamma_y: float = 0.5,
    cov_type: str = "full",
    n_init: int = 3,
    M_per_comp: int = 256,
    maxiter: int = 100,
    seed: int = 0,
    _w1_fit: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Native self-bounded Mixed-Norm Rao score test S_{n,MN}^{AI} for H_0: q_1 = ... = q_K.

    Derived directly from the shared-covariate mixed-norm (gamma_x*, gamma_y*) objective with
    exact gamma_y-escort centering and sandwich nuisance-parameter adjustment.
    Zero external Tukey biweight or Huber cutoffs.
    """
    if K < 2:
        raise ValueError("K must be >= 2 for assignment-independence testing.")
    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim == 1:
        X_arr = X_arr[:, None]
    y_arr = np.asarray(y, dtype=np.float64).ravel()
    n, p = X_arr.shape
    gx = pareto_optimal_gamma_x(p) if gamma_x is None else float(gamma_x)
    gy = float(gamma_y)
    pi_min = 1e-3

    # Fit shared-covariate mixed-norm model (or reuse provided shared-covariate fit)
    if _w1_fit is None:
        w1_fit = fit_mixed_norm_cwm(
            X_arr,
            y_arr,
            K=K,
            gamma_x=gx,
            gamma_y=gy,
            covariate_model="shared",
            cov_type=cov_type,
            use_control_variate=True,
            n_init=n_init,
            M_per_comp=M_per_comp,
            maxiter=maxiter,
            seed=seed,
        )
    else:
        w1_fit = _w1_fit

    x_med_s = w1_fit["_x_med"]
    x_scale_s = w1_fit["_x_scale"]
    y_med = w1_fit["_y_med"]
    y_scale = w1_fit["_y_scale"]
    X_work = (X_arr - x_med_s[None, :]) / x_scale_s[None, :]
    y_work = (y_arr - y_med) / y_scale
    th0 = w1_fit["_work_vec"].copy()
    d_th = len(th0)

    use_exact_iso = (
        (cov_type == "diag") and (abs(gx - 1.0) < 1e-12) and (abs(gy - 1.0) < 1e-12)
    )
    if use_exact_iso:
        Z_qmc, log_q = None, None
    else:
        Z_qmc, log_q = build_mvt_mixture_qmc(
            X_work, M_per_comp=M_per_comp, n_comp=3, df=5.0, scale_mult=1.15, seed=seed
        )

    # Ensure World-I stationary point is tightly converged before Rao score & Hessian evaluation
    if not w1_fit.get("converged", True):
        r_df_w1 = (p + 1.0) / max(n / (5.0 * max(K, 1)), float(p + 2))
        lsig_lo_w1 = math.log(max(0.05, min(0.20, 0.75 * r_df_w1)))
        n_off_w1 = p * (p - 1) // 2
        b_w1: list[tuple[float | None, float | None]] = [(-8.0, 8.0)] * (K - 1)
        b_w1.extend([(None, None)] * p)
        b_w1.extend([(-3.0, 3.0)] * p)
        if cov_type == "full" and n_off_w1 > 0:
            b_w1.extend([(-5.0, 5.0)] * n_off_w1)
        b_w1.extend([(None, None)] * K)
        b_w1.extend([(None, None)] * (K * p))
        b_w1.extend([(lsig_lo_w1, 3.0)] * K)
        res_pol = minimize(
            lambda v: mixed_norm_objective_and_grad(
                v,
                X_work,
                y_work,
                K=K,
                gamma_x=gx,
                covariate_model="shared",
                Z_qmc=Z_qmc,
                log_q=log_q,
                pi_min=pi_min,
                gamma_y=gy,
                cov_type=cov_type,
                use_control_variate=True,
            ),
            th0,
            method="L-BFGS-B",
            jac=True,
            bounds=b_w1,
            options={"maxiter": 60, "ftol": 1e-12, "gtol": 1e-6},
        )
        if (
            np.isfinite(res_pol.fun)
            and -float(res_pol.fun) >= w1_fit["objective_work"] - 1e-9
        ):
            th0 = res_pol.x.copy()
            w1_fit = dict(w1_fit)
            w1_fit["_work_vec"] = th0.copy()
            w1_fit["objective_work"] = -float(res_pol.fun)
            w1_fit["converged"] = bool(res_pol.success)

    u_i, n_eff = _native_mn_score_terms(
        th0,
        X_work,
        y_work,
        K=K,
        gamma_x=gx,
        gamma_y=gy,
        cov_type=cov_type,
        pi_min=pi_min,
    )
    m = u_i.shape[1]
    U_bar = np.mean(u_i, axis=0)

    # Per-observation shared-covariate scores s_i(theta_0)
    s_i = _mixed_norm_per_obs_scores(
        th0,
        X_work,
        y_work,
        K=K,
        gamma_x=gx,
        gamma_y=gy,
        covariate_model="shared",
        cov_type=cov_type,
        Z_qmc=Z_qmc,
        log_q=log_q,
        use_control_variate=True,
        pi_min=pi_min,
    )

    # Central finite-difference J_0 = -Hess(L_W1) and G_U = d(U_bar)/d(theta_0)
    eps = 1e-5
    J_0 = np.zeros((d_th, d_th), dtype=np.float64)
    G_U = np.zeros((m, d_th), dtype=np.float64)
    for j in range(d_th):
        e = np.zeros(d_th, dtype=np.float64)
        e[j] = eps
        _, gp = mixed_norm_objective_and_grad(
            th0 + e,
            X_work,
            y_work,
            K=K,
            gamma_x=gx,
            covariate_model="shared",
            Z_qmc=Z_qmc,
            log_q=log_q,
            pi_min=pi_min,
            gamma_y=gy,
            cov_type=cov_type,
            use_control_variate=True,
        )
        _, gm = mixed_norm_objective_and_grad(
            th0 - e,
            X_work,
            y_work,
            K=K,
            gamma_x=gx,
            covariate_model="shared",
            Z_qmc=Z_qmc,
            log_q=log_q,
            pi_min=pi_min,
            gamma_y=gy,
            cov_type=cov_type,
            use_control_variate=True,
        )
        # Note mixed_norm_objective_and_grad returns grad(-L), so (gp - gm)/(2*eps) = -Hess(L)
        J_0[:, j] = (gp - gm) / (2.0 * eps)

        up, _ = _native_mn_score_terms(
            th0 + e,
            X_work,
            y_work,
            K=K,
            gamma_x=gx,
            gamma_y=gy,
            cov_type=cov_type,
            pi_min=pi_min,
        )
        um, _ = _native_mn_score_terms(
            th0 - e,
            X_work,
            y_work,
            K=K,
            gamma_x=gx,
            gamma_y=gy,
            cov_type=cov_type,
            pi_min=pi_min,
        )
        G_U[:, j] = (np.mean(up, axis=0) - np.mean(um, axis=0)) / (2.0 * eps)

    J_0 = 0.5 * (J_0 + J_0.T)
    eigvals, eigvecs = np.linalg.eigh(J_0)
    reg_floor = max(1e-5 * max(float(np.max(eigvals)), 1.0), math.log(max(n, 2)) / n)
    eigvals_reg = np.maximum(eigvals, reg_floor)
    J_inv = (eigvecs / eigvals_reg[None, :]) @ eigvecs.T

    u_tilde = u_i + s_i @ (G_U @ J_inv).T
    u_tilde_c = u_tilde - np.mean(u_tilde, axis=0, keepdims=True)
    Sigma_U = (u_tilde_c.T @ u_tilde_c) / n
    Sigma_U = 0.5 * (Sigma_U + Sigma_U.T) + 1e-10 * np.eye(m)

    stat = float(n * U_bar @ np.linalg.solve(Sigma_U, U_bar))
    pval = float(chi2.sf(stat, df=m))
    return {
        "statistic": stat,
        "df": int(m),
        "p_value": pval,
        "reject_05": bool(pval < 0.05),
        "n_eff_weight": n_eff,
        "gamma_x": gx,
        "gamma_y": gy,
        "w1_fit": w1_fit,
    }


def fit_barycenter_shrunk_cwm(
    X: np.ndarray,
    y: np.ndarray,
    K: int = 2,
    gamma_x: float | None = None,
    gamma_y: float = 0.5,
    cov_type: str = "full",
    lam: float | None = None,
    shrinkage_a: float | str | None = None,
    n_init: int = 5,
    M_per_comp: int = 512,
    maxiter: int = 120,
    seed: int = 0,
    verified_legit_idx: np.ndarray | list[int] | None = None,
    verified_legit_boost: float = 2.0,
) -> dict[str, Any]:
    """Fit the Continuous KL-Barycenter Gating Shrinkage Mixed-Norm CWM:

      J_lam(theta) = L_{gamma_x*, gamma_y*}(theta) - lam * sum_k pi_k D_KL(q_k || q_bar).

    When ``lam is None``, combines the native self-bounded Mixed-Norm Rao score
    statistic S_{n,MN}^{AI} with the mean-and-variance-matched chi^2_{d_mean}
    equivalent Profiled Gating Deviance D_{n,MN}^{gate,eq} evaluated on the
    exact same unweighted Mixed-Norm objective L_{gx*,gy*} as the final
    penalized fit (C03 unified-objective fix):
      delta_L           = (L_{gx*,gy*}^{W2}(theta_W2) - L_{gx*,gy*}^{W1}(theta_W1))_+
      D_{n,MN}^{gate}   = 2 * n * delta_L
      D_{n,MN}^{gate,eq}= d_mean + (D_{n,MN}^{gate} - d_gate) / sqrt(c_MN)  (if D_{n,MN}^{gate} > 0 else 0)
      S_{n,MN}^{eff}    = max(S_{n,MN}^{AI}, D_{n,MN}^{gate,eq}),
    gated by the conditional predictive admissibility check (delta_cond_esc > 0)
    on the native World-I covariate escort measure tilde_w_i proportional to
    q_W1(x_i)^{gamma_x*}, where d_mean = (K - 1) * p, c_MN = d_gate / d_mean
    ((p + 3)/2 for full covariance, 2 for diag), and d_gate = c_MN * d_mean.
    Computes the Baranchik-valid positive-part James-Stein intensity (C04 fix:
    a_js = d_mean - 2 when d_mean >= 3; a_js = 1.0 as a non-JS empirical
    fallback when d_mean <= 2) and calibrates it with the parameter-free secant
    curvature ratio c_sec = min(1, delta_L / P_KL(theta_W2)):
      lam_raw = min(1000, a_val / max(S_{n,MN}^{eff} - a_val, eps_0 * df))
      lam_use = min(1000, c_sec * lam_raw).
    """
    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim == 1:
        X_arr = X_arr[:, None]
    y_arr = np.asarray(y, dtype=np.float64).ravel()
    n, p = X_arr.shape
    gx = pareto_optimal_gamma_x(p) if gamma_x is None else float(gamma_x)
    gy = float(gamma_y)
    pi_min = 1e-3

    rao_info = None
    w1_fit_for_warm = None
    w2_probe_for_warm = None
    D_gate: float | None = None
    D_gate_eq: float | None = None
    S_eff: float | None = None
    c_mn: float | None = None
    c_sec: float | None = None
    lam_raw: float | None = None
    n_eff_escort: float | None = None
    a_js: float | None = None
    baranchik_valid: bool | None = None
    delta_L_probe: float | None = None
    P_kl_probe: float | None = None
    L_w1_probe: float | None = None
    L_w2_probe: float | None = None

    if lam is None:
        if K == 1:
            lam_use = 0.0
        else:
            probe_n_init = min(3, max(1, n_init))
            probe_M = min(256, M_per_comp)
            probe_maxiter = min(100, maxiter)
            rao_info = native_mixed_norm_rao_score_test(
                X_arr,
                y_arr,
                K=K,
                gamma_x=gx,
                gamma_y=gy,
                cov_type=cov_type,
                n_init=probe_n_init,
                M_per_comp=probe_M,
                maxiter=probe_maxiter,
                seed=seed,
            )
            w1_fit_for_warm = rao_info.get("w1_fit")
            df_gate = int((K - 1) * p)
            df = float(df_gate)
            S_mn = float(rao_info["statistic"])

            # Unified Unweighted Profiled Mixed-Norm Gating Deviance D_{n,MN}^{gate} (C03 fix):
            # World-I and World-II probes optimize the exact same unweighted objective as
            # the final penalized fit; native World-I covariate escort weights tilde_w_i
            # are retained strictly for the conditional admissibility guard (delta_cond_esc > 0).
            X_work = (X_arr - w1_fit_for_warm["_x_med"][None, :]) / w1_fit_for_warm[
                "_x_scale"
            ][None, :]
            if cov_type == "full":
                pi1, _, mu1, ls1, off1, b01, b1, lsig1 = unpack_mixed_norm_params(
                    w1_fit_for_warm["_work_vec"],
                    K=K,
                    p=p,
                    covariate_model="shared",
                    pi_min=pi_min,
                    cov_type="full",
                )
                L0 = _build_L_mats(ls1[0:1], off1[0:1], cov_type="full")[0]
                z_std = solve_triangular(
                    L0, (X_work - mu1[0][None, :]).T, lower=True, check_finite=False
                ).T
                w1_start_tuple: tuple[Any, ...] = (
                    pi1.copy(),
                    mu1.copy(),
                    ls1.copy(),
                    off1.copy(),
                    b01.copy(),
                    b1.copy(),
                    lsig1.copy(),
                )
                c_mn = 0.5 * float(p + 3)  # d_gate / d_mean = (p + p(p+1)/2) / p
            else:
                pi1, _, mu1, ls1, b01, b1, lsig1 = unpack_mixed_norm_params(
                    w1_fit_for_warm["_work_vec"],
                    K=K,
                    p=p,
                    covariate_model="shared",
                    pi_min=pi_min,
                    cov_type="diag",
                )
                inv_s0 = np.exp(-ls1[0])[None, :]
                z_std = (X_work - mu1[0][None, :]) * inv_s0
                w1_start_tuple = (
                    pi1.copy(),
                    mu1.copy(),
                    ls1.copy(),
                    b01.copy(),
                    b1.copy(),
                    lsig1.copy(),
                )
                c_mn = 2.0  # d_gate / d_mean = 2p / p

            log_q_w1 = -0.5 * np.sum(z_std * z_std, axis=1)
            log_w_raw = gx * (log_q_w1 - float(np.max(log_q_w1)))
            w_raw = np.exp(np.clip(log_w_raw, -700.0, 0.0))
            w_sum = float(np.sum(w_raw))
            w_sq_sum = float(np.sum(w_raw * w_raw))
            n_eff_escort = float((w_sum * w_sum) / max(w_sq_sum, 1e-12))
            log_w_norm = log_w_raw - float(logsumexp(log_w_raw))

            use_exact_iso = (
                (cov_type == "diag")
                and (abs(gx - 1.0) < 1e-12)
                and (abs(gy - 1.0) < 1e-12)
            )
            shared_qmc = (
                None
                if use_exact_iso
                else build_mvt_mixture_qmc(
                    X_work,
                    M_per_comp=probe_M,
                    n_comp=3,
                    df=5.0,
                    scale_mult=1.15,
                    seed=seed,
                )
            )
            # Fast single-polish unweighted World-I probe starting directly from w1_fit
            y_work = (y_arr - w1_fit_for_warm["_y_med"]) / w1_fit_for_warm["_y_scale"]
            ls_lo_e, ls_hi_e = -3.0, 3.0
            r_df_e = (p + 1.0) / max(n / (5.0 * max(K, 1)), float(p + 2))
            lsig_lo_e = math.log(max(0.05, min(0.20, 0.75 * r_df_e)))
            lsig_hi_e = 3.0
            n_off_e = p * (p - 1) // 2
            b_w1: list[tuple[float | None, float | None]] = [(-8.0, 8.0)] * (K - 1)
            b_w1.extend([(None, None)] * p)
            b_w1.extend([(ls_lo_e, ls_hi_e)] * p)
            if cov_type == "full" and n_off_e > 0:
                b_w1.extend([(-5.0, 5.0)] * n_off_e)
            b_w1.extend([(None, None)] * K)
            b_w1.extend([(None, None)] * (K * p))
            b_w1.extend([(lsig_lo_e, lsig_hi_e)] * K)
            probe_obs_lw, _ = _resolve_verified_legit_log_weights(
                n, verified_legit_idx, verified_legit_boost, base_obs_log_weights=None
            )
            res_w1_probe = minimize(
                lambda v: mixed_norm_objective_and_grad(
                    v,
                    X_work,
                    y_work,
                    K=K,
                    gamma_x=gx,
                    covariate_model="shared",
                    Z_qmc=None if shared_qmc is None else shared_qmc[0],
                    log_q=None if shared_qmc is None else shared_qmc[1],
                    pi_min=pi_min,
                    gamma_y=gy,
                    cov_type=cov_type,
                    use_control_variate=True,
                    lam_kl=0.0,
                    obs_log_weights=probe_obs_lw,
                ),
                w1_fit_for_warm["_work_vec"].copy(),
                method="L-BFGS-B",
                jac=True,
                bounds=b_w1,
                options={
                    "maxiter": min(40, probe_maxiter),
                    "ftol": _LBFGS_FTOL,
                    "gtol": _LBFGS_GTOL,
                },
            )
            L_w1_probe = -float(res_w1_probe.fun)

            w2_probe = fit_mixed_norm_cwm(
                X_arr,
                y_arr,
                K=K,
                gamma_x=gx,
                gamma_y=gy,
                covariate_model="component_specific",
                cov_type=cov_type,
                use_control_variate=True,
                n_init=1,
                M_per_comp=probe_M,
                maxiter=min(60, probe_maxiter),
                seed=seed,
                verified_legit_idx=verified_legit_idx,
                verified_legit_boost=verified_legit_boost,
                _shared_qmc=shared_qmc,
                _extra_starts=[w1_start_tuple],
                _obs_log_weights=None,
            )
            L_w2_probe = float(w2_probe["objective_work"])

            # Conditional admissibility check strictly on native World-I covariate escort measure:
            # Verify that w2_probe improves conditional predictive fit f(y|x) over w1 on the
            # upper (1 - alpha_gy) bulk of tilde_w (alpha_gy = gy / (2*(1 + gy)), zero external
            # tuning cutoffs, exact (X, y) coordinatewise location-scale invariant). Prevents
            # heteroscedastic gamma_y mode-dropping where W2 abandons a high-variance World-I
            # component merely to split a non-Gaussian covariate (e.g. uniform age in Insurance).
            w_esc_norm = np.exp(log_w_norm)
            ll_w1_esc = predict_mixed_norm_cwm(w1_fit_for_warm, X_arr, y_arr)["pred_ll"]
            ll_w2_esc = predict_mixed_norm_cwm(w2_probe, X_arr, y_arr)["pred_ll"]
            ll_diff = ll_w2_esc - ll_w1_esc
            alpha_gy = gy / (2.0 * (1.0 + gy))
            ord_d = np.argsort(ll_diff)
            cw_d = np.cumsum(w_esc_norm[ord_d])
            cw_prev = np.concatenate([[0.0], cw_d[:-1]])
            w_keep = np.maximum(0.0, cw_d - np.maximum(cw_prev, alpha_gy))
            delta_cond_esc = float(
                np.sum(w_keep * ll_diff[ord_d]) / max(float(np.sum(w_keep)), 1e-12)
            )

            if delta_cond_esc > 0.0:
                w2_probe_for_warm = w2_probe
                delta_L = float(max(L_w2_probe - L_w1_probe, 0.0))
                D_gate = float(2.0 * n * delta_L)
            else:
                w2_probe_for_warm = None
                delta_L = 0.0
                D_gate = 0.0
            delta_L_probe = delta_L
            d_gate = c_mn * df
            if D_gate > 0.0:
                D_gate_eq = float(df + (D_gate - d_gate) / math.sqrt(c_mn))
            else:
                D_gate_eq = 0.0
            S_eff = float(max(S_mn, D_gate_eq)) if delta_cond_esc > 0.0 else 0.0

            P_kl_probe = (
                float(w2_probe["kl_barycenter"])
                if w2_probe_for_warm is not None
                else 0.0
            )
            if D_gate > 0.0 and P_kl_probe > 1e-12:
                c_sec = float(min(1.0, delta_L / P_kl_probe))
            else:
                c_sec = 1.0

            # Baranchik-valid James-Stein numerator (C04 fix):
            # Exact Baranchik minimax dominance 0 < a <= 2*(df_gate - 2) requires df_gate >= 3;
            # when df_gate <= 2, a_js = 1.0 is used as a non-JS empirical fallback.
            baranchik_valid = bool(df_gate >= 3)
            a_js = float(df_gate - 2) if baranchik_valid else 1.0

            if shrinkage_a is None or shrinkage_a in (
                "d-2",
                "james_stein",
                "baranchik",
            ):
                a_val = a_js
            elif shrinkage_a == "d":
                a_val = df
            else:
                a_val = float(shrinkage_a)
                if not (a_val > 0.0 and math.isfinite(a_val)):
                    raise ValueError(
                        f"shrinkage_a must be positive finite, 'd', 'd-2', or None; got {shrinkage_a!r}."
                    )
            # Positive-part James-Stein intensity calibrated by secant curvature ratio c_sec:
            eps_0 = 1e-3 * df
            lam_raw = float(min(1000.0, a_val / max(S_eff - a_val, eps_0)))
            lam_use = float(min(1000.0, c_sec * lam_raw))
    else:
        lam_use = float(lam)
        if lam_use < 0.0:
            raise ValueError(f"lam must be >= 0, got {lam_use}.")
        if K > 1 and lam_use >= 1.0:
            w1_fit_for_warm = fit_mixed_norm_cwm(
                X_arr,
                y_arr,
                K=K,
                gamma_x=gx,
                gamma_y=gy,
                covariate_model="shared",
                cov_type=cov_type,
                use_control_variate=True,
                n_init=min(3, max(1, n_init)),
                M_per_comp=min(256, M_per_comp),
                maxiter=min(100, maxiter),
                seed=seed,
            )

    extra_starts: list[tuple[Any, ...]] = []
    # Only inject World-I warm start when shrinkage is non-trivial (lam_use >= 0.5)
    # so World-II search is never trapped in a World-I local optimum under strong gating.
    if (
        K > 1
        and lam_use >= 0.5
        and w1_fit_for_warm is not None
        and "_work_vec" in w1_fit_for_warm
    ):
        if cov_type == "full":
            pi_w1, _, mu_w1, ls_w1, off_w1, b0_w1, b_w1, lsig_w1 = (
                unpack_mixed_norm_params(
                    w1_fit_for_warm["_work_vec"],
                    K=K,
                    p=p,
                    covariate_model="shared",
                    pi_min=pi_min,
                    cov_type="full",
                )
            )
            extra_starts.append(
                (
                    pi_w1.copy(),
                    mu_w1.copy(),
                    ls_w1.copy(),
                    off_w1.copy(),
                    b0_w1.copy(),
                    b_w1.copy(),
                    lsig_w1.copy(),
                )
            )
        else:
            pi_w1, _, mu_w1, ls_w1, b0_w1, b_w1, lsig_w1 = unpack_mixed_norm_params(
                w1_fit_for_warm["_work_vec"],
                K=K,
                p=p,
                covariate_model="shared",
                pi_min=pi_min,
                cov_type="diag",
            )
            extra_starts.append(
                (
                    pi_w1.copy(),
                    mu_w1.copy(),
                    ls_w1.copy(),
                    b0_w1.copy(),
                    b_w1.copy(),
                    lsig_w1.copy(),
                )
            )

    # Inject unweighted World-II probe warm start when gating signal is active
    if (
        K > 1
        and lam_use < 10.0
        and w2_probe_for_warm is not None
        and "_work_vec" in w2_probe_for_warm
    ):
        if cov_type == "full":
            pi_e2, _, mu_e2, ls_e2, off_e2, b0_e2, b_e2, lsig_e2 = (
                unpack_mixed_norm_params(
                    w2_probe_for_warm["_work_vec"],
                    K=K,
                    p=p,
                    covariate_model="component_specific",
                    pi_min=pi_min,
                    cov_type="full",
                )
            )
            extra_starts.append(
                (
                    pi_e2.copy(),
                    mu_e2.copy(),
                    ls_e2.copy(),
                    off_e2.copy(),
                    b0_e2.copy(),
                    b_e2.copy(),
                    lsig_e2.copy(),
                )
            )
        else:
            pi_e2, _, mu_e2, ls_e2, b0_e2, b_e2, lsig_e2 = unpack_mixed_norm_params(
                w2_probe_for_warm["_work_vec"],
                K=K,
                p=p,
                covariate_model="component_specific",
                pi_min=pi_min,
                cov_type="diag",
            )
            extra_starts.append(
                (
                    pi_e2.copy(),
                    mu_e2.copy(),
                    ls_e2.copy(),
                    b0_e2.copy(),
                    b_e2.copy(),
                    lsig_e2.copy(),
                )
            )

    fit = fit_mixed_norm_cwm(
        X_arr,
        y_arr,
        K=K,
        gamma_x=gx,
        gamma_y=gy,
        covariate_model="component_specific",
        cov_type=cov_type,
        use_control_variate=True,
        lam_kl=lam_use,
        n_init=n_init,
        M_per_comp=M_per_comp,
        maxiter=maxiter,
        seed=seed,
        verified_legit_idx=verified_legit_idx,
        verified_legit_boost=verified_legit_boost,
        _extra_starts=extra_starts or None,
    )
    fit["lam"] = lam_use
    fit["lam_raw"] = lam_raw
    fit["c_sec"] = c_sec
    fit["shrinkage_a"] = float(a_val) if (lam is None and K > 1) else None
    fit["a_js"] = a_js
    fit["baranchik_valid"] = baranchik_valid
    fit["rao_test"] = rao_info
    fit["gate_deviance"] = D_gate
    fit["gate_deviance_eq"] = D_gate_eq
    fit["gate_deviance_scaled"] = D_gate_eq
    fit["S_eff"] = S_eff
    fit["c_mn"] = c_mn
    fit["n_eff_escort"] = n_eff_escort
    fit["delta_L_probe"] = delta_L_probe
    fit["P_kl_probe"] = P_kl_probe
    fit["L_w1_probe"] = L_w1_probe
    fit["L_w2_probe"] = L_w2_probe
    return fit


def select_order_mn_ic(
    X: np.ndarray,
    y: np.ndarray,
    K_grid: tuple[int, ...] = (1, 2, 3, 4),
    gamma_x: float | None = None,
    gamma_y: float = 0.5,
    covariate_model: str = "component_specific",
    cov_type: str = "full",
    n_init: int = 3,
    M_per_comp: int = 256,
    maxiter: int = 100,
    seed: int = 0,
) -> dict[str, Any]:
    """Ridge-Stabilized Influence-Function Information Criterion MN-IC(K) evaluated
    directly at the Pareto-optimal mixed-norm (gamma_x*, gamma_y*):

      MN-IC(K) = -2 n L_{gamma_x*, gamma_y*}(K) + tr((J_K^+ + delta_n I)^{-1} (K_K + delta_n I)) * log(n),

    where delta_n = log(n) / n, J_K^+ is the PSD projection of the empirical negative
    Hessian -Hess(L), and K_K = (1/n) sum_i s_i s_i^T is the empirical score covariance.
    Guaranteed strictly positive finite penalty with 0 singular Hessians.
    """
    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim == 1:
        X_arr = X_arr[:, None]
    y_arr = np.asarray(y, dtype=np.float64).ravel()
    n, p = X_arr.shape
    gx = pareto_optimal_gamma_x(p) if gamma_x is None else float(gamma_x)
    gy = float(gamma_y)
    pi_min = 1e-3

    # Shared standardized coordinates & QMC grid across all K in K_grid
    X_work, _, _ = _robust_x_standardize(X_arr)
    y_med = float(np.median(y_arr))
    y_scale = float(np.median(np.abs(y_arr - y_med)) * 1.4826)
    if y_scale < 1e-12:
        y_scale = max(float(np.std(y_arr)), 1.0)
    y_work = (y_arr - y_med) / y_scale

    Z_qmc, log_q = build_mvt_mixture_qmc(
        X_work, M_per_comp=M_per_comp, n_comp=3, df=5.0, scale_mult=1.15, seed=seed
    )

    delta_n = math.log(max(n, 2)) / max(n, 1)
    log_n = math.log(max(n, 2))

    scores: dict[int, float] = {}
    df_eff: dict[int, float] = {}
    objectives: dict[int, float] = {}
    n_singular = 0

    for K in sorted(int(k) for k in K_grid):
        fit = fit_mixed_norm_cwm(
            X_arr,
            y_arr,
            K=K,
            gamma_x=gx,
            gamma_y=gy,
            covariate_model=covariate_model,
            cov_type=cov_type,
            use_control_variate=True,
            n_init=n_init if K > 1 else 1,
            M_per_comp=M_per_comp,
            maxiter=maxiter,
            seed=seed + 17 * K,
            _shared_qmc=(Z_qmc, log_q),
        )
        th = fit["_work_vec"]
        d_th = len(th)
        L_val = float(fit["objective_work"])
        objectives[K] = L_val

        # Per-observation scores -> meat matrix K_K
        s_i = _mixed_norm_per_obs_scores(
            th,
            X_work,
            y_work,
            K=K,
            gamma_x=gx,
            gamma_y=gy,
            covariate_model=covariate_model,
            cov_type=cov_type,
            Z_qmc=None if K == 1 else Z_qmc,
            log_q=None if K == 1 else log_q,
            use_control_variate=True,
            pi_min=pi_min,
        )
        K_mat = (s_i.T @ s_i) / n
        K_mat = 0.5 * (K_mat + K_mat.T)

        # Empirical negative Hessian J_K via central finite differences of exact analytic gradient
        eps = 1e-5
        J_mat = np.zeros((d_th, d_th), dtype=np.float64)
        for j in range(d_th):
            e = np.zeros(d_th, dtype=np.float64)
            e[j] = eps
            _, gp = mixed_norm_objective_and_grad(
                th + e,
                X_work,
                y_work,
                K=K,
                gamma_x=gx,
                covariate_model=covariate_model,
                Z_qmc=None if K == 1 else Z_qmc,
                log_q=None if K == 1 else log_q,
                pi_min=pi_min,
                gamma_y=gy,
                cov_type=cov_type,
                use_control_variate=True,
            )
            _, gm = mixed_norm_objective_and_grad(
                th - e,
                X_work,
                y_work,
                K=K,
                gamma_x=gx,
                covariate_model=covariate_model,
                Z_qmc=None if K == 1 else Z_qmc,
                log_q=None if K == 1 else log_q,
                pi_min=pi_min,
                gamma_y=gy,
                cov_type=cov_type,
                use_control_variate=True,
            )
            J_mat[:, j] = (gp - gm) / (2.0 * eps)
        J_mat = 0.5 * (J_mat + J_mat.T)

        # Ridge-stabilized PSD projection: guaranteed strictly positive finite penalty
        eigvals, eigvecs = np.linalg.eigh(J_mat)
        denom = np.maximum(eigvals, 0.0) + delta_n
        K_rot_diag = np.einsum("ji,jk,ki->i", eigvecs, K_mat, eigvecs)
        K_rot_diag = np.maximum(K_rot_diag, 0.0)
        df_val = float(np.sum((K_rot_diag + delta_n) / denom))

        if (not np.isfinite(df_val)) or df_val <= 0.0:
            n_singular += 1
        df_eff[K] = df_val
        scores[K] = float(-2.0 * n * L_val + df_val * log_n)

    best_K = int(min(scores, key=scores.get))
    return {
        "best_K": best_K,
        "scores": scores,
        "df_eff": df_eff,
        "objectives": objectives,
        "n_singular": int(n_singular),
        "delta_n": float(delta_n),
        "gamma_x": gx,
        "gamma_y": gy,
    }
