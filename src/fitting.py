"""Diagonal covariance estimation and slope matching."""

import math, time
from typing import Any
import numpy as np
from scipy.optimize import linear_sum_assignment, minimize
import mixed_norm_cwm as mn


def mad_standardize_safe(X: np.ndarray, y: np.ndarray):
    """Unified MAD standardization with SD fallback when MAD == 0 (identical for ALL methods)."""
    med_x = np.median(X, axis=0)
    mad_x = 1.4826 * np.median(np.abs(X - med_x), axis=0)
    sd_x = np.std(X, axis=0)
    scale_x = np.where(mad_x > 1e-6, mad_x, np.where(sd_x > 1e-6, sd_x, 1.0))

    med_y = float(np.median(y))
    mad_y = float(1.4826 * np.median(np.abs(y - med_y)))
    sd_y = float(np.std(y))
    scale_y = mad_y if mad_y > 1e-6 else (sd_y if sd_y > 1e-6 else 1.0)

    Xs = (X - med_x) / scale_x
    ys = (y - med_y) / scale_y
    return Xs, ys, med_x, scale_x, med_y, scale_y


def fit_mn_direct(
    X: np.ndarray,
    y: np.ndarray,
    start_tuple: tuple[np.ndarray, ...],
    K: int,
    gamma_x: float,
    gamma_y: float,
    Z_qmc: np.ndarray | None,
    log_q: np.ndarray | None,
    use_control_variate: bool = True,
    pi_min: float = 0.03,
    log_s_bounds: tuple[float, float] = (math.log(0.10), math.log(10.0)),
    log_sig_bounds: tuple[float, float] = (math.log(0.10), math.log(10.0)),
    maxiter: int = 80,
    ftol: float = 1e-9,
) -> dict[str, Any]:
    """Single-start L-BFGS-B fit calling exact mixed_norm_objective_and_grad directly."""
    p = X.shape[1]
    pi0, mu0, ls0, b00, b0, lsig0 = start_tuple
    x0 = mn.pack_mixed_norm_params(
        pi0,
        mu0,
        ls0,
        b00,
        b0,
        lsig0,
        covariate_model="component_specific",
        pi_min=pi_min,
        cov_type="diag",
    )
    # Build bounds matching mixed_norm_cwm.py parameter packing order:
    # q_soft (K-1), mu (K*p), log_s (K*p), beta0 (K), beta (K*p), log_sig (K)
    bounds = (
        [(-12.0, 12.0)] * (K - 1)
        + [(None, None)] * (K * p)
        + [log_s_bounds] * (K * p)
        + [(None, None)] * K
        + [(None, None)] * (K * p)
        + [log_sig_bounds] * K
    )

    def func(vec: np.ndarray) -> tuple[float, np.ndarray]:
        val, grad = mn.mixed_norm_objective_and_grad(
            vec,
            X,
            y,
            K=K,
            gamma_x=gamma_x,
            gamma_y=gamma_y,
            covariate_model="component_specific",
            Z_qmc=Z_qmc,
            log_q=log_q,
            pi_min=pi_min,
            cov_type="diag",
            use_control_variate=use_control_variate,
            lam_kl=0.0,
        )
        if not np.isfinite(val) or not np.all(np.isfinite(grad)):
            raise FloatingPointError("Nonfinite mixed-norm loss or gradient")
        return float(val), grad

    t0 = time.perf_counter()
    res = minimize(
        func,
        x0,
        jac=True,
        method="L-BFGS-B",
        bounds=bounds,
        options={"maxiter": maxiter, "ftol": ftol},
    )
    dt = time.perf_counter() - t0
    pi, _, mu, log_s, beta0, beta, log_sig = mn.unpack_mixed_norm_params(
        res.x,
        K=K,
        p=p,
        covariate_model="component_specific",
        pi_min=pi_min,
        cov_type="diag",
    )
    return {
        "pi": pi,
        "mu": mu,
        "log_s": log_s,
        "scales": np.exp(log_s),
        "beta0": beta0,
        "beta": beta,
        "log_sig": log_sig,
        "sigma": np.exp(log_sig),
        # The legacy obj stores the minimized loss. The public score is maximized.
        "obj": float(res.fun),
        "objective": -float(res.fun),
        "runtime_sec": float(dt),
        "n_iter": int(res.nit),
        "converged": bool(res.success),
        "nit": int(res.nit),
        "nfev": int(res.nfev),
        "time_s": float(dt),
    }


def minority_slope_error(b_hat: np.ndarray, b_true: np.ndarray) -> float:
    if not np.all(np.isfinite(b_hat)):
        return float("inf")
    cost = np.linalg.norm(b_hat[:, None, :] - b_true[None, :, :], axis=2)
    r_i, c_i = linear_sum_assignment(cost)
    matched = {int(c): float(cost[r, c]) for r, c in zip(r_i, c_i)}
    return matched[0]
