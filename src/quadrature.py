"""Fused, scaled evaluation of the reference K=2 composite quadrature and derivatives."""

import math
import numpy as np
from numba import njit
import mixed_norm_cwm as m

original = m._eval_log_phi_gy_and_cache
gradient = m._per_obs_grad_log_phi_gy_ccgl


@njit(cache=True)
def integrate(base, mu, s, gy, c, nodes, weights):
    n = len(mu)
    values = np.empty(n)
    deriv = np.zeros((n, 6))
    bp = np.empty(14)
    for i in range(n):
        for k in range(2):
            for j in range(7):
                bp[k * 7 + j] = mu[i, k] + s[k] * c[j]
        order = np.argsort(bp)
        offset = max(base[i, 0], base[i, 1])
        total = 0.0
        for j in range(13):
            left, right = order[j], order[j + 1]
            half = (bp[right] - bp[left]) * 0.5
            if half <= 0:
                continue
            mid = (bp[right] + bp[left]) * 0.5
            gl = gr = 0.0
            for q in range(len(nodes)):
                y = mid + half * nodes[q]
                r = (y - mu[i, 0]) / s[0]
                t = (y - mu[i, 1]) / s[1]
                a = math.exp(base[i, 0] - offset - 0.5 * r * r)
                b = math.exp(base[i, 1] - offset - 0.5 * t * t)
                w = weights[q] * (a + b) ** gy
                val = w * (a + b)
                total += half * val
                u = (1 + gy) * w * half * a
                v = (1 + gy) * w * half * b
                dr = u * r / s[0]
                dt = v * t / s[1]
                deriv[i, 0] += u
                deriv[i, 1] += v
                deriv[i, 2] += dr
                deriv[i, 3] += dt
                deriv[i, 4] += u * (r * r - 1.0)
                deriv[i, 5] += v * (t * t - 1.0)
                gl -= 0.5 * (val + (dr + dt) * (1 - nodes[q]))
                gr += 0.5 * (val - (dr + dt) * (1 + nodes[q]))
            for idx, g in ((left, gl), (right, gr)):
                deriv[i, 2 + idx // 7] += g
                deriv[i, 4 + idx // 7] += g * s[idx // 7] * c[idx % 7]
        values[i] = (1 + gy) * offset + math.log(total)
        for k in range(6):
            deriv[i, k] /= total
    return values, deriv


def fused(
    Z, pi, mu, log_s, beta0, beta, log_sig, gamma_y=0.5, off_L=None, cov_type="diag"
):
    if len(pi) != 2 or gamma_y == 1:
        return original(
            Z, pi, mu, log_s, beta0, beta, log_sig, gamma_y, off_L, cov_type
        )
    logp, cache = m._eval_log_qx_and_cache(Z, mu, log_s, off_L=off_L, cov_type=cov_type)
    means = beta0 + Z @ beta.T
    base = (np.log(pi) + logp) - 0.5 * m.LOG2PI - log_sig
    val, der = integrate(
        base,
        means,
        np.exp(log_sig),
        gamma_y,
        m._CCGL_C,
        m._CCGL_XI,
        np.exp(m._CCGL_LOG_W),
    )
    return val, dict(
        exact_phi1=False,
        log_pz=logp,
        q_cache=cache,
        mu_y=means,
        log_phi=val,
        der=der,
        gamma_y=gamma_y,
    )


def grad(weights_phi, cache):
    if "der" not in cache:
        return gradient(weights_phi, cache)
    return tuple(np.split(cache["der"] * weights_phi[:, None], 3, axis=1))


def enable():
    m._eval_log_phi_gy_and_cache = fused
    m._per_obs_grad_log_phi_gy_ccgl = grad


if __name__ == "__main__":
    rng = np.random.default_rng(201)
    worst = 0
    for gy in [0.05, 0.16, 0.38, 0.47, 0.9]:
        for p in (6, 8):
            args = (
                rng.normal(size=(100, p)),
                np.array([0.2, 0.8]),
                rng.normal(size=(2, p)),
                rng.uniform(-2, 2, (2, p)),
                rng.normal(size=2),
                rng.normal(size=(2, p)),
                rng.uniform(-2, 2, 2),
                gy,
            )
            a, h = original(*args)
            b, j = fused(*args)
            w = rng.normal(size=100)
            for x, y in zip((a, *gradient(w, h)), (b, *grad(w, j))):
                worst = max(worst, float(np.max(abs(x - y))))
                np.testing.assert_allclose(x, y, atol=1e-9, rtol=1e-10)
    print("max absolute difference", worst)
