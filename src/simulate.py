"""Paired Monte Carlo study for Tables 3 and S11."""

import os

for key in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[key] = "1"
import sys, json, time, argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
from scipy.special import softmax, expit
from scipy.stats import chi2
from sklearn.covariance import MinCovDet
from sklearn.mixture import GaussianMixture
from sklearn.linear_model import HuberRegressor
from fitting import mn, fit_mn_direct, minority_slope_error, mad_standardize_safe
import quadrature

quadrature.enable()
HERE = Path(__file__).resolve().parent
CAL = json.loads((HERE / "calibration.json").read_text())
SCENARIOS = [
    ("Clean_p8", 8, 0.20),
    ("Bridge_p6", 6, 0.20),
    ("Bridge_p8", 8, 0.20),
    ("MinLev_p8_share15", 8, 0.15),
    ("MinLev_p8_share20", 8, 0.20),
]


def sample(i, seed):
    name, p, share = SCENARIOS[i]
    rng = np.random.default_rng(seed)
    # See docs/design.md for the sampling distributions.
    pi = np.array([share, 1 - share])
    mu = np.zeros((2, p))
    mu[:, 0] = [-1.4, 1.4]
    sig = np.array([0.65, 1.0])
    sd = np.ones_like(mu)
    if i >= 3:
        sd[0, 6] = np.sqrt(0.08)
    b = np.zeros((2, p))
    b[0, :3] = [0.8, -0.5, 0.3]
    b[1] = -b[0]
    z = rng.choice(2, size=600, p=pi)
    x = mu[z] + sd[z] * rng.normal(size=(600, p))
    y = np.sum(x * b[z], axis=1) + rng.normal(size=600) * sig[z]
    mask = np.zeros(600, bool)
    if i:
        mask[rng.choice(600, 30, replace=False)] = True
        x[mask] = rng.normal(0, 0.35, (30, p))
        if i <= 2:
            shift = 4.4
        else:
            x[mask] += mu[0]
            x[mask, 6] = 1.0 + rng.normal(0, 0.1, 30)
            shift = -3.6
        y[mask] = x[mask] @ b[0] + shift * sig[0]
    # One shared perturbed start, transformed to standardized coordinates below.
    noisy = [
        v + rng.normal(0, 0.05, size=v.shape)
        for v in [np.log(pi), mu, np.log(sd), np.zeros(2), b, np.log(sig)]
    ]
    noisy[0] = softmax(noisy[0])
    return x, y, b, mask, noisy


def regress(D, y, w):
    return np.linalg.solve(
        D.T @ (w[:, None] * D) + 1e-9 * np.eye(D.shape[1]), D.T @ (w * y)
    )


def radial(X, y, start, cal, kind):
    # Diagonal elliptical mixture. CG uses posterior good weights only.
    n, p = X.shape
    d = p + 1
    D = np.c_[np.ones(n), X]
    pi, mu, ls, a, b, le = start
    B = np.c_[a, b]
    scale = np.exp(np.c_[ls, le])
    nu = cal["joint_t"]["nu"]
    alpha, eta = cal["cg_star"]["alpha"], cal["cg_star"]["eta"]
    for it in range(150):
        old = np.r_[B.ravel(), mu.ravel(), scale.ravel(), pi]
        r = (
            np.sum(((X[:, None, :] - mu) / scale[:, :p]) ** 2, 2)
            + ((y[:, None] - D @ B.T) / scale[:, p]) ** 2
        )
        base = np.log(pi) - np.log(scale).sum(1)
        if kind == "Joint-t":
            post = softmax(base - 0.5 * (nu + d) * np.log1p(r / nu), axis=1)
            w = post * (nu + d) / (nu + r)
            den = post.sum(0)
        else:
            good = np.log(alpha) - r / 2
            bad = np.log1p(-alpha) - 0.5 * d * np.log(eta) - r / (2 * eta)
            post = softmax(base + np.logaddexp(good, bad), axis=1)
            w = post * expit(good - bad)
            den = w.sum(0)
        pi = np.maximum(post.mean(0), 0.03)
        pi /= pi.sum()
        mu = w.T @ X / np.maximum(w.sum(0)[:, None], 1e-12)
        B = np.array([regress(D, y, v) for v in w.T])
        s2 = np.c_[
            np.einsum("nk,nkp->kp", w, (X[:, None, :] - mu) ** 2),
            np.sum(w * (y[:, None] - D @ B.T) ** 2, 0),
        ]
        scale = np.sqrt(np.clip(s2 / np.maximum(den[:, None], 1e-12), 0.01, 100))
        if np.max(abs(old - np.r_[B.ravel(), mu.ravel(), scale.ravel(), pi])) < 1e-6:
            return B[:, 1:], True
    return B[:, 1:], False


def frozen(X, y, post, keep, gy, start):
    D = np.c_[np.ones(len(y)), X]
    slopes = []
    ok = True
    for k, v in enumerate(post.T):
        w = v * keep
        a = np.r_[start[3][k], start[4][k]]
        s = np.exp(start[5][k])
        for it in range(150):
            u = w * np.exp(-gy * 0.5 * ((y - D @ a) / s) ** 2)
            b = regress(D, y, u)
            t = np.clip(
                np.sqrt((1 + gy) * np.average((y - D @ b) ** 2, weights=u)), 0.1, 10.0
            )
            delta = max(abs(t - s), max(abs(b - a)))
            a, s = b, t
            if delta < 1e-6:
                break
        else:
            ok = False
        slopes.append(a[1:])
    return np.array(slopes), ok


def run(task):
    i, j, phase = task
    seed = 6190000 + 10000 * i + j
    dest = HERE.parent / "output" / phase / f"{i}_{j:04}.json"
    if dest.exists():
        return
    name, p, share = SCENARIOS[i]
    x, y, truth, mask, initial = sample(i, seed)
    X, Y, mx, sx, my, sy = mad_standardize_safe(x, y)
    pi, mu, ls, b0, b, le = initial
    start = (
        pi,
        (mu - mx) / sx,
        ls - np.log(sx),
        (b0 + b @ mx - my) / sy,
        b * sx / sy,
        le - np.log(sy),
    )
    Z, lq = mn.build_mvt_mixture_qmc(
        X, M_per_comp=32, n_comp=3, df=5.0, scale_mult=1.15, seed=seed
    )
    pilot = GaussianMixture(
        2,
        covariance_type="diag",
        n_init=1,
        random_state=seed,
        weights_init=pi,
        means_init=start[1],
        precisions_init=np.exp(-2 * start[2]),
    ).fit(X)
    post = pilot.predict_proba(X)
    hub = []
    for k, v in enumerate(post.T):
        model = HuberRegressor(max_iter=300, warm_start=True)
        model.coef_, model.intercept_, model.scale_ = (
            start[4][k].copy(),
            start[3][k],
            np.exp(start[5][k]),
        )
        hub.append(model.fit(X, Y, sample_weight=v).coef_)
    hub = np.array(hub)
    keep = {
        "MAD3-scr": np.max(abs(X), 1) <= 3,
        "MCD99-scr": MinCovDet(random_state=seed).fit(X).dist_ <= chi2.ppf(0.99, p),
    }
    out = dict(
        scenario=name,
        rep=j,
        seed=seed,
        screen={
            k: [int(sum(~v & mask)), int(sum(~v & ~mask))] for k, v in keep.items()
        },
    )
    for tau in ("0.85", "0.9"):
        c = CAL[f"are_{float(tau):.2f}_p{p}"]
        fits = {"X-GMM+Huber": (hub, None)}
        for label, key in [
            ("MN-mild", "mn_mild"),
            ("MN-opt", "mn_opt"),
            ("MN-mod", "mn_mod"),
            ("Iso-gamma", "iso"),
        ]:
            a = c[key]
            fit = fit_mn_direct(
                X,
                Y,
                start,
                2,
                a.get("gx", a.get("g")),
                a.get("gy", a.get("g")),
                Z,
                lq,
                maxiter=150,
                ftol=1e-9,
            )
            fits[label] = (fit["beta"], fit["converged"])
        for label in ("CG-CWM*", "Joint-t"):
            fits[label] = radial(X, Y, start, c, label)
        for label, v in keep.items():
            fits[label] = frozen(X, Y, post, v, c["frz_gy"], start)
        out[tau] = {
            k: [minority_slope_error(b * sy / sx, truth), ok]
            for k, (b, ok) in fits.items()
        }
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(out, allow_nan=False))
    tmp.replace(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="Fit one clean sample")
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()
    (HERE.parent / "output" / "full").mkdir(parents=True, exist_ok=True)
    tasks = [(i, j, "full") for j in range(500) for i in range(5)]
    if args.smoke:
        tasks = tasks[:1]
    t = time.time()
    with ProcessPoolExecutor(args.jobs) as pool:
        futures = [pool.submit(run, task) for task in tasks]
        for count, f in enumerate(as_completed(futures), 1):
            f.result()
            if count % 10 == 0:
                print(count, len(tasks), round(time.time() - t, 1), flush=True)
