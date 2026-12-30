"""Calibrate the Joint-t comparator in Table 1 under the Gaussian model."""
from math import gamma, exp, inf
from scipy.integrate import quad
from scipy.optimize import brentq


def calibrate(p, target):
    shape = (p + 5) / 2
    if target <= (shape - 2) / (shape - 1):
        return None

    def moments(nu):
        def integral(k):
            def integrand(x):
                return x ** (shape - 1) * exp(-x) / (2 * x + nu) ** k
            return quad(integrand, 0, inf, epsabs=1e-13, epsrel=1e-12)[0] / gamma(shape)
        j, k = integral(1), integral(2)
        return j * j / k, 1 / (2 * j)

    nu = brentq(lambda v: moments(v)[0] - target, 0, 100)
    return nu, moments(nu)[1]


if __name__ == "__main__":
    print("efficiency,dimension,nu,ges")
    for target in (0.85, 0.90):
        for p in (1, 3, 5, 8, 10, 15):
            result = calibrate(p, target)
            print(f"{target},{p}," + ("NA,NA" if result is None else "%.12f,%.12f" % result))
