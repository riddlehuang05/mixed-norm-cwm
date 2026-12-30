"""Separated Gaussian model: sensitivity of the two exponent allocations."""

from pathlib import Path
import csv, math
from breakdown import solve_mn_pareto, solve_iso_gamma


def sensitivity(g, d):
    return (1 + g) ** (1 + d / 2) / math.sqrt(math.e * g)


def calculate():
    for tau in (0.85, 0.90):
        for p in (1, 3, 5, 8, 10, 15):
            a, b = solve_mn_pareto(p, tau)
            g = solve_iso_gamma(p, tau)
            m = sensitivity(a, p) * sensitivity(b, 1)
            i = sensitivity(g, p) * sensitivity(g, 1)
            yield [tau, p, a, b, m, i, 100 * (1 - m / i) if p > 1 else 0.0]


if __name__ == "__main__":
    dest = Path(__file__).resolve().parents[1] / "output" / "sensitivity.csv"
    dest.parent.mkdir(exist_ok=True)
    with dest.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "efficiency",
                "dimension",
                "gamma_x",
                "gamma_y",
                "mixed",
                "isotropic",
                "reduction_percent",
            ]
        )
        w.writerows(calculate())
    print(dest)
