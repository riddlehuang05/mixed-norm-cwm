"""Deterministic generator for the 120-cell free-all-slopes equal-ARE breakdown grid (Table S4)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from scipy.integrate import quad
from scipy.optimize import brentq


def log_are_d(g: float, d: int) -> float:
    return 0.5 * (d + 2.0) * math.log(1.0 + 2.0 * g) - (d + 2.0) * math.log(1.0 + g)


def solve_iso_gamma(p: int, tau: float) -> float:
    target = math.log(tau)
    return float(
        brentq(lambda g: log_are_d(g, p) + log_are_d(g, 1) - target, 1e-12, 2.0)
    )


def solve_mn_pareto(p: int, tau: float) -> tuple[float, float]:
    L = -math.log(tau)
    m = p + 2.0

    def z_from_s(s: float) -> tuple[float, float]:
        zx = math.sqrt(max(0.0, 1.0 - math.exp(-2.0 * s * L / m)))
        zy = math.sqrt(max(0.0, 1.0 - math.exp(-2.0 * (1.0 - s) * L / 3.0)))
        return zx, zy

    def foc(s: float) -> float:
        zx, zy = z_from_s(s)
        return (1.0 + zx) * (m * zx - 1.0) / (2.0 * m * zx * zx) - (1.0 + zy) * (
            3.0 * zy - 1.0
        ) / (6.0 * zy * zy)

    s_star = float(brentq(foc, 1e-9, 1.0 - 1e-9))
    zx, zy = z_from_s(s_star)
    return zx / (1.0 - zx), zy / (1.0 - zy)


def compute_s4_cell(
    p: int, pi: float, delta: float, a: float, b: float
) -> dict[str, float]:
    ry = 1.0 + b
    phi0 = 1.0 / math.sqrt(2.0 * math.pi)
    norm_phi = (2.0 * math.pi) ** (-b / (2.0 * ry)) * (ry ** (-1.0 / (2.0 * ry)))
    J_sep = norm_phi * ((pi**ry + (1.0 - pi) ** ry) ** (1.0 / ry))
    W = math.exp(-0.5 * p * math.log(1.0 + a))

    def c0_pow(y: float) -> float:
        v = pi * phi0 * math.exp(-0.5 * (y + 0.5 * delta) ** 2) + (
            1.0 - pi
        ) * phi0 * math.exp(-0.5 * (y - 0.5 * delta) ** 2)
        return v**ry

    integral, _ = quad(
        c0_pow, -12.0 - 0.5 * delta, 12.0 + 0.5 * delta, epsabs=1e-13, epsrel=1e-13
    )
    J = integral ** (1.0 / ry)
    M = W * J
    v0 = 1.0 + b
    A = (
        W
        * (((1.0 - pi) * phi0 / J_sep) ** b)
        * ((1.0 - pi) + pi * math.exp(-b * delta * delta / (2.0 * v0)))
        / math.sqrt(v0)
    )
    D = M - A
    P_max = (phi0 / J_sep) ** b
    P_att = (pi * phi0 / J_sep) ** b
    lb_k2 = D / (D + P_max) if D > 0.0 else 0.0
    ub_k2 = D / (D + P_att) if D > 0.0 else 0.0
    u_low = (2.0 ** (-b / ry)) * norm_phi
    P_gen = (phi0 / u_low) ** b
    r_gen = (1.0 + (pi / (1.0 - pi)) ** ry) ** (-b / ry)
    lb_gen = (1.0 - r_gen) * M / ((1.0 - r_gen) * M + P_gen)
    return {
        "lb_k2": lb_k2,
        "ub_k2": ub_k2,
        "lb_gen": lb_gen,
    }


def main(out_path: Path | None = None) -> None:
    root = Path(__file__).resolve().parents[1]
    p_list = [2, 3, 5, 10, 15, 25, 50, 100, 500, 1000]
    pi_list = [0.10, 0.20, 0.30, 0.40]
    delta_list = [0.5, 1.0, 2.0]
    tau = 0.85

    cells = []
    k2_strict_wins = 0
    gen_strict_wins = 0
    for p in p_list:
        gx, gy = solve_mn_pareto(p, tau)
        gi = solve_iso_gamma(p, tau)
        for pi in pi_list:
            for delta in delta_list:
                mn = compute_s4_cell(p, pi, delta, gx, gy)
                iso = compute_s4_cell(p, pi, delta, gi, gi)
                min_gap_pp = (mn["lb_k2"] - iso["ub_k2"]) * 100.0
                if mn["lb_k2"] > iso["ub_k2"]:
                    k2_strict_wins += 1
                if mn["lb_gen"] > iso["ub_k2"]:
                    gen_strict_wins += 1
                cells.append(
                    {
                        "p": p,
                        "pi": pi,
                        "delta_sep": delta,
                        "tau": tau,
                        "gamma_x_mn": round(gx, 8),
                        "gamma_y_mn": round(gy, 8),
                        "gamma_iso": round(gi, 8),
                        "mn_k2_lb_pct": round(mn["lb_k2"] * 100.0, 6),
                        "mn_k2_ub_pct": round(mn["ub_k2"] * 100.0, 6),
                        "mn_gen_lb_pct": round(mn["lb_gen"] * 100.0, 6),
                        "iso_k2_lb_pct": round(iso["lb_k2"] * 100.0, 6),
                        "iso_k2_ub_pct": round(iso["ub_k2"] * 100.0, 6),
                        "iso_gen_lb_pct": round(iso["lb_gen"] * 100.0, 6),
                        "min_gap_pp": round(min_gap_pp, 6),
                    }
                )

    out = {
        "grid_spec": {
            "p_values": p_list,
            "pi_values": pi_list,
            "delta_sep_values": delta_list,
            "tau": tau,
            "n_cells": len(cells),
        },
        "summary": {
            "k2_mn_lb_gt_iso_ub": k2_strict_wins,
            "gen_k_mn_lb_gt_iso_ub": gen_strict_wins,
            "n_cells": len(cells),
        },
        "cells": cells,
    }
    if out_path is None:
        out_path = root / "output" / "breakdown.json"
    out_path.parent.mkdir(exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(
        f"Wrote {out_path} ({len(cells)} cells, K2={k2_strict_wins}/120, genK={gen_strict_wins}/120)"
    )


if __name__ == "__main__":
    main()
