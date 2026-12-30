"""Reconstruct Tables 3 and S11 from replicate losses."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np


METHODS = [
    ("MN-mild", r"\textsc{MN-mild}", r"\textsc{MN-mild}"),
    ("MN-opt", r"\textsc{MN-opt}", r"\textsc{MN-opt}"),
    ("MN-mod", r"\textsc{MN-mod}", r"\textsc{MN-mod}"),
    ("Iso-gamma", r"\textsc{Iso}-$\gamma$", r"\textsc{Iso}-$\gamma$"),
    ("CG-CWM*", r"\textsc{CG-CWM}\textsuperscript{*}", r"\textsc{CG-CWM}*"),
    ("Joint-t", r"\textsc{Joint}-$t$", r"\textsc{Joint}-$t$"),
    ("X-GMM+Huber", r"\textsc{X-GMM+Huber}", r"\textsc{X-GMM+Huber}"),
    ("MAD3-scr", r"\textsc{MAD3-scr}", r"\textsc{MAD3-scr}"),
    ("MCD99-scr", r"\textsc{MCD99-scr}", r"\textsc{MCD99-scr}"),
]

SCENARIOS = [
    "Clean_p8",
    "Bridge_p6",
    "Bridge_p8",
    "MinLev_p8_share15",
    "MinLev_p8_share20",
]

NON_MN_COMPARATORS = [
    "Iso-gamma",
    "CG-CWM*",
    "Joint-t",
    "X-GMM+Huber",
    "MAD3-scr",
    "MCD99-scr",
]


def load_study(results_dir: Path) -> dict[tuple[float, str], dict[str, Any]]:
    path = results_dir / "simulation.json"
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    by_key: dict[tuple[float, str], dict[str, Any]] = {}
    for entry in data["results"]:
        key = (float(entry["target_are"]), str(entry["scenario"]))
        by_key[key] = entry
    return by_key


def compute_stats(
    by_key: dict[tuple[float, str], dict[str, Any]], target_are: float
) -> dict[str, list[tuple[float, float]]]:
    stats: dict[str, list[tuple[float, float]]] = {}
    for m_key, _, _ in METHODS:
        row: list[tuple[float, float]] = []
        for sc in SCENARIOS:
            rec = by_key[(target_are, sc)]
            raw = np.asarray(rec["raw_l2"][m_key], dtype=np.float64)
            mean_val = float(np.mean(raw))
            med_val = float(np.median(raw))
            # Cross-check against stored summary fields
            s_rec = rec["summary"][m_key]
            assert abs(mean_val - float(s_rec["mean_l2"])) < 1e-12, (
                f"Mean mismatch for {(target_are, sc, m_key)}"
            )
            assert abs(med_val - float(s_rec["median_l2"])) < 1e-12, (
                f"Median mismatch for {(target_are, sc, m_key)}"
            )
            row.append((mean_val, med_val))
        stats[m_key] = row
    return stats


def fmt_cell(
    mean_val: float,
    med_val: float,
    bold_mean: bool = False,
    bold_med: bool = False,
) -> str:
    ms = f"{mean_val:.3f}"
    ds = f"{med_val:.3f}"
    if bold_mean:
        ms = rf"\textbf{{{ms}}}"
    if bold_med:
        ds = rf"\textbf{{{ds}}}"
    return f"{ms} ({ds})"


def render_table3(stats_85: dict[str, list[tuple[float, float]]]) -> str:
    # Compute column minima across all 9 methods (rounded display ties handled cleanly)
    n_sc = len(SCENARIOS)
    min_mean_col = [min(stats_85[m][j][0] for m, _, _ in METHODS) for j in range(n_sc)]
    min_med_col = [min(stats_85[m][j][1] for m, _, _ in METHODS) for j in range(n_sc)]

    # Worst across the 4 adversarial scenarios (indices 1..4)
    worst_map = {
        m: (
            max(stats_85[m][j][0] for j in range(1, n_sc)),
            max(stats_85[m][j][1] for j in range(1, n_sc)),
        )
        for m, _, _ in METHODS
    }
    min_worst_mean = min(v[0] for v in worst_map.values())
    min_worst_med = min(v[1] for v in worst_map.values())

    lines: list[str] = [
        r"% Table 3",
    ]
    for m_key, label_t3, _ in METHODS:
        cells = []
        for j in range(n_sc):
            mu, md = stats_85[m_key][j]
            cells.append(
                fmt_cell(
                    mu,
                    md,
                    bold_mean=(abs(mu - min_mean_col[j]) < 1e-12),
                    bold_med=(abs(md - min_med_col[j]) < 1e-12),
                )
            )
        wmu, wmd = worst_map[m_key]
        cells.append(
            fmt_cell(
                wmu,
                wmd,
                bold_mean=(abs(wmu - min_worst_mean) < 1e-12),
                bold_med=(abs(wmd - min_worst_med) < 1e-12),
            )
        )
        lines.append(f"{label_t3:<36s} & " + " & ".join(cells) + r" \\")

    from scipy.optimize import linprog

    matrix = np.array(
        [[stats_85[k][j][0] for k in NON_MN_COMPARATORS] for j in range(n_sc)]
    )
    lp = linprog(
        [0] * 6 + [1], np.c_[matrix[1:], -np.ones(4)], np.zeros(4), [[1] * 6 + [0]], [1]
    )
    if not lp.success:
        raise RuntimeError(lp.message)
    lp_cells = []
    lp_adv = []
    for j in range(n_sc):
        val = matrix[j] @ lp.x[:6]
        lp_cells.append(f"{val:.3f}")
        if j >= 1:
            lp_adv.append(val)
    lp_cells.append(f"{max(lp_adv):.3f}")
    lines.append(r"\midrule")
    lines.append(r"\textsc{LP-Mix} (6) & " + " & ".join(lp_cells) + r" \\")
    return "\n".join(lines)


def render_si_table_s11(
    stats_85: dict[str, list[tuple[float, float]]],
    stats_90: dict[str, list[tuple[float, float]]],
) -> str:
    mn_keys = {k for k, _, _ in METHODS}
    lines: list[str] = [
        r"% Table S11",
    ]
    for panel_label, stats in [
        (
            r"\multicolumn{6}{@{}l}{\textit{Panel A: $\mathrm{ARE}=0.85$ (500 samples per setting)}} \\",
            stats_85,
        ),
        (
            r"\multicolumn{6}{@{}l}{\textit{Panel B: $\mathrm{ARE}=0.90$ (500 samples per setting)}} \\",
            stats_90,
        ),
    ]:
        lines.append(panel_label)
        n_sc = len(SCENARIOS)
        # Bold lowest method by mean (matching unified mean (median) order)
        best_mn_mean = [min(stats[m][j][0] for m in mn_keys) for j in range(n_sc)]
        for m_key, _, label_si in METHODS:
            cells = []
            for j in range(n_sc):
                mu, md = stats[m_key][j]
                is_best_mn = (m_key in mn_keys) and (abs(mu - best_mn_mean[j]) < 1e-12)
                cells.append(fmt_cell(mu, md, bold_mean=is_best_mn, bold_med=False))
            lines.append(f"{label_si:<22s} & " + " & ".join(cells) + r" \\")
        lines.append(r"\midrule")
    return "\n".join(lines[:-1])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "data",
    )
    args = parser.parse_args()

    by_key = load_study(args.results_dir)
    stats_85 = compute_stats(by_key, 0.85)
    stats_90 = compute_stats(by_key, 0.90)

    print(render_table3(stats_85))
    print()
    print(render_si_table_s11(stats_85, stats_90))


if __name__ == "__main__":
    main()
