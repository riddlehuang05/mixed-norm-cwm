"""Collect simulate.py outputs, keeping every replication and optimizer flag."""

from pathlib import Path
import json, sys
import numpy as np
from scipy.stats import wilcoxon

here = Path(__file__).resolve().parent
root = here.parent
sys.path.insert(0, str(here.parent))
from simulation_tables import METHODS, SCENARIOS

names = [k for k, _, _ in METHODS]


def collect(d):
    out = []
    for i, case in enumerate(SCENARIOS):
        runs = []
        for j in range(500):
            r = json.loads((d / f"{i}_{j:04}.json").read_text())
            if (r["scenario"], r["rep"], r["seed"]) != (
                case,
                j,
                6190000 + 10000 * i + j,
            ):
                raise ValueError((case, j))
            runs.append(r)
        for t in ["0.85", "0.9"]:
            record = dict(
                scenario=case,
                target_are=float(t),
                n_seeds=len(runs),
                seeds=[r["seed"] for r in runs],
                screen=[r["screen"] for r in runs],
                raw_l2={},
                convergence={},
                summary={},
            )
            for k in names:
                x = np.array([r[t][k][0] for r in runs])
                if not np.isfinite(x).all() or (x < 0).any():
                    raise ValueError((case, k))
                delta = x - np.array([r[t]["Iso-gamma"][0] for r in runs])
                record["raw_l2"][k] = x.tolist()
                record["convergence"][k] = [r[t][k][1] for r in runs]
                record["summary"][k] = dict(
                    mean_l2=x.mean(),
                    median_l2=np.median(x),
                    rmse=np.sqrt(np.mean(x * x)),
                    mcse=x.std(ddof=1) / np.sqrt(len(x)),
                    mean_difference_vs_iso=delta.mean(),
                    paired_se=delta.std(ddof=1) / np.sqrt(len(x)),
                    wilcoxon_two_sided_vs_iso=float(wilcoxon(delta).pvalue)
                    if np.any(delta)
                    else None,
                )
            out.append(record)
    return dict(
        calibrations=json.loads((here / "calibration.json").read_text()), results=out
    )


if __name__ == "__main__":
    d = Path(sys.argv[1]) if len(sys.argv) > 1 else root / "output/full"
    dest = d.parent / "simulation.json"
    dest.write_text(json.dumps(collect(d), allow_nan=False))
    print(dest)
