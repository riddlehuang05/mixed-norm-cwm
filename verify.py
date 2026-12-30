"""Check archived losses and table entries without fitting any models."""

import re, sys, tempfile
sys.dont_write_bytecode = True
from pathlib import Path

root = Path(__file__).resolve().parent
sys.path.insert(0, str(root / "src"))
import simulation_tables as gen

raw = gen.load_study(root / "data")
for t in (0.85, 0.9):
    for sc in gen.SCENARIOS:
        for k, _, _ in gen.METHODS:
            expected = list(
                range(
                    6190000 + 10000 * gen.SCENARIOS.index(sc),
                    6190500 + 10000 * gen.SCENARIOS.index(sc),
                )
            )
            if raw[t, sc]["seeds"] != expected:
                raise ValueError((t, sc, "seed mismatch"))
            v = raw[t, sc]["raw_l2"][k]
            if len(v) != 500:
                raise ValueError((t, sc, k))
a, b = [gen.compute_stats(raw, t) for t in (0.85, 0.9)]


def rows(s):
    return [
        re.findall(r"\d+\.\d{3}", line)
        for line in s.splitlines()
        if "&" in line and re.search(r"\d+\.\d{3}", line)
    ]


for f, s, n in [
    ("table_3", gen.render_table3(a), 10),
    ("table_s11", gen.render_si_table_s11(a, b), 18),
]:
    x = rows((root / "tables" / (f + ".tex")).read_text(encoding="utf8"))
    y = rows(s)
    if len(x) != n or x != y:
        raise ValueError((f, len(x), len(y), [(i, j) for i, j in zip(x, y) if i != j]))
    print(f, sum(map(len, x)), "numeric entries verified")
from sensitivity import calculate
import csv, json, math
import breakdown

with (root / "tables" / "sensitivity.csv").open() as fp:
    expected = list(csv.reader(fp))[1:]
for result, row in zip(calculate(), expected, strict=True):
    assert all(
        math.isclose(x, float(y), abs_tol=1e-8)
        for x, y in zip(result, row, strict=True)
    )
print("Sensitivity: 12 configurations verified")
with tempfile.TemporaryDirectory() as directory:
    destination = Path(directory) / "breakdown.json"
    breakdown.main(destination)
    computed = json.loads(destination.read_text())
reference = json.loads((root / "data" / "breakdown.json").read_text())
assert computed["summary"] == reference["summary"]
for u, v in zip(computed["cells"], reference["cells"], strict=True):
    for k in v:
        if isinstance(v[k], float):
            assert math.isclose(u[k], v[k], abs_tol=2e-6)
        else:
            assert u[k] == v[k]
print("Breakdown: 120 designs verified")
