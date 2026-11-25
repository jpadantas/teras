"""Summary of the shifted-airfield runs (1.0 NM pattern) quoted in the paper.

Reads results/shift_w1.0_encounters.csv (seed 3026, new encounters) and
results/shift_w1.0_s2026_encounters.csv (seed 2026, the first run, which
reuses most random draws of the main sample), and writes
results/shift_summary.txt with, per sample and pooled: the share with enough
time at the reference W_req and its Wilson interval, the largest W_req that
passes at alpha = 0.05 (point estimate and lower bound), and the mean window
difference between designs.

    python studies/human-control-window/shift_summary.py
"""
import csv
import os
import sys

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import run_study as rs  # noqa: E402
from robustness import max_wreq  # noqa: E402

SAMPLES = (("seed 3026", "shift_w1.0"), ("seed 2026", "shift_w1.0_s2026"))
DESIGNS = ("H45", "I45", "L45", "O45")


def load(tag):
    with open(os.path.join(HERE, "results", f"{tag}_encounters.csv"), encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    w = {d: np.array([float(r[f"W_{d}"]) if r[f"W_{d}"] not in ("", "None") else 0.0 for r in rows])
         for d in DESIGNS}
    return w, np.array([r["kind"] for r in rows])


def block(name, w, kinds):
    n, ref = len(kinds), rs.W_REQ_REF
    lines = [f"  [{name}] N = {n}"]
    for d in DESIGNS:
        k = int(np.sum(w[d] >= ref - 1e-9))
        lo, hi = rs.wilson_k(k, n)
        lines.append(f"     {d}: {k}/{n} = {100 * k / n:.1f}% (95% CI {lo:.1f}-{hi:.1f}%); "
                     f"largest passing W_req {max_wreq(w[d], False):.1f} s / {max_wreq(w[d], True):.1f} s (lower bound)")
    pat = kinds == "pattern"
    for a, b in (("I45", "H45"), ("L45", "I45"), ("O45", "L45")):
        diff = w[a] - w[b]
        lines.append(f"     {a} - {b}: mean {diff.mean():+.1f} s, pattern traffic {diff[pat].mean():+.1f} s")
    return lines


def main():
    data = [(name, *load(tag)) for name, tag in SAMPLES]
    lines = [f"[Shifted airfield] pattern width 1.0 NM, W_req = {rs.W_REQ_REF} s, alpha = 0.05"]
    for name, w, kinds in data:
        lines += block(name, w, kinds)
    pooled = {d: np.concatenate([w[d] for _, w, _ in data]) for d in DESIGNS}
    lines += block("pooled", pooled, np.concatenate([k for _, _, k in data]))
    with open(os.path.join(HERE, "results", "shift_summary.txt"), "w", encoding="utf8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
