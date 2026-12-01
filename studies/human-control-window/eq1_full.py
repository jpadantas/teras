"""
Evaluate the control window criterion with a distribution of human response times.

    python studies/human-control-window/eq1_full.py

The main study compares each encounter's window W_avail with one value,
W_req = 10.5 s. The criterion of the paper asks instead for the probability,
over situations and people, that W_avail >= W_req. Published detect-and-avoid
studies give means and one percentile of remote-pilot response times, not the
whole distribution, so this script uses lognormal response times whose 80th
percentile is 10.5 s (remote pilots sent a maneuver within 10 s of a warning in
80% of flight-test cases) and whose coefficient of variation ranges over
CVS. A slower variant sets the mean to 11.9 s instead, the slowest mean time
from a warning to the first maneuver upload in the simulator study of Fern et
al. (2017). For each design, the share is the mean over encounters of
P(W_req <= W_avail), with a 95% bootstrap interval over encounters.

Inputs: the encounter files written by run_study.py and robustness.py.
Output: results/eq1_results.txt
"""

import csv
import os

import numpy as np
from scipy.stats import lognorm, norm

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
P80_S = 10.5
SLOW_MEAN_S = 11.9
CVS = (0.3, 0.45, 0.6)
N_BOOT = 10000
SAMPLES = [  # (label, file, designs)
    ("simulation", "encounters.csv", ("H45", "H30", "I45", "L45")),
    ("simulation", "robustness.csv", ("O45",)),
    ("real traffic, KBTP 2022", "tartan2022_encounters.csv", ("H45", "I45", "L45", "O45")),
    ("real traffic, TrajAir", "trajair_encounters.csv", ("H45", "I45", "L45", "R45", "O45")),
]


def response_time(cv, slow=False):
    """Lognormal with the given coefficient of variation and 80th percentile P80_S (or mean SLOW_MEAN_S)."""
    sigma = np.sqrt(np.log(1.0 + cv ** 2))
    if slow:
        median = SLOW_MEAN_S / np.exp(sigma ** 2 / 2)
    else:
        median = P80_S / np.exp(norm.ppf(0.8) * sigma)
    return lognorm(s=sigma, scale=median)


def share(w, dist, rng):
    p = dist.cdf(np.asarray(w, float))
    boot = p[rng.integers(0, len(p), (N_BOOT, len(p)))].mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return 100 * p.mean(), 100 * lo, 100 * hi


def main():
    lines = ["[Criterion with a distribution of response times]",
             f"  W_req lognormal, 80th percentile {P80_S} s; bootstrap 95% interval over encounters ({N_BOOT} resamples)",
             "  pass = lower bound >= 95%"]
    for slow in (False, True):
        for cv in CVS:
            d = response_time(cv, slow)
            lines.append(f"  {'slow, ' if slow else ''}CV {cv:.2f}: median {d.median():.1f} s, mean {d.mean():.1f} s, "
                         f"80th {d.ppf(0.8):.1f} s, 90th {d.ppf(0.9):.1f} s, 99th {d.ppf(0.99):.1f} s")
    for label, fname, designs in SAMPLES:
        path = os.path.join(RES, fname)
        if not os.path.exists(path):
            continue
        rows = list(csv.DictReader(open(path, encoding="utf8")))
        lines.append(f"  {label} ({fname}, {len(rows)} encounters)")
        for des in designs:
            col = f"W_{des}"
            if col not in rows[0]:
                continue
            w = [float(r[col]) for r in rows]
            for slow in (False, True):
                parts = []
                for cv in CVS:
                    m, lo, hi = share(w, response_time(cv, slow), np.random.default_rng(0))
                    parts.append(f"CV {cv:.2f} {m:.1f}% ({lo:.1f}-{hi:.1f}) {'pass' if lo >= 95.0 else 'fail'}")
                lines.append(f"     {des}{' slow' if slow else ''}: " + "; ".join(parts))
    out = os.path.join(RES, "eq1_results.txt")
    with open(out, "w", encoding="utf8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
