"""
Robustness checks on the accepted encounters of run_study.py.

    python studies/human-control-window/robustness.py          # ~1 h on 20 cores

Run train_predictor.py with --replica 1 and --replica 2 first, and run_study.py
for the main results. This script reuses the 1000 accepted encounters in
results/encounters.csv and adds:

1. Other alert designs on the same encounters: the learned predictor trained
   with two other seeds (L45b, L45c) and perfect knowledge of the intruder's
   intent (O45), the upper bound for any predictor.
2. The proposed maneuver: the window when the operator can only approve the
   monitor's standard breakout, instead of the best of three maneuvers chosen
   with hindsight.
3. Window gain in seconds between designs, and the largest W_req at which each
   design still passes alpha = 0.05, on the point estimate and on the lower
   95% Wilson bound.
4. Nuisance alerts of the extra designs on the seed-2027 sample.

Outputs (in this folder)
  results/robustness_results.txt     every number quoted from this script
  results/robustness.csv             one row per accepted encounter
  results/robustness_nuisance.csv    one row per encounter that keeps well clear
"""

import os
import sys
from multiprocessing import Pool

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import run_study as rs  # noqa: E402

EXTRA = ("L45b", "L45c", "O45")
PROPOSED = "breakout"            # the monitor's standard recovery
BASE = ("H45", "I45", "L45")     # designs whose window is recomputed for the proposed maneuver
ALPHA = 0.05
W_GRID = np.round(np.arange(0.0, 45.01, 0.5), 2)


def robust_eval(row):
    """Windows of the extra designs, and of the base designs with the proposed maneuver only."""
    own, intr = rs.build(row["params"], row["pre_s"])
    t_wc = row["t_wc"]
    oracle = rs.CommandOracle(own, intr, t_wc)
    out = dict(idx=row["idx"], kind=row["kind"])
    for d in EXTRA:
        t_a = rs.alert_onset(own, intr, d)
        best = None
        if t_a is not None:
            for m in rs.MANEUVERS:
                t = oracle.latest_command(t_a, m)
                if t is not None and (best is None or t > best):
                    best = t
        out[f"t_alert_{d}"] = t_a
        out[f"W_{d}"] = best - t_a if best is not None else 0.0
    for d in BASE:
        t_a = row[f"t_alert_{d}"]
        t = oracle.latest_command(t_a, PROPOSED) if t_a is not None else None
        out[f"Wp_{d}"] = t - t_a if t is not None else 0.0
    return out


def lower_wilson(k, n, z=1.96):
    return rs.wilson_k(k, n, z)[0] / 100.0


def max_wreq(w, use_bound):
    """Largest W_req on the grid at which the share with W >= W_req is at least 1 - alpha."""
    n, best = len(w), None
    for x in W_GRID:
        k = int(np.sum(w >= x - 1e-9))
        p = lower_wilson(k, n) if use_bound else k / n
        if p >= 1 - ALPHA:
            best = x
    return best


def main():
    rows = rs.load_rows(os.path.join(HERE, "results", "encounters.csv"))
    procs = max(1, (os.cpu_count() or 2) - 2)
    with Pool(procs, initializer=rs._worker_init) as pool:
        extra = pool.map(robust_eval, rows, chunksize=4)
    by_idx = {e["idx"]: e for e in extra}
    n = len(rows)
    W = {d: np.array([r[f"W_{d}"] for r in rows]) for d in ("H45", "H30", "I45", "L45")}
    for d in EXTRA:
        W[d] = np.array([by_idx[r["idx"]][f"W_{d}"] for r in rows])
    Wp = {d: np.array([by_idx[r["idx"]][f"Wp_{d}"] for r in rows]) for d in BASE}
    kinds = np.array([r["kind"] for r in rows])
    ref = rs.W_REQ_REF

    lines = [f"[Robustness] same {n} accepted encounters as run_study.py; W_req = {ref} s unless stated"]
    for d in ("H45", "I45", "L45") + EXTRA:
        k = int(np.sum(W[d] >= ref - 1e-9))
        lo, hi = rs.wilson_k(k, n)
        censored = sum(1 for r in rows if by_idx[r["idx"]].get(f"t_alert_{d}") == 0.0) if d in EXTRA else 0
        pat = 100 * np.mean(W[d][kinds == "pattern"] >= ref - 1e-9)
        lines.append(f"  {d} ({rs.DESIGN_LABELS[d]}): {100 * k / n:.1f}% (95% CI {lo:.1f}-{hi:.1f}%), "
                     f"pattern {pat:.1f}%, median W_avail {np.median(W[d]):.1f} s, no window {100 * np.mean(W[d] <= 0):.1f}%"
                     + (f", alert on at the start in {censored}" if d in EXTRA else ""))
    learned = [100 * np.mean(W[d] >= ref - 1e-9) for d in ("L45", "L45b", "L45c")]
    lines.append(f"  learned predictor over three training seeds: {', '.join(f'{x:.1f}%' for x in learned)} "
                 f"(mean {np.mean(learned):.1f}%, range {max(learned) - min(learned):.1f} points)")

    lines.append("  window gain in seconds (same encounters):")
    for a, b in (("I45", "H45"), ("L45", "I45"), ("O45", "L45")):
        g = W[a] - W[b]
        moved = np.abs(g) > 1e-6
        lines.append(f"     {a} - {b}: mean {g.mean():+.1f} s, median over encounters that change "
                     f"{np.median(g[moved]):+.1f} s ({int(moved.sum())} change, {int((g > 1e-6).sum())} gain, "
                     f"{int((g < -1e-6).sum())} lose); pattern traffic mean {g[kinds == 'pattern'].mean():+.1f} s")

    lines.append(f"  proposed maneuver only ({PROPOSED}), against the best of three chosen with hindsight:")
    for d in BASE:
        k = int(np.sum(Wp[d] >= ref - 1e-9))
        lo, hi = rs.wilson_k(k, n)
        lines.append(f"     {d}: {100 * k / n:.1f}% (95% CI {lo:.1f}-{hi:.1f}%) against "
                     f"{100 * np.mean(W[d] >= ref - 1e-9):.1f}%, median W_avail {np.median(Wp[d]):.1f} s "
                     f"against {np.median(W[d]):.1f} s, no window {100 * np.mean(Wp[d] <= 0):.1f}%")

    lines.append(f"  largest W_req at which the design passes alpha = {ALPHA} (point estimate / lower 95% bound):")
    for d in ("H45", "H30", "I45", "L45") + EXTRA:
        a, b = max_wreq(W[d], False), max_wreq(W[d], True)
        fmt = lambda x: "never" if x is None else f"{x:.1f} s"  # noqa: E731
        lines.append(f"     {d}: {fmt(a)} / {fmt(b)}")

    rs.write_csv([by_idx[r["idx"]] for r in rows], os.path.join(HERE, "results", "robustness.csv"))
    with open(os.path.join(HERE, "results", "robustness_results.txt"), "w", encoding="utf8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)

    nres = rs.run_nuisance(rs.N_NUISANCE, procs, designs=["L45"] + list(EXTRA))
    lines += [s.replace(rs.NUISANCE_TAG, "  [nuisance alerts, extra designs]", 1)
              for s in rs.report_nuisance(nres, designs=["L45"] + list(EXTRA))]
    rs.write_csv(nres["rows"], os.path.join(HERE, "results", "robustness_nuisance.csv"))
    with open(os.path.join(HERE, "results", "robustness_results.txt"), "w", encoding="utf8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
