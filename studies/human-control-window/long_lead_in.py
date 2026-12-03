"""Encounters the main study rejects because no alert onset is observed.

run_study.py starts an encounter up to 90 s earlier when it begins inside
well clear or with an alert already on. In the main sample (seed 2026), 55
encounters still had an alert on at t = 0 after 90 s and 107 still began
inside well clear, so they were left out. This script draws the same
geometries again, finds those rejected encounters among the conflicts the
main study examined, and measures them with a lead-in of up to LONG_S
seconds. It reports their windows and the shares with the measured
encounters added to the 1000 of the main study, and with those still not
observed counted as no window at all.

Output: results/long_lead_in_results.txt and results/long_lead_in.csv

    python long_lead_in.py
    python long_lead_in.py --paired-only   # only the L45 vs I45 counts, from the CSV files

The paired counts are read back from the CSV files, so both commands give the
same lines.
"""

import csv
import os
import sys
from functools import partial
from multiprocessing import Pool

import numpy as np

import run_study as rs

HERE = os.path.dirname(os.path.abspath(__file__))
LONG_S = 300.0
LONG_PRE_ROLL = tuple(np.arange(0.0, LONG_S + 1e-9, 30.0))


def rejected_conflicts(processes):
    """The conflicts of the main sample that run_study.py rejected, with their status."""
    rng = np.random.default_rng(rs.SEED)
    batch = [rs.sample_params(rng) for _ in range(max(200, 8 * rs.N_TARGET))]   # run() draws one batch
    accepted = {r["idx"] for r in rs.load_rows(os.path.join(HERE, "results", "encounters.csv"))}
    last = max(accepted)   # run() stops at the 1000th accepted encounter, so later conflicts were never examined
    with Pool(processes, initializer=rs._worker_init) as pool:
        t_wcs = pool.map(rs.screen, batch[:last + 1], chunksize=16)
        todo = [(i, p, t) for i, (p, t) in enumerate(zip(batch, t_wcs)) if t is not None and i not in accepted]
        outs = pool.map(rs.evaluate, todo, chunksize=2)
        again = [(o["idx"], todo[k][1], None) for k, o in enumerate(outs) if o["status"] in ("censored", "inside")]
        status = {o["idx"]: o["status"] for o in outs}
        longer = pool.map(partial(rs.evaluate, pre_roll=LONG_PRE_ROLL), again, chunksize=1)
    assert len(accepted) == rs.N_TARGET
    return status, longer, len(batch), sum(t is not None for t in t_wcs)   # conflicts examined by run()


PAIRED_TAG = "  learned (L45) vs flight-plan (I45) alert at W_req"
RESULTS = os.path.join(HERE, "results", "long_lead_in_results.txt")


def paired_lines():
    """Encounters where L45 gives enough time and I45 does not, and the reverse, read from the CSV files."""
    from scipy.stats import binomtest
    main_rows = [(r["W_L45"], r["W_I45"]) for r in rs.load_rows(os.path.join(HERE, "results", "encounters.csv"))]
    with open(os.path.join(HERE, "results", "long_lead_in.csv"), encoding="utf8") as f:
        extra = [(float(r["W_L45"]), float(r["W_I45"])) for r in csv.DictReader(f) if r["status"] == "ok"]
    lines = []
    for name, rows in (("main sample", main_rows), ("measured rejected only", extra),
                       ("both", main_rows + extra)):
        ok = np.array(rows) >= rs.W_REQ_REF - 1e-9
        gain, loss = int((ok[:, 0] & ~ok[:, 1]).sum()), int((~ok[:, 0] & ok[:, 1]).sum())
        p = binomtest(gain, gain + loss).pvalue if gain + loss else 1.0
        lines.append(f"{PAIRED_TAG} = {rs.W_REQ_REF} s, {name} (N = {len(rows)}): "
                     f"{gain} gain, {loss} lose, exact McNemar p = {p:.2g}")
    return lines


def write_results(lines):
    with open(RESULTS, "w", encoding="utf8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    if "--paired-only" in sys.argv:   # redo only the paired counts from the CSV files, no new measurement
        with open(RESULTS, encoding="utf8") as f:
            lines = [ln for ln in f.read().splitlines() if not ln.startswith(PAIRED_TAG)]
        write_results(lines + paired_lines())
        return
    processes = max(1, (os.cpu_count() or 2) - 2)
    status, longer, n_sampled, n_conflict = rejected_conflicts(processes)
    main_rows = rs.load_rows(os.path.join(HERE, "results", "encounters.csv"))
    counts = {s: sum(v == s for v in status.values()) for s in ("ground", "inside", "censored", "changed")}
    lines = [f"[Long lead-in] seed {rs.SEED}; {n_sampled} geometries sampled; {n_conflict} lose well clear; "
             f"rejected by run_study.py: {counts['ground']} near the ground, {counts['inside']} inside well clear, "
             f"{counts['censored']} alerted from t = 0, {counts['changed']} other",
             f"  rerun with a lead-in of up to {LONG_S:.0f} s"]
    for first in ("censored", "inside"):
        group = [o for o in longer if status[o["idx"]] == first]
        ok = [o for o in group if o["status"] == "ok"]
        left = {s: sum(o["status"] == s for o in group) for s in ("inside", "censored", "ground", "changed")}
        lines.append(f"  [{first}] {len(group)} encounters: {len(ok)} measured, still not observed: "
                     + ", ".join(f"{k} {v}" for k, v in left.items()))
        if ok:
            pre = np.array([o["pre_s"] for o in ok])
            lines.append(f"     lead-in used: median {np.median(pre):.0f} s, max {pre.max():.0f} s")
        for d in rs.DESIGNS:
            w = np.array([o[f"W_{d}"] for o in ok])
            if not len(w):
                continue
            lines.append(f"     {d}: W_avail median {np.median(w):.1f} s, min {w.min():.1f} s; "
                         f">= {rs.W_REQ_REF} s in {int((w >= rs.W_REQ_REF - 1e-9).sum())}/{len(w)}")
    measured = [o for o in longer if o["status"] == "ok"]
    lines.append(f"  main sample plus the {len(measured)} measured encounters (N = {len(main_rows) + len(measured)}):")
    for d in rs.DESIGNS:
        w = np.array([r[f"W_{d}"] for r in main_rows] + [o[f"W_{d}"] for o in measured])
        lo, hi = rs.wilson(w, rs.W_REQ_REF)
        lines.append(f"     {d}: W_avail >= {rs.W_REQ_REF} s in {rs.share(w, rs.W_REQ_REF):.1f}% "
                     f"(95% CI {lo:.1f}-{hi:.1f}%)")
    alerted = [o for o in measured if status[o["idx"]] == "censored"]
    lines.append(f"  main sample plus the {len(alerted)} measured encounters that alerted from t = 0 "
                 f"(N = {len(main_rows) + len(alerted)}):")
    for d in rs.DESIGNS:
        w = np.array([r[f"W_{d}"] for r in main_rows] + [o[f"W_{d}"] for o in alerted])
        lo, hi = rs.wilson(w, rs.W_REQ_REF)
        lines.append(f"     {d}: W_avail >= {rs.W_REQ_REF} s in {rs.share(w, rs.W_REQ_REF):.1f}% "
                     f"(95% CI {lo:.1f}-{hi:.1f}%)")
    n_left = len(longer) - len(measured)
    lines.append(f"  as above, with the {n_left} encounters still not observed counted as W_avail = 0 "
                 f"(N = {len(main_rows) + len(longer)}):")
    for d in rs.DESIGNS:
        w = np.array([r[f"W_{d}"] for r in main_rows] + [o[f"W_{d}"] for o in measured] + [0.0] * n_left)
        lo, hi = rs.wilson(w, rs.W_REQ_REF)
        lines.append(f"     {d}: W_avail >= {rs.W_REQ_REF} s in {rs.share(w, rs.W_REQ_REF):.1f}% "
                     f"(95% CI {lo:.1f}-{hi:.1f}%)")
    keys = ["idx", "first_status", "status", "pre_s", "t_wc"] + [
        f"{q}_{d}" for d in rs.DESIGNS for q in ("t_alert", "t_last", "W")]
    with open(os.path.join(HERE, "results", "long_lead_in.csv"), "w", newline="", encoding="utf8") as f:
        wr = csv.writer(f)
        wr.writerow(keys)
        for o in longer:
            o = dict(o, first_status=status[o["idx"]])
            wr.writerow(["" if o.get(k) is None else (f"{o[k]:.3f}" if isinstance(o[k], float) else o[k])
                         for k in keys])
    write_results(lines + paired_lines())


if __name__ == "__main__":
    main()
