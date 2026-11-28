"""Regression tests: the code must reproduce the committed results.

The full Monte Carlo takes several minutes, so a few encounters are
re-measured and the summary numbers are recomputed from
results/encounters.csv. If a test fails after a change to the simulator,
either the change is a bug or the study must be run again and its results
committed.
"""

import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from run_study import DESIGNS, MAIN, W_REQ_REF, evaluate, load_rows, share, wilson  # noqa: E402

ROWS = load_rows(os.path.join(HERE, "results", "encounters.csv"))
TEXT = open(os.path.join(HERE, "results", "control_window_results.txt"), encoding="utf8").read()


@pytest.mark.parametrize("k", [0, 1, 500, 999])
def test_encounter_is_reproduced(k):
    row = ROWS[k]
    out = evaluate((row["idx"], row["params"], None))
    assert out["status"] == "ok"
    keys = ["t_wc"] + [f"{q}_{d}" for d in DESIGNS for q in ("t_alert", "t_last", "W")]
    for key in keys:
        if row[key] is None:
            assert out[key] is None, key
        else:
            assert out[key] == pytest.approx(row[key], abs=1e-3), key
    for d in DESIGNS:
        assert out[f"maneuver_{d}"] == row[f"maneuver_{d}"]


@pytest.mark.parametrize("d", list(DESIGNS))
def test_summary_numbers_match_the_csv(d):
    w = [r[f"W_{d}"] for r in ROWS]
    lo, hi = wilson(w, W_REQ_REF)
    assert len(ROWS) == 1000
    assert (f"W_avail >= {W_REQ_REF} s (reference W_req): {share(w, W_REQ_REF):.1f}% "
            f"(95% CI {lo:.1f}-{hi:.1f}%)") in TEXT
    feasible = sum(r[f"t_last_{d}"] is not None for r in ROWS)
    assert f"some recovery still works at the alert: {feasible}/1000" in TEXT


def test_quoted_values():
    w = {d: np.array([r[f"W_{d}"] for r in ROWS]) for d in DESIGNS}
    assert share(w[MAIN], W_REQ_REF) == pytest.approx(73.5, abs=0.05)
    assert share(w[MAIN], 5) == pytest.approx(88.5, abs=0.05)
    assert share(w[MAIN], 25) == pytest.approx(39.2, abs=0.05)
    assert share(w["I45"], W_REQ_REF) == pytest.approx(93.6, abs=0.05)
    assert share(w["L45"], W_REQ_REF) == pytest.approx(99.5, abs=0.05)
    # projecting the own flight plan never removes meaningful control here
    a, b = w[MAIN] >= W_REQ_REF - 1e-9, w["I45"] >= W_REQ_REF - 1e-9
    assert (a & ~b).sum() == 0 and (~a & b).sum() == 201
    # the learned intruder prediction adds to the flight plan
    c = w["L45"] >= W_REQ_REF - 1e-9
    assert (~b & c).sum() == 60 and (b & ~c).sum() == 1


def test_nuisance_numbers_match_the_csv():
    import csv
    with open(os.path.join(HERE, "results", "nuisance.csv"), encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1000
    quoted = {"H45": 8.9, "H30": 5.7, "I45": 1.9, "L45": 2.2}
    for d in DESIGNS:
        rate = 100.0 * np.mean([int(r[f"alert_{d}"]) for r in rows])
        assert f"{d}: alert in {rate:.1f}%" in TEXT
        assert rate == pytest.approx(quoted[d], abs=0.05)


def test_robustness_numbers_match_the_csv():
    import csv
    with open(os.path.join(HERE, "results", "robustness.csv"), encoding="utf8") as f:
        rob = {int(r["idx"]): r for r in csv.DictReader(f)}
    assert len(rob) == 1000
    quoted = {"W_L45b": 99.5, "W_L45c": 99.5, "W_O45": 99.5,
              "Wp_H45": 66.2, "Wp_I45": 91.8, "Wp_L45": 97.9}
    for key, value in quoted.items():
        w = np.array([float(rob[int(r["idx"])][key]) for r in ROWS])
        assert share(w, W_REQ_REF) == pytest.approx(value, abs=0.05), key
    text = open(os.path.join(HERE, "results", "robustness_results.txt"), encoding="utf8").read()
    assert "L45: 25.5 s / 24.5 s" in text and "O45: 28.5 s / 26.5 s" in text


def test_shift_numbers_are_quoted():
    text = open(os.path.join(HERE, "results", "shift_w1.0_results.txt"), encoding="utf8").read()
    for d, value in {"H45": "87.4", "I45": "95.4", "L45": "97.6", "O45": "99.4"}.items():
        block = text.split(f"[{d}]")[1]
        assert f"(reference W_req): {value}%" in block.split("[")[0], d
    assert "L45 vs I45 at W_req = 10.5 s: 17 encounters gain meaningful control, 6 lose it" in text
    assert "seed 3026" in text and "L45: alert in 3.3%" in text


def test_shift_summary_is_reproduced_and_quoted():
    import shift_summary as ss
    text = open(os.path.join(HERE, "results", "shift_summary.txt"), encoding="utf8").read()
    data = [(name, *ss.load(tag)) for name, tag in ss.SAMPLES]
    for name, w, kinds in data:
        for line in ss.block(name, w, kinds):
            assert line in text, line
    for quoted in ("L45: 483/500 = 96.6% (95% CI 94.6-97.9%)", "L45: 971/1000 = 97.1% (95% CI 95.9-98.0%)",
                   "largest passing W_req 17.0 s / 13.5 s", "L45 - I45: mean +0.1 s, pattern traffic +1.2 s",
                   "O45: 995/1000 = 99.5% (95% CI 98.8-99.8%); largest passing W_req 29.5 s / 28.5 s"):
        assert quoted in text, quoted


def test_real_traffic_numbers_are_quoted():
    """Values quoted from the real-traffic runs (KBTP, TartanAviation 2022 and TrajAir)."""
    def read(name):
        return open(os.path.join(HERE, "results", name), encoding="utf8").read()
    text = read("tartan2022_results.txt")
    for quoted in ("18368 geometries sampled; 1189 lose well clear", "114 near the ground",
                   "36.2% (95% CI 33.3-39.2%)", "52.3% (95% CI 49.2-55.4%)",
                   "46.4% (95% CI 43.3-49.5%)", "98.9% (95% CI 98.0-99.4%)",
                   "L45 vs I45 at W_req = 10.5 s: 123 encounters gain meaningful control, 182 lose it",
                   "H45: alert in 19.0%", "I45: alert in 19.1%", "L45: alert in 25.5%", "O45: alert in 14.6%",
                   "L45 vs I45: 76 encounters alert only with L45, 12 only with I45"):
        assert quoted in text, quoted
    text = read("trajair_results.txt")
    for quoted in ("41.1% (95% CI", "56.5% (95% CI", "46.1% (95% CI", "98.1% (95% CI",
                   "H45: alert in 16.3%", "I45: alert in 16.9%", "L45: alert in 22.1%", "O45: alert in 12.6%"):
        assert quoted in text, quoted
    assert "straight line   1050 /   2569   learned   2061 /   4144" in read("kbtp2022_prediction.txt")
    assert "straight line   1000 /   2498   learned   1932 /   3903" in read("trajair_prediction.txt")
