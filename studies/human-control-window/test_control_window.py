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
    quoted = {"H45": 7.8, "H30": 4.6, "I45": 0.0, "L45": 0.3}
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
    for quoted in ("10288 geometries sampled; 1171 lose well clear", "79 near the ground",
                   "72 alerted from t = 0", "real pattern 942, real other 58",
                   "40.1% (95% CI 37.1-43.2%)", "52.4% (95% CI 49.3-55.5%)",
                   "47.7% (95% CI 44.6-50.8%)", "99.0% (95% CI 98.2-99.5%)",
                   "L45 vs I45 at W_req = 10.5 s: 123 encounters gain meaningful control, 170 lose it",
                   "H45: alert in 5.7%", "I45: alert in 5.4%", "L45: alert in 17.2%", "O45: alert in 0.0%",
                   "L45 vs I45: 126 encounters alert only with L45, 8 only with I45"):
        assert quoted in text, quoted
    text = read("trajair_results.txt")
    for quoted in ("40.7% (95% CI", "55.1% (95% CI", "47.3% (95% CI", "98.9% (95% CI",
                   "H45: alert in 4.9%", "I45: alert in 4.7%", "L45: alert in 15.0%", "O45: alert in 0.0%"):
        assert quoted in text, quoted
    assert "straight line   1050 /   2569   learned   1969 /   3920" in read("kbtp2022_prediction.txt")
    assert "straight line   1000 /   2498   learned   1860 /   3730" in read("trajair_prediction.txt")
    tracks = read("real_traffic_tracks.txt")
    assert "kbtp2022_tracks tracks 26508 turned 8806 pattern 14058" in tracks
    assert "trajair_tracks tracks 3430 turned 1024" in tracks
    for quoted in ("hours 1812.5", "hours 250.5", "north 94.5%, westbound 97.9%, median height 1022 ft, "
                   "median distance 4477 ft"):
        assert quoted in tracks, quoted


def test_queue_numbers_are_quoted():
    """Values quoted from the review queue for agents (Sec. 3 of the paper)."""
    lines = open(os.path.join(HERE, "results", "queue_results.txt"), encoding="utf8").read().splitlines()
    for prefix, quoted in (("stay, 0 per minute", "T 30 s 77.7%"), ("stay, 1 per minute", "shortest deadline 90 s"),
                           ("stay, 2 per minute", "shortest deadline 180 s"), ("leave, 0 per minute", "T 30 s 77.6%"),
                           ("leave, 1 per minute", "shortest deadline 79 s"),
                           ("leave, 2 per minute", "shortest deadline 121 s"),
                           ("leave, 3 per minute", "shortest deadline 394 s"),
                           ("leave, 4 per minute", "shortest deadline none"),
                           ("idle reviewer", "CV 0.3 93.7%"), ("idle reviewer", "CV 1.0 81.7%")):
        assert any(ln.strip().startswith(prefix) and quoted in ln for ln in lines), (prefix, quoted)


def test_long_lead_in_numbers_are_quoted():
    """Values quoted for the encounters the main sample left out (App. A of the paper)."""
    text = open(os.path.join(HERE, "results", "long_lead_in_results.txt"), encoding="utf8").read()
    for quoted in ("1214 lose well clear", "50 near the ground, 107 inside well clear, 55 alerted from t = 0, 2 other",
                   "[censored] 55 encounters: 55 measured", "L45: W_avail median 25.1 s, min 9.4 s; >= 10.5 s in 53/55",
                   "[inside] 107 encounters: 57 measured, still not observed: inside 31, censored 19",
                   "L45: W_avail median 10.5 s, min 0.0 s; >= 10.5 s in 30/57",
                   "L45: W_avail >= 10.5 s in 96.9% (95% CI 95.8-97.8%)",
                   "L45: W_avail >= 10.5 s in 99.3% (95% CI 98.6-99.7%)",
                   "L45: W_avail >= 10.5 s in 92.8% (95% CI 91.1-94.1%)",
                   "main sample (N = 1000): 60 gain, 1 lose", "measured rejected only (N = 112): 0 gain, 29 lose",
                   "both (N = 1112): 60 gain, 30 lose, exact McNemar p = 0.0021"):
        assert quoted in text, quoted


def test_real_trained_predictor_and_criterion_are_quoted():
    """Values quoted for the predictor trained on real tracks (R45) and for the criterion with a spread of W_req."""
    def read(name):
        return open(os.path.join(HERE, "results", name), encoding="utf8").read()
    text = read("trajair_results.txt")
    for quoted in ("84.4% (95% CI 82.0-86.5%)", "R45: alert in 3.8%",
                   "R45 vs I45 at W_req = 10.5 s: 326 encounters gain meaningful control, 33 lose it"):
        assert quoted in text, quoted
    pred = read("predictor_real_results.txt")
    for quoted in ("526016 samples", "straight line              1051 /   2586",
                   "trained in simulation      1796 /   3590", "trained on real tracks      552 /   1289"):
        assert quoted in pred, quoted
    lines = read("eq1_results.txt").splitlines()
    for prefix, quoted in (("L45:", "CV 0.30 99.5% (99.1-99.9) pass"), ("L45 slow:", "CV 0.60 98.0% (97.5-98.3) pass"),
                           ("I45:", "CV 0.45 93.7% (92.1-95.1) fail"), ("H45:", "CV 0.60 80.9% (79.0-82.8) fail"),
                           ("I45:", "CV 0.60 63.4% (60.9-65.7) fail"), ("O45 slow:", "CV 0.60 98.0% (97.4-98.5) pass"),
                           ("R45:", "CV 0.60 88.7% (87.1-90.3) fail"), ("R45 slow:", "CV 0.60 82.1% (80.2-83.9) fail")):
        assert any(ln.strip().startswith(prefix) and quoted in ln for ln in lines), (prefix, quoted)
