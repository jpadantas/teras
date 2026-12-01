"""
Train the learned intruder predictor used by the L45 alert design.

    python studies/human-control-window/train_predictor.py           # ~30 min
    HCW_TRAJAIR_SMOOTH_S=5 python studies/human-control-window/train_predictor.py --real

With --real the same network is trained on real tracks: the KBTP tracks of
2022 from TartanAviation (results/kbtp2022_tracks.npz, built by
trajair_tracks.py), and tested on the TrajAir tracks of 2020 and 2021
(results/trajair_tracks.npz), so training and test traffic do not overlap in
time. It writes results/intruder_mlp_real.npz and predictor_real_results.txt.

The predictor (teras.predictors.MLPTrajectoryPredictor) maps the intruder's
last 10 s of track to its displacement 2.5 to 45 s ahead. It is trained on
intruder tracks drawn from the same traffic model as the study (pattern
traffic, straight-in approaches and crossings), with seeds disjoint from the
study's, and tested on a third seed. Because training and test traffic come
from the same generator, the result is a best case for a learned predictor:
it shows what a good prediction model can do to the control window, not how
well a model trained on real traffic would do.

Outputs (in this folder)
  results/intruder_mlp.npz           network weights
  results/predictor_results.txt      training set size and prediction errors
"""

import os
import sys

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")   # small matrices: threads only add overhead
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, REPO)
sys.path.insert(0, HERE)

from teras.predictors import (  # noqa: E402
    ConstantVelocityPredictor, MLPTrajectoryPredictor, OUTPUT_TIMES_S, track_features, track_targets,
)
from teras.traffic_pattern import TrafficPatternGenerator  # noqa: E402
from run_study import AIRFIELD, DT, DURATION_S, _crossing, sample_params  # noqa: E402

TRAIN_SEED, TEST_SEED = 7, 8           # the study itself uses seed 2026
N_TRAIN_TRACKS, N_TEST_TRACKS = 4000, 1000
SAMPLE_EVERY_S = 1.0
EPOCHS = 40
WEIGHTS = os.path.join(HERE, "results", "intruder_mlp.npz")
REPORT = os.path.join(HERE, "results", "predictor_results.txt")


def intruder_track(p):
    """Full intruder track of one sampled encounter (not cut at the ownship's touchdown)."""
    n = int(DURATION_S / DT)
    if p["kind"] == "crossing":
        return _crossing(p, n, 0.0)
    return TrafficPatternGenerator(AIRFIELD).simulate_trajectory(p["intr_leg"], p["intr_off"], p["intr_kt"],
                                                               DURATION_S, DT)


def dataset(seed, n_tracks):
    rng = np.random.default_rng(seed)
    X, Y, kinds = [], [], []
    step = int(round(SAMPLE_EVERY_S / DT))
    for _ in range(n_tracks):
        p = sample_params(rng)
        tr = intruder_track(p)
        for i in range(0, len(tr), step):
            y = track_targets(tr, i, DT)
            if y is None:
                break
            X.append(track_features(tr, i, DT))
            Y.append(y)
            kinds.append(p["kind"])
    return np.array(X), np.array(Y), np.array(kinds)


REAL_EVERY_S = 10.0          # one training sample every 10 s of real track
REAL_DT = 0.5                # state step, so that 2.5 s horizons and 2 s lags fall on samples
REAL_MAX_HEIGHT_FT = 6000.0  # drop high overflights, which never meet the pattern


def real_dataset(path):
    """Features and targets from real tracks (see trajair_tracks.load_tracks), one sample every REAL_EVERY_S."""
    import trajair_tracks as tt
    X, Y = [], []
    step = int(round(REAL_EVERY_S / REAL_DT))
    for trk in tt.load_tracks(path):
        tr = tt.to_states(trk, 0.0, int(trk[-1, 0] / REAL_DT) + 1, REAL_DT)
        for i in range(0, len(tr), step):
            if tr[i].z > REAL_MAX_HEIGHT_FT:
                continue
            y = track_targets(tr, i, REAL_DT)
            if y is None:
                break
            X.append(track_features(tr, i, REAL_DT))
            Y.append(y)
    return np.array(X), np.array(Y)


def main_real():
    train = os.path.join(HERE, "results", "kbtp2022_tracks.npz")
    test = os.path.join(HERE, "results", "trajair_tracks.npz")
    weights = WEIGHTS.replace(".npz", "_real.npz")
    report = os.path.join(HERE, "results", "predictor_real_results.txt")
    Xtr, Ytr = real_dataset(train)
    Xte, Yte = real_dataset(test)
    print(f"train samples {len(Xtr)}, test samples {len(Xte)}", flush=True)
    model = MLPTrajectoryPredictor.fit(Xtr, Ytr, hidden=(128, 128), epochs=EPOCHS, batch=2048, lr=3e-3,
                                       seed=0, verbose=True)
    model.save(weights)
    sim = MLPTrajectoryPredictor.load(WEIGHTS)
    rows = [("straight line", cv_targets(Xte)), ("trained in simulation", sim._forward(Xte)),
            ("trained on real tracks", model._forward(Xte))]
    lines = [f"[Learned intruder predictor trained on real tracks] MLP 21-128-128-54 (tanh), {EPOCHS} epochs",
             f"  train: KBTP 2022 (TartanAviation), {len(Xtr)} samples, one every {REAL_EVERY_S:.0f} s "
             f"below {REAL_MAX_HEIGHT_FT:.0f} ft, velocity averaged over {os.environ.get('HCW_TRAJAIR_SMOOTH_S', '1')} s",
             f"  test: TrajAir 2020-2021, {len(Xte)} samples",
             "  horizontal error on the test set, ADE over 2.5-45 s / FDE at 45 s (ft):"]
    for name, Yhat in rows:
        a, f = errors(Yte, Yhat)
        lines.append(f"     {name:24s} {a:6.0f} / {f:6.0f}")
    with open(report, "w", encoding="utf8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))


def cv_targets(X):
    """Straight-line displacements for the same samples (features 3:6 are the velocity)."""
    t = np.asarray(OUTPUT_TIMES_S)
    return (X[:, None, 3:6] * t[None, :, None]).reshape(len(X), -1)


def errors(Y, Yhat):
    """Mean horizontal error over all horizons (ADE) and at 45 s (FDE), in ft."""
    d = np.linalg.norm((Y - Yhat).reshape(len(Y), -1, 3)[:, :, :2], axis=2)
    return d.mean(), d[:, -1].mean()


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", action="store_true", help="train on real KBTP tracks, test on TrajAir")
    ap.add_argument("--replica", type=int, default=0,
                    help="0 = main model; k > 0 trains with other data and initialization seeds "
                         "and writes intruder_mlp_s<k>.npz and predictor_results_s<k>.txt")
    args = ap.parse_args()
    if args.real:
        main_real()
        return
    k = args.replica
    train_seed, init_seed = TRAIN_SEED + 10 * k, k
    weights = WEIGHTS if k == 0 else WEIGHTS.replace(".npz", f"_s{k}.npz")
    report = REPORT if k == 0 else REPORT.replace(".txt", f"_s{k}.txt")
    Xtr, Ytr, _ = dataset(train_seed, N_TRAIN_TRACKS)
    Xte, Yte, kte = dataset(TEST_SEED, N_TEST_TRACKS)
    print(f"train samples {len(Xtr)}, test samples {len(Xte)}", flush=True)
    model = MLPTrajectoryPredictor.fit(Xtr, Ytr, hidden=(128, 128), epochs=EPOCHS, batch=2048, lr=3e-3,
                                       seed=init_seed, verbose=True)
    os.makedirs(os.path.dirname(weights), exist_ok=True)
    model.save(weights)
    Yml = model._forward(Xte)
    Ycv = cv_targets(Xte)
    lines = [f"[Learned intruder predictor] MLP 21-128-128-54 (tanh), numpy, Adam, {EPOCHS} epochs",
             f"  train: seed {train_seed} (initialization seed {init_seed}), {N_TRAIN_TRACKS} tracks, "
             f"{len(Xtr)} samples (one per second); "
             f"test: seed {TEST_SEED}, {N_TEST_TRACKS} tracks, {len(Xte)} samples",
             "  input: current position and velocity, displacement from 2, 4, 6, 8, 10 s ago; "
             "output: displacement 2.5 to 45 s ahead",
             "  horizontal error on the test set, ADE over 2.5-45 s / FDE at 45 s (ft):"]
    for name, sel in [("all", np.ones(len(kte), bool))] + [(k, kte == k) for k in
                                                           ("pattern", "straight-in", "crossing")]:
        a_cv, f_cv = errors(Yte[sel], Ycv[sel])
        a_ml, f_ml = errors(Yte[sel], Yml[sel])
        lines.append(f"     {name:11s} straight line {a_cv:6.0f} / {f_cv:6.0f}   learned {a_ml:6.0f} / {f_ml:6.0f}")
    with open(report, "w", encoding="utf8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    # sanity check: the interface reproduces the batch prediction
    rng = np.random.default_rng(TEST_SEED)
    tr = intruder_track(sample_params(rng))
    a = model.predict(tr, 100, DT, np.asarray(OUTPUT_TIMES_S))
    b = tr[100].pos + model.predict_offsets(track_features(tr, 100, DT))
    assert np.allclose(a, b)
    assert np.allclose(ConstantVelocityPredictor().predict(tr, 100, DT, [1.0]), tr[100].pos + tr[100].vel)


if __name__ == "__main__":
    main()
