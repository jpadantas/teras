"""Tests for intruder trajectory predictors and their use by the run-time monitor."""

import numpy as np

from teras import EncounterSimulator, create_base_final_conflict
from teras.monitors import MonitorConfig
from teras.predictors import (
    ConstantVelocityPredictor, MLPTrajectoryPredictor, OUTPUT_TIMES_S, track_features, track_targets,
)


def test_constant_velocity_predictor_matches_default_projection():
    own, intr = create_base_final_conflict()
    base = EncounterSimulator(monitor_config=MonitorConfig(lookahead_s=45.0)).run(own, intr)
    plug = EncounterSimulator(monitor_config=MonitorConfig(lookahead_s=45.0, intr_predictor=ConstantVelocityPredictor())
                              ).run(own, intr)
    assert base.t_alert == plug.t_alert
    assert base.t_mon == plug.t_mon
    assert base.t_wc_actual == plug.t_wc_actual


def test_features_use_only_the_past():
    _, intr = create_base_final_conflict()
    f1 = track_features(intr, 200, 0.1)
    f2 = track_features(intr[:201], 200, 0.1)
    assert np.allclose(f1, f2)
    assert track_targets(intr, len(intr) - 2, 0.1) is None


def test_mlp_learns_a_straight_line_and_round_trips(tmp_path):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(2000, 21))
    t = np.asarray(OUTPUT_TIMES_S)
    Y = (X[:, None, 3:6] * t[None, :, None]).reshape(len(X), -1)   # displacement = velocity * t
    model = MLPTrajectoryPredictor.fit(X, Y, hidden=(32,), epochs=40, batch=256, lr=3e-3, seed=0)
    err = np.abs(model._forward(X) - Y).mean()
    err_mean_only = np.abs(Y.mean(0) - Y).mean()        # a model that ignores its input
    assert err < 0.2 * err_mean_only
    path = tmp_path / "mlp.npz"
    model.save(str(path))
    again = MLPTrajectoryPredictor.load(str(path))
    assert np.allclose(again._forward(X[:5]), model._forward(X[:5]))
