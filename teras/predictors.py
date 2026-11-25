"""
Intruder trajectory predictors for the run-time safety monitor.

A predictor receives the intruder's tracked states up to now and returns its
predicted positions at future times. The monitor uses it in place of the
default straight-line (constant-velocity) projection when one is set in
``MonitorConfig.intr_predictor``.

- ConstantVelocityPredictor: straight-line projection (the default behaviour).
- KnownIntentPredictor: reads the intruder's actual future (an upper bound,
  as if the intruder broadcast its intent).
- MLPTrajectoryPredictor: a small multilayer perceptron, written in numpy,
  that maps a short track history to future displacements. ``fit`` trains it
  on example tracks; ``save``/``load`` keep the weights in an ``.npz`` file.

Interface: ``predict(track, index, dt, times)`` where ``track`` is a list of
``AircraftState`` sampled every ``dt`` seconds, ``index`` the current step and
``times`` an array of future times (s, > 0). Realistic predictors use only
``track[:index + 1]`` and never see the future; KnownIntentPredictor is the
exception, on purpose.
"""

from typing import List, Sequence

import numpy as np

from teras.traffic_pattern import AircraftState

HISTORY_LAGS_S = (2.0, 4.0, 6.0, 8.0, 10.0)            # past samples fed to the MLP (s)
OUTPUT_TIMES_S = tuple(2.5 * k for k in range(1, 19))  # predicted offsets, 2.5 to 45 s


class ConstantVelocityPredictor:
    """Straight-line projection along the current velocity."""

    def predict(self, track: List[AircraftState], index: int, dt: float, times: np.ndarray) -> np.ndarray:
        s = track[index]
        times = np.asarray(times, dtype=float)
        return s.pos[None, :] + s.vel[None, :] * times[:, None]


class KnownIntentPredictor:
    """Reads the intruder's actual future from its track: perfect knowledge of its intent.

    This is not a realistic predictor. It is the upper bound that any
    predictor can reach, as if the intruder broadcast its exact intended path.
    After the end of the track the last state is continued along its velocity.
    """

    def predict(self, track: List[AircraftState], index: int, dt: float, times: np.ndarray) -> np.ndarray:
        times = np.asarray(times, dtype=float)
        out = np.empty((len(times), 3))
        last = len(track) - 1
        for j, t in enumerate(times):
            k = index + int(round(t / dt))
            if k <= last:
                out[j] = track[k].pos
            else:
                s = track[last]
                out[j] = s.pos + s.vel * ((k - last) * dt)
        return out


def track_features(track: Sequence[AircraftState], index: int, dt: float) -> np.ndarray:
    """Feature vector of one track at one step.

    Current position (x, y, z) and velocity, and the displacement from each
    past sample in ``HISTORY_LAGS_S`` to now. Before the start of the track
    the first state is extrapolated backwards along its velocity.
    """
    s = track[index]
    first = track[0]
    feats = [s.x, s.y, s.z, s.vx, s.vy, s.vz]
    for lag in HISTORY_LAGS_S:
        k = index - int(round(lag / dt))
        if k >= 0:
            p = track[k].pos
        else:
            p = first.pos + first.vel * (k * dt)
        d = s.pos - p
        feats.extend(d.tolist())
    return np.asarray(feats, dtype=float)


def track_targets(track: Sequence[AircraftState], index: int, dt: float) -> np.ndarray:
    """Future displacements at ``OUTPUT_TIMES_S`` (None if the track ends too soon)."""
    s = track[index]
    out = []
    for tau in OUTPUT_TIMES_S:
        k = index + int(round(tau / dt))
        if k >= len(track):
            return None
        out.extend((track[k].pos - s.pos).tolist())
    return np.asarray(out, dtype=float)


class MLPTrajectoryPredictor:
    """Multilayer perceptron from a short track history to future displacements.

    Inputs and outputs are standardized. Hidden layers use tanh. Predictions
    between the output times are interpolated linearly from zero offset at
    t = 0, and continued along the last predicted velocity after 45 s.
    """

    def __init__(self, weights: List[np.ndarray], biases: List[np.ndarray],
                 x_mean, x_std, y_mean, y_std):
        self.weights = [np.asarray(w, dtype=float) for w in weights]
        self.biases = [np.asarray(b, dtype=float) for b in biases]
        self.x_mean, self.x_std = np.asarray(x_mean, float), np.asarray(x_std, float)
        self.y_mean, self.y_std = np.asarray(y_mean, float), np.asarray(y_std, float)
        self.out_times = np.asarray(OUTPUT_TIMES_S, dtype=float)

    # -- inference ---------------------------------------------------------
    def _forward(self, x: np.ndarray) -> np.ndarray:
        h = (x - self.x_mean) / self.x_std
        for w, b in zip(self.weights[:-1], self.biases[:-1]):
            h = np.tanh(h @ w + b)
        y = h @ self.weights[-1] + self.biases[-1]
        return y * self.y_std + self.y_mean

    def predict_offsets(self, features: np.ndarray) -> np.ndarray:
        """Displacements (n_out, 3) at ``OUTPUT_TIMES_S`` for one feature vector."""
        return self._forward(features[None, :])[0].reshape(-1, 3)

    def predict(self, track: List[AircraftState], index: int, dt: float, times: np.ndarray) -> np.ndarray:
        s = track[index]
        off = self.predict_offsets(track_features(track, index, dt))
        grid_t = np.concatenate(([0.0], self.out_times))
        grid = np.vstack((np.zeros(3), off))
        times = np.asarray(times, dtype=float)
        out = np.empty((len(times), 3))
        for j in range(3):
            out[:, j] = np.interp(times, grid_t, grid[:, j])
        late = times > grid_t[-1]
        if late.any():
            v_end = (grid[-1] - grid[-2]) / (grid_t[-1] - grid_t[-2])
            out[late] = grid[-1] + v_end[None, :] * (times[late] - grid_t[-1])[:, None]
        return s.pos[None, :] + out

    # -- training ----------------------------------------------------------
    @classmethod
    def fit(cls, X: np.ndarray, Y: np.ndarray, hidden=(128, 128), epochs: int = 60,
            batch: int = 512, lr: float = 1e-3, seed: int = 0, verbose: bool = False):
        """Train on features ``X`` (n, d) and target displacements ``Y`` (n, k) with Adam and MSE."""
        rng = np.random.default_rng(seed)
        x_mean, x_std = X.mean(0), X.std(0) + 1e-6
        y_mean, y_std = Y.mean(0), Y.std(0) + 1e-6
        Xn, Yn = (X - x_mean) / x_std, (Y - y_mean) / y_std
        sizes = [X.shape[1], *hidden, Y.shape[1]]
        W = [rng.normal(0, np.sqrt(1.0 / a), (a, b)) for a, b in zip(sizes[:-1], sizes[1:])]
        B = [np.zeros(b) for b in sizes[1:]]
        params = W + B
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        b1, b2, eps, step = 0.9, 0.999, 1e-8, 0
        n = len(Xn)
        for ep in range(epochs):
            rate = lr * 0.5 * (1 + np.cos(np.pi * ep / epochs))   # cosine decay
            order = rng.permutation(n)
            loss_sum = 0.0
            for i0 in range(0, n, batch):
                idx = order[i0:i0 + batch]
                xb, yb = Xn[idx], Yn[idx]
                acts = [xb]
                for w, b in zip(W[:-1], B[:-1]):
                    acts.append(np.tanh(acts[-1] @ w + b))
                out = acts[-1] @ W[-1] + B[-1]
                err = out - yb
                loss_sum += float((err ** 2).sum())
                g = 2.0 * err / len(idx)
                gW, gB = [None] * len(W), [None] * len(B)
                for layer in range(len(W) - 1, -1, -1):
                    gW[layer] = acts[layer].T @ g
                    gB[layer] = g.sum(0)
                    if layer > 0:
                        g = (g @ W[layer].T) * (1.0 - acts[layer] ** 2)
                step += 1
                for j, gr in enumerate(gW + gB):
                    m[j] = b1 * m[j] + (1 - b1) * gr
                    v[j] = b2 * v[j] + (1 - b2) * gr * gr
                    mh, vh = m[j] / (1 - b1 ** step), v[j] / (1 - b2 ** step)
                    params[j] -= rate * mh / (np.sqrt(vh) + eps)
            if verbose:
                print(f"  epoch {ep + 1}/{epochs}: mse {loss_sum / (n * Y.shape[1]):.5f}", flush=True)
        return cls(W, B, x_mean, x_std, y_mean, y_std)

    # -- persistence -------------------------------------------------------
    def save(self, path: str):
        arrays = {f"W{i}": w for i, w in enumerate(self.weights)}
        arrays.update({f"b{i}": b for i, b in enumerate(self.biases)})
        np.savez(path, x_mean=self.x_mean, x_std=self.x_std, y_mean=self.y_mean, y_std=self.y_std,
                 **arrays)

    @classmethod
    def load(cls, path: str):
        d = np.load(path)
        n = sum(1 for k in d.files if k.startswith("W"))
        return cls([d[f"W{i}"] for i in range(n)], [d[f"b{i}"] for i in range(n)],
                   d["x_mean"], d["x_std"], d["y_mean"], d["y_std"])
