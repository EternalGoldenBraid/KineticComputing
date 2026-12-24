"""Predicted-motion feedback for WP7.18: the predictor, its controls and the prediction log.

The predictor sees only the wind state s = (F, P) at the sphere and its time stamp: no pose, no tracker identity, no cue,
no future frames. `observe(t, F, P, theta)` consumes the state as it arrives; `forecast(h, dt)` returns the source it
expects over the next h steps, which the app rolls through the unchanged wind and sphere dynamics (`rollview`). The
forecast is a picture only and never reaches the live sphere.

`SourcePredictor` is a stand-in until Cairn's `WindTPC` lands (`make_predictor` is the one place to swap it): it recovers
the instantaneous source from the observed wind transition, u = (rho dP + gamma_s P + k_s F) / kappa, and forecasts it
decaying with a per-step factor a that it learns online by least mean squares on its own one-step source errors.
"""

import json
from pathlib import Path

import numpy as np

DT0 = 1 / 30  # the observation interval a is defined for


class SourcePredictor:
    version = "stub-ar1-1"

    def __init__(self, lr: float = 0.05, a0: float = 0.8, mode: str = "learn"):
        self.lr, self.a0, self.mode = lr, a0, mode  # mode: learn | frozen
        self.reset()

    def reset(self):
        self.a, self.t, self.u, self.F, self.err, self.n = self.a0, None, None, None, 0.0, 0

    def observe(self, t: float, F, P, theta) -> None:
        F, P = np.asarray(F, float), np.asarray(P, float)
        if self.t is None or t <= self.t:
            self.t, self.F = t, F
            return
        dt = t - self.t
        if theta.rho <= 0:  # first order: P is not a state, the rate comes from the observed force
            P = (F - self.F) / dt
        u_hat = (theta.rho * ((P - self._P) / dt if theta.rho > 0 and self.u is not None else 0.0) + theta.gamma_s * P + theta.k_s * F) / max(theta.kappa, 1e-6)
        if self.u is not None:
            e = u_hat - self.a ** (dt / DT0) * self.u
            self.err = 0.9 * self.err + 0.1 * float(np.linalg.norm(e))
            if self.mode == "learn":
                self.a = float(np.clip(self.a + self.lr * (e @ self.u) / (float(self.u @ self.u) + 1e-3), 0.0, 0.995))
        self.t, self.F, self.u, self._P, self.n = t, F, u_hat, P, self.n + 1

    _P = np.zeros(3)

    def forecast(self, h: int, dt: float) -> np.ndarray:
        """Expected source over the next h steps of size dt, (h, 3); zero before any observation."""
        if self.u is None:
            return np.zeros((h, 3))
        return (self.a ** (dt * np.arange(1, h + 1) / DT0))[:, None] * self.u[None, :]

    def status(self) -> dict:
        return {"model": "source-ar1", "version": self.version, "a": round(self.a, 4), "update": self.mode, "err": round(self.err, 4)}


def make_predictor(**kw):
    return SourcePredictor(**kw)


class PredictionLog:
    """Streams one JSON line per observation (data/wind/<date>-<name>.jsonl); nothing is kept in memory.

    Line: {"t", "s": {"F": [3], "P": [3]}, "r": [3], "v": [3], "pred": {"h", "dt", "r": [[3]...] predicted path, "coast": [[3]...]},
    "model": {"model", "version", "a", "update", "err"}}. A forecast is committed at its own time `t` from data up to `t`;
    the actual trajectory that follows is the later `r` of the same file, joined by time, so an evaluator can score it
    without future leakage.
    """

    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._f = self.path.open("w", buffering=1)

    def write(self, t, F, P, r, v, pred_r, coast_r, dt, model: dict):
        rd = lambda a, k=4: np.round(np.asarray(a, float), k).tolist()
        self._f.write(json.dumps({"t": round(float(t), 4), "s": {"F": rd(F), "P": rd(P)}, "r": rd(r), "v": rd(v),
                                  "pred": {"h": len(coast_r), "dt": dt, "r": None if pred_r is None else rd(pred_r, 3), "coast": rd(coast_r, 3)},
                                  "model": model}) + "\n")

    def close(self):
        self._f.close()
