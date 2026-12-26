"""Plane-transform gestures (WP7.22, proposal): hand motion in the image plane as a similarity transform of the plane,
integrated with second-order dynamics so that a swipe glides like paper on a table.

    increment(x_prev, x_now, w, ok)   weighted Procrustes (scale + rotation + translation, closed form) between frames
    PaperState                        q = (tx, ty, log s, theta), M q'' = F - Gamma q' - K (q - q_rest), F = kappa * (increment rate)
    PaperTracker                      points per frame -> increment -> PaperState, with the fist clutch and brake gains
    coast(state, h)                   the glide the state would follow with no further input (the ghost)
    GestureStore, match               named q(t) trajectories (json, no frames) and a DTW matcher

Pure numpy, no estimator or camera imports. Pan is the displacement of the weighted centroid of the points; the rotation
and scale of an increment are about that centroid. The paper's pivot for rotation and scale is therefore a choice of the view
(it is not part of q). The input is the rate of the increment (like the velocity the gust takes), not a position, so with
kappa = gamma the paper follows a steady hand at the hand's speed and keeps gliding when the hand stops or leaves.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

DIMS = ("tx", "ty", "log_s", "theta")


@dataclass(frozen=True)
class Increment:
    t: np.ndarray  # (2,) pan: displacement of the weighted centroid
    log_s: float  # log scale about the centroid (0 for pan only)
    theta: float  # rotation about the centroid, radians (0 for pan only)
    full: bool  # False: fell back to pan only (fewer than two valid points, or the points have no spread)
    n: int  # number of valid points

    def vector(self) -> np.ndarray:
        return np.array([self.t[0], self.t[1], self.log_s, self.theta])


def increment(x_prev, x_now, w=None, ok=None, min_spread: float = 1e-2) -> Increment:
    """Weighted similarity T minimising sum_i w_i |T x_prev_i - x_now_i|^2 over the points valid (ok) in both frames.

    x_prev, x_now are (n, 2 or 3) (only the first two columns are used), w (n,) weights (default 1), ok (n,) bool or a pair
    (ok_prev, ok_now). With the centroids c0, c1 and the centred points p, q, the closed form is
    s cos(theta) = sum w p.q / sum w |p|^2 and s sin(theta) = sum w p x q / sum w |p|^2, pan = c1 - c0. One valid point,
    or an RMS spread of the previous points (weighted, about their centroid) below `min_spread`, gives pan only."""
    a = np.asarray(x_prev, float)[:, :2]
    b = np.asarray(x_now, float)[:, :2]
    w = np.ones(len(a)) if w is None else np.asarray(w, float)
    if ok is None:
        v = np.ones(len(a), bool)
    else:
        ok = np.asarray(ok, bool)
        v = ok.all(axis=0) if ok.ndim == 2 else ok
    v = v & (w > 0) & np.isfinite(a).all(1) & np.isfinite(b).all(1)
    n = int(v.sum())
    if n == 0:
        return Increment(np.zeros(2), 0.0, 0.0, False, 0)
    wv = w[v] / w[v].sum()
    c0, c1 = wv @ a[v], wv @ b[v]
    pan = c1 - c0
    p, q = a[v] - c0, b[v] - c1
    d = float(wv @ (p**2).sum(1))
    if n < 2 or np.sqrt(d) < min_spread:
        return Increment(pan, 0.0, 0.0, False, n)
    cs = float(wv @ (p * q).sum(1)) / d
    sn = float(wv @ (p[:, 0] * q[:, 1] - p[:, 1] * q[:, 0])) / d
    s = float(np.hypot(cs, sn))
    if s <= 0.0:
        return Increment(pan, 0.0, 0.0, False, n)
    return Increment(pan, float(np.log(s)), float(np.arctan2(sn, cs)), True, n)


@dataclass
class PaperState:
    """q = (tx, ty, log s, theta) with velocity v = q'; per-component mass, damping Gamma, spring K toward q_rest and input
    gain kappa (arrays of 4 or scalars). Semi-implicit step as `wind_tpc.Substrate`: v <- (M v + h (F - K (q - q_rest))) /
    (M + h (Gamma + brake)), q <- q + h v. K = 0 (default) is a free glide; kappa = gamma makes steady hand speed = paper speed."""

    mass: float | np.ndarray = 1.0
    gamma: float | np.ndarray = 4.0
    kappa: float | np.ndarray = 4.0
    k: float | np.ndarray = 0.0
    gamma_brake: float = 6.0
    q_rest: np.ndarray = field(default_factory=lambda: np.zeros(4))
    q: np.ndarray = field(default_factory=lambda: np.zeros(4))
    v: np.ndarray = field(default_factory=lambda: np.zeros(4))

    def reset(self, q=None) -> None:
        self.q = np.zeros(4) if q is None else np.array(q, float)
        self.v = np.zeros(4)

    def step(self, dt: float, rate=None, pointer_gain: float = 1.0, brake_gain: float = 0.0):
        """One step of size dt. rate (4,) is the increment rate (tx', ty', log s', theta') of the hand, None for none.
        pointer_gain (clutch, from fist.ClutchBrake) scales the input; brake_gain adds brake_gain * gamma_brake to the damping.
        Returns q (a copy)."""
        F = 0.0 if rate is None or pointer_gain == 0.0 else pointer_gain * self.kappa * np.asarray(rate, float)
        damp = self.gamma + brake_gain * self.gamma_brake
        self.v = (self.mass * self.v + dt * (F - self.k * (self.q - self.q_rest))) / (self.mass + dt * damp)
        self.q = self.q + dt * self.v
        return self.q.copy()

    def copy(self) -> "PaperState":
        c = PaperState(self.mass, self.gamma, self.kappa, self.k, self.gamma_brake, self.q_rest.copy())
        c.q, c.v = self.q.copy(), self.v.copy()
        return c


def coast(state: PaperState, h: int, dt: float, brake_gain: float = 0.0):
    """The glide with no input: (q (h, 4), v (h, 4)) for steps 1..h of size dt, from a copy (the state is not changed)."""
    s = state.copy()
    Q, V = np.empty((h, 4)), np.empty((h, 4))
    for i in range(h):
        Q[i] = s.step(dt, None, 0.0, brake_gain)
        V[i] = s.v
    return Q, V


class PaperTracker:
    """Points of successive frames -> Increment -> PaperState. `update(t, x, w, ok, pointer_gain, brake_gain)` returns q.
    The first frame, a non-increasing t and a frame with no valid point shared with the previous one give no input (the
    state still glides). Pointer positions are in the same units as q's pan."""

    def __init__(self, state: PaperState | None = None, min_spread: float = 1e-2):
        self.state = PaperState() if state is None else state
        self.min_spread = min_spread
        self.prev = self.prev_ok = self.t = None
        self.last = None

    def update(self, t: float, x, w=None, ok=None, pointer_gain: float = 1.0, brake_gain: float = 0.0) -> np.ndarray:
        x = np.asarray(x, float)[:, :2]
        ok = np.ones(len(x), bool) if ok is None else np.asarray(ok, bool)
        if self.t is not None and t > self.t:
            dt = t - self.t
            self.last = increment(self.prev, x, w, (self.prev_ok, ok), self.min_spread)
            rate = self.last.vector() / dt if self.last.n else None
            q = self.state.step(dt, rate, pointer_gain, brake_gain)
        else:
            self.last, q = None, self.state.q.copy()
        self.prev, self.prev_ok, self.t = x.copy(), ok.copy(), t
        return q


def _resample(traj: np.ndarray, m: int) -> np.ndarray:
    if len(traj) <= m:
        return traj
    idx = np.linspace(0, len(traj) - 1, m)
    return np.stack([np.interp(idx, np.arange(len(traj)), traj[:, d]) for d in range(traj.shape[1])], axis=1)


def normalise(traj, scale=(1.0, 1.0, 1.0, 1.0), relative: bool = True, m: int = 48) -> np.ndarray:
    """A trajectory (T, 4) for matching: relative to its start (a gesture is the same wherever it begins), divided by the
    per-component `scale` (a component with scale 0 is ignored), at most m points (uniform resampling in the index)."""
    X = np.asarray(traj, float)
    if relative:
        X = X - X[0]
    sc = np.asarray(scale, float)
    return _resample(X * np.where(sc > 0, 1.0 / np.where(sc > 0, sc, 1.0), 0.0), m)


def dtw(a: np.ndarray, b: np.ndarray, band: float | None = None) -> float:
    """Dynamic-time-warping distance of two (n, d) and (m, d) sequences (Euclidean local cost, steps (1,0), (0,1), (1,1)),
    divided by n + m so that it is comparable between lengths. `band` in (0, 1] limits |i/n - j/m| (Sakoe-Chiba)."""
    n, m = len(a), len(b)
    C = np.sqrt(((a[:, None, :] - b[None, :, :]) ** 2).sum(-1))
    D = np.full((n + 1, m + 1), np.inf)
    D[0, 0] = 0.0
    for i in range(1, n + 1):
        lo, hi = 1, m
        if band is not None:
            lo, hi = max(1, int(np.floor((i / n - band) * m))), min(m, int(np.ceil((i / n + band) * m)))
        for j in range(lo, hi + 1):
            D[i, j] = C[i - 1, j - 1] + min(D[i - 1, j], D[i, j - 1], D[i - 1, j - 1])
    return float(D[n, m] / (n + m))


class GestureStore:
    """Named q(t) trajectories. Only (t, q) is stored (no frames); several samples per name are allowed.
    `save`/`load` write json: {"version": 1, "gestures": [{"name", "t", "q"}]}."""

    def __init__(self):
        self.items: list[tuple[str, np.ndarray, np.ndarray]] = []

    def add(self, name: str, t, q) -> None:
        t, q = np.asarray(t, float), np.asarray(q, float)
        if q.ndim != 2 or q.shape[1] != 4 or len(t) != len(q) or len(q) < 2:
            raise ValueError("a gesture is t (T,) and q (T, 4) with T >= 2")
        self.items.append((name, t.copy(), q.copy()))

    @property
    def names(self) -> list[str]:
        return sorted({n for n, _, _ in self.items})

    def save(self, path) -> None:
        d = {"version": 1, "gestures": [{"name": n, "t": t.tolist(), "q": q.tolist()} for n, t, q in self.items]}
        Path(path).write_text(json.dumps(d))

    @classmethod
    def load(cls, path) -> "GestureStore":
        s = cls()
        for g in json.loads(Path(path).read_text())["gestures"]:
            s.add(g["name"], g["t"], g["q"])
        return s


def match(traj, store: GestureStore, scale=(1.0, 1.0, 1.0, 1.0), relative: bool = True, band: float | None = None):
    """Rank the stored names by their best (smallest) DTW distance to traj (T, 4): [(name, distance)], nearest first.
    The distance is in the units of q divided by `scale` (about the mean per-step deviation along the warping path)."""
    x = normalise(traj, scale, relative)
    best: dict[str, float] = {}
    for name, _, q in store.items:
        d = dtw(x, normalise(q, scale, relative), band)
        best[name] = min(d, best.get(name, np.inf))
    return sorted(best.items(), key=lambda kv: kv[1])
