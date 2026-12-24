"""Adaptation feedback (WP7.4): a shadow Flux + Sphere that keeps the baseline theta0 and sees the same node input.

The ghost differs from the real sphere only by the adapted parameters (rho, gamma_s, k_s, kappa), so any divergence is the
effect of adaptation. At every trial start the ghost is re-synchronised to the real sphere, which makes each trial a
counterfactual: the same start, cue and inputs, run through theta0. Positions only; nothing here sees a camera frame.
"""

import copy
from types import SimpleNamespace

import numpy as np

SHARED = ("tau_s", "v_dead", "v_full", "substrate", "sigma", "diffuse", "reach", "gain_mod", "dynamics", "c", "inject", "slice")


class Run:
    """Acquisition metrics of one sphere in one trial: time to the cue (held `hold` inside `radius`), overshoot, closest approach."""

    def __init__(self, t0, r0, cue, radius, hold):
        self.t0, self.cue, self.radius, self.hold = t0, np.asarray(cue, float), radius, hold
        d = self.cue - np.asarray(r0, float)
        self.dir = d / max(float(np.linalg.norm(d)), 1e-9)
        self.enter, self.time, self.over, self.close = None, None, 0.0, float("inf")

    def update(self, t, r):
        e = np.asarray(r, float) - self.cue
        d = float(np.linalg.norm(e))
        self.close = min(self.close, d)
        self.over = max(self.over, float(e @ self.dir))
        if self.time is None:
            if d > self.radius:
                self.enter = None
            else:
                self.enter = t if self.enter is None else self.enter
                if t - self.enter >= self.hold:
                    self.time = t - self.t0

    def result(self):
        return {"time": self.time, "overshoot": round(self.over, 3), "closest": round(self.close, 3)}


class Shadow:
    def __init__(self):
        self.on = False
        self.fx = self.sphere = self.real = self.ghost = None
        self.rows = []  # per finished trial: {"trial", "adapted": {...}, "baseline": {...}}
        self.trial = None

    def enable(self, fx, sphere):
        self.fx, self.sphere, self.on = copy.deepcopy(fx), copy.deepcopy(sphere), True

    def disable(self):
        self.on, self.fx, self.sphere = False, None, None

    def sync_params(self, fx, theta0):
        for n in SHARED:
            setattr(self.fx, n, getattr(fx, n))
        self.fx.rho, self.fx.gamma_s, self.fx.k_s = theta0.rho, theta0.gamma_s, theta0.k_s
        self.fx.kappa = theta0.kappa / max(fx.gain_mod, 1e-6)

    def tick(self, fx, st, started, dt, field, theta0):
        """One simulation step of the ghost; `st` is the slot state the real Flux just used, `started` its fresh slots."""
        self.sync_params(fx, theta0)
        self.fx.tick(SimpleNamespace(n_seen=st.n_seen, X=st.X, m=st.m, t=st.t, mirror=st.mirror, full=st.full, take_started=lambda: started), dt)
        self.fx.felt = self.fx.force(self.sphere.r)
        self.sphere.step(self.fx.felt + field.force(self.sphere.r, self.sphere.t))

    def begin(self, sphere, cue, radius, hold, trial):
        self.sphere.r, self.sphere.v, self.sphere.t = sphere.r.copy(), sphere.v.copy(), sphere.t
        self.trial = trial
        self.real, self.ghost = (Run(sphere.t, sphere.r, cue, radius, hold) for _ in range(2))

    def track(self, sphere):
        if self.real is not None:
            self.real.update(sphere.t, sphere.r)
            self.ghost.update(sphere.t, self.sphere.r)

    def finish(self):
        """Close the running trial; returns the row (also kept in `rows`) or None."""
        if self.real is None:
            return None
        row = {"trial": self.trial, "adapted": self.real.result(), "baseline": self.ghost.result()}
        self.rows.append(row)
        self.real = self.ghost = None
        return row


def summary(row) -> str:
    f = lambda d: ("no reach" if d["time"] is None else f"{d['time']:.1f} s") + f", over {d['overshoot']:.2f}"
    return f"trial {row['trial']}: adapted {f(row['adapted'])} | baseline {f(row['baseline'])}"


def field_effect(fx, base, n: int = 7) -> float:
    """|F_adapted - F_baseline| / |F_baseline| summed over a coarse lattice of the cube (the denominator has a floor of 5 % of a typical field, so a quiet field reads about 0)."""
    g = np.linspace(-0.8, 0.8, n)
    P = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)
    a = np.array([fx.force(p) for p in P])
    b = np.array([base.force(p) for p in P])
    floor = 0.05 * np.sqrt(len(P)) * 0.5 * fx.kappa * fx.tau_s  # a decayed baseline field would make the ratio meaningless
    return float(np.linalg.norm(a - b)) / max(float(np.linalg.norm(b)), floor, 1e-9)


def anisotropy(fx, r, h: float = 0.08) -> float:
    """Largest / smallest singular value of the local Jacobian dF/dr at r; 1.0 when it is zero or isotropic."""
    J = np.stack([(fx.force(r + h * e) - fx.force(r - h * e)) / (2 * h) for e in np.eye(3)], axis=1)
    s = np.linalg.svd(J, compute_uv=False)
    return 1.0 if s[0] < 1e-3 else float(s[0] / max(s[-1], 1e-9))
