"""Sphere with mass in a bounded cube, driven by a force field F(r, t).

Proposal (issue #4): a potential U(r | z) gives F = -grad U; the object follows
m r'' = F - gamma r'. Units are arbitrary; the cube is [-1, 1]^3.
No pose, no learning here: the field is supplied by an input source.
"""

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np


class Field(Protocol):
    def force(self, r: np.ndarray, t: float) -> np.ndarray: ...


@dataclass
class UniformField:
    """Linear potential U = -u . r, so F = u everywhere. The simplest baseline."""

    u: np.ndarray = field(default_factory=lambda: np.zeros(3))

    def force(self, r, t):
        return np.asarray(self.u, float)


@dataclass
class WellField:
    """Quadratic potential U = k/2 |r - c|^2, so F = -k (r - c): a spatially varying field."""

    centre: np.ndarray
    k: float = 4.0

    def force(self, r, t):
        return -self.k * (r - np.asarray(self.centre, float))


def numeric_gradient_force(potential, r, eps=1e-5):
    """F = -grad U by central differences, for checking fields against their potential."""
    g = np.zeros(3)
    for i in range(3):
        d = np.zeros(3)
        d[i] = eps
        g[i] = (potential(r + d) - potential(r - d)) / (2 * eps)
    return -g


@dataclass
class Sphere:
    mass: float = 1.0
    gamma: float = 1.5  # linear drag
    radius: float = 0.08
    restitution: float = 0.5
    max_speed: float = 3.0
    dt: float = 1 / 120  # fixed step; callers advance by whole steps
    r: np.ndarray = field(default_factory=lambda: np.zeros(3))
    v: np.ndarray = field(default_factory=lambda: np.zeros(3))
    t: float = 0.0

    def reset(self, r=None):
        self.r = np.zeros(3) if r is None else np.asarray(r, float).copy()
        self.v = np.zeros(3)
        self.t = 0.0

    def step(self, f: np.ndarray):
        """Semi-implicit Euler with wall reflection and a speed cap."""
        a = (np.asarray(f, float) - self.gamma * self.v) / self.mass
        self.v = self.v + self.dt * a
        speed = np.linalg.norm(self.v)
        if speed > self.max_speed:
            self.v *= self.max_speed / speed
        self.r = self.r + self.dt * self.v
        lim = 1.0 - self.radius
        for i in range(3):
            if abs(self.r[i]) > lim:
                self.r[i] = np.sign(self.r[i]) * lim
                self.v[i] = -self.restitution * self.v[i]
        self.t += self.dt


@dataclass
class Trial:
    """One cue: reach `target` and stay within `tol` for `hold` seconds."""

    target: np.ndarray
    tol: float = 0.15
    hold: float = 0.3
    timeout: float = 8.0
    t0: float = 0.0
    inside_since: float | None = None
    done: bool = False
    result: dict | None = None
    start_dist: float = 0.0
    min_dist: float = np.inf
    path_len: float = 0.0
    _last: np.ndarray | None = None
    cell_of: object = None  # optional r -> cell index: reached means being inside the target's cell instead of within `tol`

    def begin(self, sphere: Sphere):
        self.t0 = sphere.t
        self.start_dist = float(np.linalg.norm(sphere.r - self.target))
        self.min_dist = self.start_dist
        self._last = sphere.r.copy()

    def update(self, sphere: Sphere):
        if self.done:
            return
        d = float(np.linalg.norm(sphere.r - self.target))
        self.min_dist = min(self.min_dist, d)
        self.path_len += float(np.linalg.norm(sphere.r - self._last))
        self._last = sphere.r.copy()
        if (self.cell_of(sphere.r) == self.cell_of(self.target)) if self.cell_of is not None else d <= self.tol:
            if self.inside_since is None:
                self.inside_since = sphere.t
            if sphere.t - self.inside_since >= self.hold:
                self._finish(sphere, True)
        else:
            self.inside_since = None
        if not self.done and sphere.t - self.t0 > self.timeout:
            self._finish(sphere, False)

    def _finish(self, sphere, ok):
        self.done = True
        self.result = {
            "success": ok,
            "time_to_acquire": (self.inside_since if ok else sphere.t) - self.t0,
            "path_efficiency": (self.start_dist - float(np.linalg.norm(sphere.r - self.target))) / self.path_len if self.path_len > 0 else 0.0,
            "final_distance": float(np.linalg.norm(sphere.r - self.target)),
        }
