"""Control modes for the pose-driven sandbox (WP7.11 stage 1): how the hand turns into a force on the sphere.

push    F = u, the mapper's force (offset from neutral pushes the sphere). The default, unchanged.
attract the hand offset places a target in the cube and F = -k (r - target) (the WellField form, centre = target).
repel   the same with the sign flipped: F = +k (r - target).
flux    (WP7.13 stage 1) F = p, a uniform force from a decaying substrate momentum driven by the mean velocity of the
        visible nodes of the whole pose: p' = -p / tau_s + kappa * shape(v_mean). Raising both hands lifts the sphere.
The target is the wrist offset from the calibrated neutral, shaped like the mapper (dead zone to `full`) and scaled to
`reach` of the cube half-side, so the hand at rest puts the target at the centre. Reads the mapper, never changes it.
No valid pose (missing or calibrating) means no force.
"""

from dataclasses import dataclass, field

import numpy as np

from .filters import OneEuro

MODES = ("push", "attract", "repel", "flux")


@dataclass
class Flux:
    """Mean node velocity (shoulder widths per second, y up, mirrored like the mapper) and the substrate momentum it drives."""

    kappa: float = 8.0  # momentum gained per second at saturated motion
    tau_s: float = 0.6  # decay time of the substrate, s
    v_dead: float = 0.03  # |v_mean| below this gives no force
    v_full: float = 0.3  # |v_mean| at which the drive saturates
    vel_filter: OneEuro = field(default_factory=lambda: OneEuro(min_cutoff=2.0, beta=0.2, d_cutoff=2.0))
    v_mean: np.ndarray = field(default_factory=lambda: np.zeros(3))
    p: np.ndarray = field(default_factory=lambda: np.zeros(3))
    _prev: np.ndarray | None = None
    _ok: np.ndarray | None = None
    _t: float | None = None
    _seen: int = -1

    def shape(self, v: np.ndarray) -> np.ndarray:
        n = float(np.linalg.norm(v))
        return v / n * np.clip((n - self.v_dead) / (self.v_full - self.v_dead), 0.0, 1.0) if n > 1e-9 else np.zeros(3)

    def observe(self, pose, t: float, vis=None, mirror: bool = False, min_vis: float = 0.5) -> None:
        """One pose frame (normalised (N, 3) or None = missing) at time t; vis (N,) marks the nodes that count."""
        if pose is None:
            self._prev, self.v_mean = None, np.zeros(3)
            self.vel_filter.reset()
            return
        ok = np.ones(len(pose), bool) if vis is None or len(vis) != len(pose) else np.asarray(vis) >= min_vis
        if self._prev is not None and len(pose) == len(self._prev) and t > self._t:
            both = ok & self._ok
            v = (pose - self._prev)[both].mean(axis=0) / (t - self._t) if both.any() else np.zeros(3)
            if mirror:
                v[0] = -v[0]
            self.v_mean = self.vel_filter(v, t)
        self._prev, self._t, self._ok = pose.copy(), t, ok

    def step(self, dt: float) -> None:
        """Advance the substrate by dt under the current drive (exact for constant drive over dt)."""
        a = np.exp(-dt / self.tau_s)
        self.p = self.p * a + self.kappa * self.tau_s * (1.0 - a) * self.shape(self.v_mean)

    def tick(self, m, dt: float, vis=None) -> None:
        """Per simulation step: observe a new frame from mapper `m` (detected by its frame counter), then step."""
        if m.n_seen != self._seen:
            self._seen = m.n_seen
            self.observe(m.pose, m._t if m._t is not None else 0.0, vis, m.mirror)
        self.step(dt)


@dataclass
class Control:
    mode: str = "push"
    k: float = 4.0  # stiffness of the target well
    reach: float = 0.9  # cube half-side reached at full hand deflection
    flux: Flux = field(default_factory=Flux)

    def target(self, m) -> np.ndarray | None:
        if m.wrist_xyz is None or m.neutral is None:
            return None
        d = m.wrist_xyz - m.neutral
        shaped = np.sign(d) * np.clip((np.abs(d) - m.dead) / (m.full - m.dead), 0.0, 1.0)
        return self.reach * shaped

    def apply(self, u, r, m, ok: bool = True) -> tuple[np.ndarray, np.ndarray | None]:
        """Force on the sphere at r and the hand target (None in push mode or without a valid pose)."""
        if self.mode == "push":
            return u, None
        if self.mode == "flux":
            return self.flux.p.copy(), None  # the substrate decays on its own, so a lost pose fades rather than cuts
        tgt = self.target(m) if ok else None
        if tgt is None:
            return np.zeros(3), None
        sign = -1.0 if self.mode == "attract" else 1.0
        return sign * self.k * (np.asarray(r, float) - tgt), tgt
