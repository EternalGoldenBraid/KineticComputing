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
GRID = 12  # cells per cube side of the spatial substrate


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
    slice: str = "z"  # view only: the arrow/heat slice is normal to this axis
    substrate: str = "spatial"  # "uniform": F = p everywhere; "spatial": F(r) is the grid field below (WP7.13 stage 2)
    sigma: float = 0.3  # Gaussian kernel width of a node's injection, in cube half-sides
    diffuse: float = 0.3  # per-second mixing of each cell with its neighbours
    reach: float = 0.9  # cube half-side reached by one shoulder-width-normalised unit of `full` (as the attract target)
    inject: float = 0.15  # spatial injection per node, relative to the uniform drive (about 8 arm nodes act together)
    n: int = GRID
    grid: np.ndarray = field(default_factory=lambda: np.zeros((GRID, GRID, GRID, 3)))
    drive: np.ndarray = field(default_factory=lambda: np.zeros((GRID, GRID, GRID, 3)))
    nodes: np.ndarray | None = None  # node positions in the cube, (N, 3), for the view
    felt: np.ndarray = field(default_factory=lambda: np.zeros(3))  # force the sphere feels now
    node_filter: OneEuro = field(default_factory=lambda: OneEuro(min_cutoff=2.0, beta=0.2, d_cutoff=2.0))
    _prev: np.ndarray | None = None
    _ok: np.ndarray | None = None
    _t: float | None = None
    _seen: int = -1

    def shape(self, v: np.ndarray) -> np.ndarray:
        n = float(np.linalg.norm(v))
        return v / n * np.clip((n - self.v_dead) / (self.v_full - self.v_dead), 0.0, 1.0) if n > 1e-9 else np.zeros(3)

    def observe(self, pose, t: float, vis=None, mirror: bool = False, min_vis: float = 0.5, full: float = 1.0) -> None:
        """One pose frame (normalised (N, 3) or None = missing) at time t; vis (N,) marks the nodes that count."""
        if pose is None:
            self._prev, self.v_mean, self.nodes = None, np.zeros(3), None
            self.vel_filter.reset()
            self.node_filter.reset()
            self.drive[:] = 0.0
            return
        ok = np.ones(len(pose), bool) if vis is None or len(vis) != len(pose) else np.asarray(vis) >= min_vis
        if self._prev is not None and len(pose) == len(self._prev) and t > self._t:
            both = ok & self._ok
            v = (pose - self._prev)[both].mean(axis=0) / (t - self._t) if both.any() else np.zeros(3)
            if mirror:
                v[0] = -v[0]
            self.v_mean = self.vel_filter(v, t)
            vi = (pose - self._prev) / (t - self._t)
            if mirror:
                vi[:, 0] = -vi[:, 0]
            self._set_drive(pose, self.node_filter(vi, t), both, mirror, full)
        self._prev, self._t, self._ok = pose.copy(), t, ok

    def _set_drive(self, pose, vi, counts, mirror, full) -> None:
        """Each counted node injects momentum at its cube position along its own velocity, with a Gaussian kernel."""
        pos = pose * np.array([-1.0 if mirror else 1.0, 1.0, 1.0]) * (self.reach / max(full, 1e-6))
        self.nodes = np.clip(pos, -1.0, 1.0)
        shaped = np.array([self.shape(v) for v in vi]) * counts[:, None]
        act = np.linalg.norm(shaped, axis=1) > 0
        self.drive[:] = 0.0
        if act.any():
            g = np.linspace(-1.0, 1.0, self.n)
            X = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)
            d2 = ((X[None, :, :] - self.nodes[act][:, None, :]) ** 2).sum(-1)
            K = np.exp(-d2 / (2.0 * self.sigma**2))
            self.drive[:] = (self.inject * np.einsum("ng,nc->gc", K, shaped[act])).reshape(self.drive.shape)

    def step(self, dt: float) -> None:
        """Advance the substrate by dt under the current drive (exact for constant drive over dt)."""
        a = np.exp(-dt / self.tau_s)
        self.p = self.p * a + self.kappa * self.tau_s * (1.0 - a) * self.shape(self.v_mean)
        self.grid = self.grid * a + self.kappa * self.tau_s * (1.0 - a) * self.drive
        if self.diffuse > 0:
            q = np.pad(self.grid, ((1, 1), (1, 1), (1, 1), (0, 0)), mode="edge")
            nb = (q[:-2, 1:-1, 1:-1] + q[2:, 1:-1, 1:-1] + q[1:-1, :-2, 1:-1] + q[1:-1, 2:, 1:-1] + q[1:-1, 1:-1, :-2] + q[1:-1, 1:-1, 2:]) / 6.0
            self.grid = self.grid + min(self.diffuse * dt, 0.2) * (nb - self.grid)

    def sample(self, r) -> np.ndarray:
        """Trilinear sample of the spatial field at cube position r (clamped to the cube)."""
        u = (np.clip(np.asarray(r, float), -1.0, 1.0) + 1.0) * 0.5 * (self.n - 1)
        i0 = np.minimum(u.astype(int), self.n - 2)
        f = u - i0
        out = np.zeros(3)
        for dx in (0, 1):
            for dy in (0, 1):
                for dz in (0, 1):
                    w = (f[0] if dx else 1 - f[0]) * (f[1] if dy else 1 - f[1]) * (f[2] if dz else 1 - f[2])
                    out += w * self.grid[i0[0] + dx, i0[1] + dy, i0[2] + dz]
        return out

    def force(self, r) -> np.ndarray:
        return self.sample(r) if self.substrate == "spatial" else self.p.copy()

    def tick(self, m, dt: float, vis=None) -> None:
        """Per simulation step: observe a new frame from mapper `m` (detected by its frame counter), then step."""
        if m.n_seen != self._seen:
            self._seen = m.n_seen
            self.observe(m.pose, m._t if m._t is not None else 0.0, vis, m.mirror, full=m.full)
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
            self.flux.felt = self.flux.force(r)  # the substrate decays on its own, so a lost pose fades rather than cuts
            return self.flux.felt.copy(), None
        tgt = self.target(m) if ok else None
        if tgt is None:
            return np.zeros(3), None
        sign = -1.0 if self.mode == "attract" else 1.0
        return sign * self.k * (np.asarray(r, float) - tgt), tgt
