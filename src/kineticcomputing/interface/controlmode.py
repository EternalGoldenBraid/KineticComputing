"""Flux, Kinetic's force model (WP7.13): the mean motion of the visible nodes drives a damped wave medium on a grid.

A coarse vector grid over the cube; each node injects momentum at its position along its own velocity with a Gaussian
kernel, and the grid obeys inertia F'' + damping F' + restoring_pull F = wave_speed^2 lap F + push_gain drive. F(r) is its
trilinear sample. Reads the slot state (S people or hands, N nodes, presence mask) and never changes it. A missing node
stops its injection and the field fades.
"""

from dataclasses import dataclass, field

import numpy as np

from .filters import OneEuro

GRID = 12  # cells per cube side
NODE_SPREAD = 0.3  # Gaussian kernel width of a node's injection, in cube half-sides


@dataclass
class Flux:
    """Mean node velocity (shoulder widths per second, y up, mirrored like the mapper) and the substrate momentum it drives."""

    push_gain: float = 8.0  # momentum gained per second at saturated motion
    rest_deadband: float = 0.03  # |v_mean| below this gives no force
    lost_after: float = 0.4  # s: a gap in detection shorter than this is held (last positions and drive kept); longer is lost
    v_full: float = 0.3  # |v_mean| at which the drive saturates
    vel_filter: OneEuro = field(default_factory=lambda: OneEuro(min_cutoff=2.0, beta=0.2, d_cutoff=2.0))
    v_mean: np.ndarray = field(default_factory=lambda: np.zeros(3))
    smoothing: float = 0.3  # per-second mixing of each cell with its neighbours
    reach: float = 0.9  # cube half-side reached by one shoulder-width-normalised unit of `full`
    gain_mod: float = 1.0  # runtime multiplier of push_gain (the optional mouth modulator)
    inertia: float = 0.5  # s: inertia F'' + damping F' + restoring_pull F = wave_speed^2 lap F + push_gain drive
    damping: float = 1.0  # momentum decays at damping / inertia and a steady drive gives F' = push_gain drive / damping
    restoring_pull: float = 0.6  # 1/s: 0 = free momentum, the field may drift
    wave_speed: float = 0.4  # cube half-sides per second: 0 = no propagation
    inject: float = 0.15  # injection per node (about 8 arm nodes act together)
    n: int = GRID
    grid: np.ndarray = field(default_factory=lambda: np.zeros((GRID, GRID, GRID, 3)))
    drive: np.ndarray = field(default_factory=lambda: np.zeros((GRID, GRID, GRID, 3)))
    mom: np.ndarray = field(default_factory=lambda: np.zeros((GRID, GRID, GRID, 3)))  # P = dF/dt of the grid
    nodes: np.ndarray | None = None  # node positions in the cube, (S, N, 3), for the view
    nodes_ok: np.ndarray | None = None  # (S, N): which of them carry a measurement
    felt: np.ndarray = field(default_factory=lambda: np.zeros(3))  # force the sphere feels now
    node_filter: OneEuro = field(default_factory=lambda: OneEuro(min_cutoff=2.0, beta=0.2, d_cutoff=2.0))
    _prev: np.ndarray | None = None
    _ok: np.ndarray | None = None
    _t: float | None = None
    _seen: int = -1
    _t_ok: float = -1e9

    def shape(self, v: np.ndarray) -> np.ndarray:
        n = float(np.linalg.norm(v))
        return v / n * np.clip((n - self.rest_deadband) / (self.v_full - self.rest_deadband), 0.0, 1.0) if n > 1e-9 else np.zeros(3)

    def observe(self, X, m, t: float, mirror: bool = False, min_vis: float = 0.5, full: float = 1.0, started=(), pos=None) -> None:
        """One frame of the slot state: X (S, N, 3) normalised nodes, m (S, N) presence in [0, 1], at time t.

        An empty slot is m = 0, so one person is one filled slot and nobody in view is all zeros. Slots in `started` begin
        a new identity this frame: their velocity history and filter state are dropped. `pos` (S, N, 2), when given, are the
        nodes' absolute plane positions (from viewmap.CameraMap); velocities and the drive still come from X.
        """
        X, m = np.asarray(X, float), np.asarray(m, float)
        ok = m >= min_vis
        if X.shape != getattr(self._prev, "shape", None):
            self._prev = None
            self.vel_filter.reset()
            self.node_filter.reset()
        if not ok.any():
            if self._prev is not None and t - self._t_ok <= self.lost_after:
                return  # short gap (a strobing IR camera): hold the last nodes and drive; nothing is extrapolated
            self._prev, self.v_mean, self.nodes, self.nodes_ok = None, np.zeros(3), None, None
            self.vel_filter.reset()
            self.node_filter.reset()
            self.drive[:] = 0.0
            return
        if self._prev is not None and t > self._t:
            fresh = np.zeros(len(X), bool)
            fresh[[s for s in started if s < len(X)]] = True
            both = ok & self._ok & ~fresh[:, None]
            vi = (X - self._prev) / (t - self._t)
            if mirror:
                vi[..., 0] = -vi[..., 0]
            v = vi[both].mean(axis=0) if both.any() else np.zeros(3)
            self.v_mean = self.vel_filter(v, t)
            self.node_filter.restart(np.flatnonzero(fresh), vi)
            self._set_drive(X, self.node_filter(vi, t), both, mirror, full, pos)
        self._prev, self._t, self._ok, self.nodes_ok, self._t_ok = X.copy(), t, ok, ok, t

    def _set_drive(self, X, vi, counts, mirror, full, pos=None) -> None:
        """Each counted node injects momentum at its cube position along its own velocity, with a Gaussian kernel."""
        cube = X * np.array([-1.0 if mirror else 1.0, 1.0, 1.0]) * (self.reach / max(full, 1e-6))
        if pos is not None:
            cube = np.concatenate([np.asarray(pos, float)[..., :2], cube[..., 2:]], axis=-1)
        self.nodes = np.clip(cube, -1.0, 1.0)
        flat, vflat, cflat = self.nodes.reshape(-1, 3), vi.reshape(-1, 3), counts.reshape(-1)
        shaped = np.array([self.shape(v) for v in vflat]) * cflat[:, None]
        act = np.linalg.norm(shaped, axis=1) > 0
        self.drive[:] = 0.0
        if act.any():
            g = np.linspace(-1.0, 1.0, self.n)
            Xg = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)
            d2 = ((Xg[None, :, :] - flat[act][:, None, :]) ** 2).sum(-1)
            K = np.exp(-d2 / (2.0 * NODE_SPREAD**2))
            self.drive[:] = (self.inject * np.einsum("ng,nc->gc", K, shaped[act])).reshape(self.drive.shape)

    def _smooth(self, dt: float) -> None:
        if self.smoothing > 0:
            self.grid = self.grid + min(self.smoothing * dt, 0.2) * (self._nbrs(self.grid) - self.grid)

    @staticmethod
    def _nbrs(g: np.ndarray) -> np.ndarray:
        q = np.pad(g, ((1, 1), (1, 1), (1, 1), (0, 0)), mode="edge")
        return (q[:-2, 1:-1, 1:-1] + q[2:, 1:-1, 1:-1] + q[1:-1, :-2, 1:-1] + q[1:-1, 2:, 1:-1] + q[1:-1, 1:-1, :-2] + q[1:-1, 1:-1, 2:]) / 6.0

    def substeps(self, dt: float) -> int:
        """Substeps so that dt_sub^2 K <= 2 (inertia + damping dt_sub) for the stiffest mode K = restoring_pull + 12 wave_speed^2 / dx^2 (CFL-type bound)."""
        K = self.restoring_pull + 12.0 * self.wave_speed**2 / (2.0 / (self.n - 1)) ** 2
        n = 1
        while n < 64 and (dt / n) ** 2 * K > 2.0 * (self.inertia + self.damping * dt / n):
            n *= 2
        return n

    def step(self, dt: float) -> None:
        """Advance by dt: semi-implicit (damping and forcing implicit in P, then F += dt P) damped wave medium."""
        n = self.substeps(dt)
        h = dt / n
        den = self.inertia + self.damping * h
        dx2 = (2.0 / (self.n - 1)) ** 2
        kap = self.push_gain * self.gain_mod
        for _ in range(n):
            lap = (self._nbrs(self.grid) - self.grid) * (6.0 / dx2)
            force = kap * self.drive - self.restoring_pull * self.grid + self.wave_speed**2 * lap
            self.mom = (self.inertia * self.mom + h * force) / den
            self.grid = self.grid + h * self.mom
        self._smooth(dt)

    def energy_parts(self) -> tuple[float, float]:
        """Mean kinetic 0.5 inertia |P|^2 and restoring 0.5 restoring_pull |F|^2 energy densities of the grid."""
        return 0.5 * self.inertia * float(np.mean(np.sum(self.mom**2, -1))), 0.5 * self.restoring_pull * float(np.mean(np.sum(self.grid**2, -1)))

    def sample(self, r, grid=None) -> np.ndarray:
        """Trilinear sample of the spatial field (or of `grid`) at cube position r (clamped to the cube); r may be (..., 3)."""
        grid = self.grid if grid is None else grid
        u = (np.clip(np.asarray(r, float), -1.0, 1.0) + 1.0) * 0.5 * (self.n - 1)
        i0 = np.minimum(u.astype(int), self.n - 2)
        f = u - i0
        if f.ndim == 1:  # one point: weigh the 2x2x2 block directly
            a, b, c = i0
            w = np.stack([1 - f, f])
            return np.einsum("i,j,k,ijkc->c", w[:, 0], w[:, 1], w[:, 2], grid[a:a + 2, b:b + 2, c:c + 2])
        out = 0.0
        for dx in (0, 1):
            wx = f[..., 0] if dx else 1 - f[..., 0]
            for dy in (0, 1):
                wxy = wx * (f[..., 1] if dy else 1 - f[..., 1])
                for dz in (0, 1):
                    w = wxy * (f[..., 2] if dz else 1 - f[..., 2])
                    out = out + w[..., None] * grid[i0[..., 0] + dx, i0[..., 1] + dy, i0[..., 2] + dz]
        return out

    def energy_at(self, r):
        """Energy density at r: 0.5 inertia |P|^2 + 0.5 restoring_pull |F|^2 (a float for one point, an array for (..., 3))."""
        F, P = self.sample(r), self.sample(r, self.mom)
        e = 0.5 * self.inertia * np.sum(P * P, -1) + 0.5 * self.restoring_pull * np.sum(F * F, -1)
        return float(e) if e.ndim == 0 else e

    def force(self, r) -> np.ndarray:
        return self.sample(r)

    def tick(self, st, dt: float, pos=None) -> None:
        """Per simulation step: observe a new frame of slot state `st` (detected by its frame counter), then step."""
        if st.n_seen != self._seen:
            self._seen = st.n_seen
            self.observe(st.X, st.m, st.t, st.mirror, full=st.full, started=st.take_started(), pos=pos)
        self.step(dt)
