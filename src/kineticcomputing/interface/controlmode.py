"""Flux, Kinetic's force model (WP7.13): the mean motion of the visible nodes drives a decaying substrate.

Uniform substrate: F = p with p' = -p / tau_s + kappa * shape(v_mean), v_mean the mean velocity of the visible nodes of
the whole pose. Spatial substrate (default): a coarse vector grid over the cube; each node injects momentum at its
position along its own velocity with a Gaussian kernel, the grid decays and diffuses, and F(r) is its trilinear sample.
Reads the slot state (S people or hands, N nodes, presence mask) and never changes it. A missing node stops its injection and the field fades.
"""

from dataclasses import dataclass, field

import numpy as np

from .filters import OneEuro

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
    reach: float = 0.9  # cube half-side reached by one shoulder-width-normalised unit of `full`
    gain_mod: float = 1.0  # runtime multiplier of kappa (the optional mouth modulator)
    dynamics: str = "second"  # "first": F' = -F/tau_s + kappa drive; "second": a damped wave medium with inertia (WP7.13 stage 3)
    rho: float = 0.5  # inertia (s): rho F'' + gamma_s F' + k_s F = c^2 lap F + kappa drive; 0 is the first-order law
    gamma_s: float = 1.0  # damping; momentum decays at gamma_s / rho and a steady drive gives F' = kappa drive / gamma_s
    k_s: float = 0.6  # restoring rate (1/s): 0 = free momentum, the field may drift; first order uses 1 / tau_s
    c: float = 0.4  # wave speed, cube half-sides per second: 0 = no propagation
    inject: float = 0.15  # spatial injection per node, relative to the uniform drive (about 8 arm nodes act together)
    n: int = GRID
    grid: np.ndarray = field(default_factory=lambda: np.zeros((GRID, GRID, GRID, 3)))
    drive: np.ndarray = field(default_factory=lambda: np.zeros((GRID, GRID, GRID, 3)))
    mom: np.ndarray = field(default_factory=lambda: np.zeros((GRID, GRID, GRID, 3)))  # P = dF/dt of the grid (second order)
    pmom: np.ndarray = field(default_factory=lambda: np.zeros(3))  # dp/dt of the uniform substrate
    nodes: np.ndarray | None = None  # node positions in the cube, (S, N, 3), for the view
    nodes_ok: np.ndarray | None = None  # (S, N): which of them carry a measurement
    felt: np.ndarray = field(default_factory=lambda: np.zeros(3))  # force the sphere feels now
    node_filter: OneEuro = field(default_factory=lambda: OneEuro(min_cutoff=2.0, beta=0.2, d_cutoff=2.0))
    _prev: np.ndarray | None = None
    _ok: np.ndarray | None = None
    _t: float | None = None
    _seen: int = -1

    def shape(self, v: np.ndarray) -> np.ndarray:
        n = float(np.linalg.norm(v))
        return v / n * np.clip((n - self.v_dead) / (self.v_full - self.v_dead), 0.0, 1.0) if n > 1e-9 else np.zeros(3)

    def observe(self, X, m, t: float, mirror: bool = False, min_vis: float = 0.5, full: float = 1.0, started=()) -> None:
        """One frame of the slot state: X (S, N, 3) normalised nodes, m (S, N) presence in [0, 1], at time t.

        An empty slot is m = 0, so one person is one filled slot and nobody in view is all zeros. Slots in `started` begin
        a new identity this frame: their velocity history and filter state are dropped.
        """
        X, m = np.asarray(X, float), np.asarray(m, float)
        ok = m >= min_vis
        if X.shape != getattr(self._prev, "shape", None):
            self._prev = None
            self.vel_filter.reset()
            self.node_filter.reset()
        if not ok.any():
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
            self._set_drive(X, self.node_filter(vi, t), both, mirror, full)
        self._prev, self._t, self._ok, self.nodes_ok = X.copy(), t, ok, ok

    def _set_drive(self, X, vi, counts, mirror, full) -> None:
        """Each counted node injects momentum at its cube position along its own velocity, with a Gaussian kernel."""
        pos = X * np.array([-1.0 if mirror else 1.0, 1.0, 1.0]) * (self.reach / max(full, 1e-6))
        self.nodes = np.clip(pos, -1.0, 1.0)
        flat, vflat, cflat = self.nodes.reshape(-1, 3), vi.reshape(-1, 3), counts.reshape(-1)
        shaped = np.array([self.shape(v) for v in vflat]) * cflat[:, None]
        act = np.linalg.norm(shaped, axis=1) > 0
        self.drive[:] = 0.0
        if act.any():
            g = np.linspace(-1.0, 1.0, self.n)
            Xg = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)
            d2 = ((Xg[None, :, :] - flat[act][:, None, :]) ** 2).sum(-1)
            K = np.exp(-d2 / (2.0 * self.sigma**2))
            self.drive[:] = (self.inject * np.einsum("ng,nc->gc", K, shaped[act])).reshape(self.drive.shape)

    def step(self, dt: float) -> None:
        """Advance the substrate by dt under the current drive."""
        if self.dynamics == "second" and self.rho > 0:
            self._step2(dt)
        else:
            self._step1(dt)

    def _step1(self, dt: float) -> None:
        """First order, exact for constant drive over dt."""
        a = np.exp(-dt / self.tau_s)
        kt = self.kappa * self.gain_mod * self.tau_s * (1.0 - a)
        self.p = self.p * a + kt * self.shape(self.v_mean)
        self.grid = self.grid * a + kt * self.drive
        self._diffuse(dt)
        self.mom[:] = 0.0
        self.pmom[:] = 0.0

    def _diffuse(self, dt: float) -> None:
        if self.diffuse > 0:
            self.grid = self.grid + min(self.diffuse * dt, 0.2) * (self._nbrs(self.grid) - self.grid)

    @staticmethod
    def _nbrs(g: np.ndarray) -> np.ndarray:
        q = np.pad(g, ((1, 1), (1, 1), (1, 1), (0, 0)), mode="edge")
        return (q[:-2, 1:-1, 1:-1] + q[2:, 1:-1, 1:-1] + q[1:-1, :-2, 1:-1] + q[1:-1, 2:, 1:-1] + q[1:-1, 1:-1, :-2] + q[1:-1, 1:-1, 2:]) / 6.0

    def substeps(self, dt: float) -> int:
        """Substeps so that dt_sub^2 K <= 2 (rho + gamma dt_sub) for the stiffest mode K = k_s + 12 c^2 / dx^2 (CFL-type bound)."""
        K = self.k_s + 12.0 * self.c**2 / (2.0 / (self.n - 1)) ** 2
        n = 1
        while n < 64 and (dt / n) ** 2 * K > 2.0 * (self.rho + self.gamma_s * dt / n):
            n *= 2
        return n

    def _step2(self, dt: float) -> None:
        """Semi-implicit (damping and forcing implicit in P, then F += dt P) damped wave medium, on the grid and the uniform p."""
        n = self.substeps(dt)
        h = dt / n
        den = self.rho + self.gamma_s * h
        dx2 = (2.0 / (self.n - 1)) ** 2
        kap = self.kappa * self.gain_mod
        pdrive = kap * self.shape(self.v_mean)
        for _ in range(n):
            lap = (self._nbrs(self.grid) - self.grid) * (6.0 / dx2)
            force = kap * self.drive - self.k_s * self.grid + self.c**2 * lap
            self.mom = (self.rho * self.mom + h * force) / den
            self.grid = self.grid + h * self.mom
            self.pmom = (self.rho * self.pmom + h * (pdrive - self.k_s * self.p)) / den
            self.p = self.p + h * self.pmom
        self._diffuse(dt)

    def energy_parts(self) -> tuple[float, float]:
        """Mean kinetic 0.5 rho |P|^2 and restoring 0.5 k_s |F|^2 energy densities of the grid (the first order law has only the second)."""
        kin = 0.5 * self.rho * float(np.mean(np.sum(self.mom**2, -1))) if self.dynamics == "second" else 0.0
        k = self.k_s if self.dynamics == "second" and self.rho > 0 else 1.0 / self.tau_s
        return kin, 0.5 * k * float(np.mean(np.sum(self.grid**2, -1)))

    def sample(self, r, grid=None) -> np.ndarray:
        """Trilinear sample of the spatial field (or of `grid`) at cube position r (clamped to the cube)."""
        grid = self.grid if grid is None else grid
        u = (np.clip(np.asarray(r, float), -1.0, 1.0) + 1.0) * 0.5 * (self.n - 1)
        i0 = np.minimum(u.astype(int), self.n - 2)
        f = u - i0
        out = np.zeros(3)
        for dx in (0, 1):
            for dy in (0, 1):
                for dz in (0, 1):
                    w = (f[0] if dx else 1 - f[0]) * (f[1] if dy else 1 - f[1]) * (f[2] if dz else 1 - f[2])
                    out += w * grid[i0[0] + dx, i0[1] + dy, i0[2] + dz]
        return out

    def energy_at(self, r) -> float:
        """Energy density at r: 0.5 rho |P|^2 + 0.5 k_s |F|^2 (second order), 0.5 |F|^2 otherwise."""
        F = self.sample(r)
        if self.dynamics == "second" and self.rho > 0:
            return 0.5 * self.rho * float(np.sum(self.sample(r, self.mom) ** 2)) + 0.5 * self.k_s * float(F @ F)
        return 0.5 * float(F @ F)

    def force(self, r) -> np.ndarray:
        return self.sample(r) if self.substrate == "spatial" else self.p.copy()

    def tick(self, st, dt: float) -> None:
        """Per simulation step: observe a new frame of slot state `st` (detected by its frame counter), then step."""
        if st.n_seen != self._seen:
            self._seen = st.n_seen
            self.observe(st.X, st.m, st.t, st.mirror, full=st.full, started=st.take_started())
        self.step(dt)
