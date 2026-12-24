"""Hexagonal cell lattice of the planar substrate (WP7.19, proposal): geometry, well potential, p(cell).

Cells: axial coordinates (q, s) with max(|q|, |s|, |q+s|) <= R (R = 3 gives 37 cells), spacing a between neighbouring
centres, c(q, s) = a (q + s/2, sqrt(3)/2 s). A cell is the hexagon of points nearest its centre (the Voronoi cell), so six
neighbours are equidistant and an isotropic wind meets no preferred direction. Points outside the lattice belong to the
nearest cell, so cell masses always sum to 1.

Wells (a switch; depth = 0 is off and changes nothing):

    U(r)  = -depth sum_i exp(-|r - c_i|^2 / 2 w^2)          F(r) = -grad U = -depth sum_i (r - c_i)/w^2 exp(...)

`cell_probabilities(mean, cov)` is the Gaussian mass of N(mean, cov) in each hexagon, by a deterministic grid over the
whitened Gaussian (no sampling). `stop_cell_probabilities` takes the coast rollout of predict.py (drive zero, so where the
sphere stops if the user lets go) and returns p(cell) at the end of the horizon. Nothing here reads a cue.
"""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

SQRT3 = np.sqrt(3.0)
AXIAL_DIRECTIONS = ((1, 0), (1, -1), (0, -1), (-1, 0), (-1, 1), (0, 1))


@dataclass(frozen=True)
class HexLattice:
    """Hexagonal cells (radius `R`, spacing `a`) and the optional well potential (`depth`, `w`; `w` defaults to a/4)."""

    R: int = 3
    a: float = 0.3
    depth: float = 0.0
    w: float | None = None
    labels: tuple | None = None  # one label per cell, in `axial` order; default is the cell index as text

    def __post_init__(self):
        if self.R < 0 or self.a <= 0:
            raise ValueError("R must be >= 0 and a > 0")
        n = 3 * self.R * (self.R + 1) + 1
        if self.labels is not None and len(self.labels) != n:
            raise ValueError(f"labels must have {n} entries")
        axial = tuple((q, s) for q in range(-self.R, self.R + 1) for s in range(-self.R, self.R + 1)
                      if abs(q + s) <= self.R)
        object.__setattr__(self, "axial", axial)
        object.__setattr__(self, "_index", {c: i for i, c in enumerate(axial)})
        q, s = np.array(axial, float).T
        object.__setattr__(self, "centres", self.a * np.stack([q + s / 2, SQRT3 / 2 * s], axis=1))

    @property
    def n_cells(self) -> int:
        return len(self.axial)

    @property
    def width(self) -> float:
        return self.a / 4 if self.w is None else self.w

    def label(self, i: int) -> str:
        return str(i) if self.labels is None else str(self.labels[i])

    def centre(self, i: int) -> np.ndarray:
        return self.centres[i]

    def index(self, q: int, s: int) -> int:
        return self._index[(q, s)]

    def neighbours(self, i: int) -> list[int]:
        q, s = self.axial[i]
        return [self._index[(q + dq, s + ds)] for dq, ds in AXIAL_DIRECTIONS if (q + dq, s + ds) in self._index]

    def cell_of(self, r) -> np.ndarray:
        """Index of the cell containing each point of r (..., 2) (the nearest centre); shape r.shape[:-1]."""
        r = np.asarray(r, float)[..., :2]
        c = self.centres
        d2 = (c**2).sum(-1) - 2.0 * (r @ c.T)  # |r|^2 is the same for every centre, so it does not change the argmin
        return np.argmin(d2, axis=-1)

    def potential(self, r) -> np.ndarray:
        r = np.asarray(r, float)[..., :2]
        d2 = ((r[..., None, :] - self.centres) ** 2).sum(-1)
        return -self.depth * np.exp(-d2 / (2 * self.width**2)).sum(-1)

    def force(self, r) -> np.ndarray:
        """-grad U at r (..., 2 or 3); the shape is kept, a z component of the input is ignored and returns 0."""
        r = np.asarray(r, float)
        out = np.zeros_like(r)
        if self.depth == 0.0:
            return out
        d = r[..., None, :2] - self.centres
        e = np.exp(-(d**2).sum(-1) / (2 * self.width**2))
        out[..., :2] = -self.depth / self.width**2 * (e[..., None] * d).sum(-2)
        return out

    def barrier(self, i: int = 0, j: int | None = None) -> float:
        """U at the midpoint of the line between the centres of cells i and j (default: i's first neighbour) minus U at
        centre i: the height the sphere must climb to leave i along that line (the saddle of a hexagonal lattice)."""
        j = self.neighbours(i)[0] if j is None else j
        mid = 0.5 * (self.centres[i] + self.centres[j])
        return float(self.potential(mid) - self.potential(self.centres[i]))


@lru_cache(maxsize=8)
def _whitened_grid(n: int, span: float):
    x = (np.arange(n) + 0.5) / n * 2 * span - span
    gx, gy = np.meshgrid(x, x, indexing="ij")
    pts = np.stack([gx.ravel(), gy.ravel()], axis=1)
    w = np.exp(-0.5 * (pts**2).sum(1))
    w = w / w.sum()
    pts.flags.writeable = w.flags.writeable = False
    return pts, w


def cell_probabilities(lattice: HexLattice, mean, cov, n: int = 161, span: float = 6.0) -> np.ndarray:
    """Mass of N(mean (2,), cov (2, 2)) in each hexagon, shape (n_cells,), summing to 1.

    Midpoint rule over [-span, span]^2 of the whitened Gaussian (n^2 nodes, no random numbers), each node mapped to
    mean + L z (cov = L L^T) and assigned to a cell. The error is of the order of the node spacing (2 span / n sigma)
    times the boundary length, so it is scale free: a narrow Gaussian is as accurate as a wide one."""
    mean = np.asarray(mean, float)[:2]
    cov = np.asarray(cov, float)[:2, :2]
    cov = 0.5 * (cov + cov.T) + 1e-14 * np.eye(2)
    L = np.linalg.cholesky(cov)
    z, wgt = _whitened_grid(n, span)
    cells = lattice.cell_of(mean + z @ L.T)
    return np.bincount(cells, weights=wgt, minlength=lattice.n_cells)


def stop_cell_probabilities(lattice: HexLattice, m0, P0, theta, h: int, dt: float, **kw) -> np.ndarray:
    """p(cell) of the stop point: coast the Gaussian state N(m0, P0) of predict.py for h steps (zero drive, with the
    lattice force if depth > 0), then take the mass of the sphere position (x, y) at the end of the horizon."""
    from . import predict

    means, covs = predict.rollout(m0, P0, np.zeros(3), theta, h, dt, mode="coast", lattice=lattice)
    return cell_probabilities(lattice, means[-1, :2], covs[-1, :2, :2], **kw)
