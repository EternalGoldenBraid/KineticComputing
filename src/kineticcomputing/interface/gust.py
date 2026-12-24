"""Local gust effector on the planar substrate (WP7.20, proposal): one pointer, one size.

    p = sum_n w_n r_n / sum_n w_n          pointer: weighted mean of the selected node positions (Selection weights)
    u = dp/dt                              velocity of the pointer
    G(r) = K(|r - p|) u gain,   K(d) = exp(-d^2 / 2 ell^2)

The pointer is the source of the force; ell is the one knob (ell -> infinity is a global wind along u). `mode` is the
switch for a later sink (force toward p); only "source" is implemented. Nothing reads a cue.

Carrier. The wave substrate stays as the carrier: `set_flux_drive` writes G(r) on the plane grid (the same on every z
layer, no z component) as `flux.drive` instead of the Gaussian node injection of `Flux._set_drive`, and the unchanged
`Flux.step` turns it into F, P; the sphere samples F as before. It adds no state, the planar `wind_tpc.Substrate` is the
same law, and a uniform gust is the uniform wind (with `shaped=True` the dead zone and saturation of `Flux.shape` apply,
and ell -> infinity with gain 1 is exactly the drive of `Flux(substrate="uniform")` for v_mean = u, tested). The
predictor's wind state s = (F, P) is the carrier state: causal, cue free, local where the gust acted.

`gust_force(r, p, u, ell, gain)` is the same G(r) as an instantaneous push for use without a carrier (the sphere force
m r'' = G(r) - grad U - gamma r'). Pure numpy.
"""

import numpy as np

V_DEAD = 0.03
V_FULL = 0.3


def shape(v, v_dead: float = V_DEAD, v_full: float = V_FULL) -> np.ndarray:
    """Dead zone and saturation of Flux.shape, on the last axis: |v| below v_dead gives 0, above v_full gives unit length."""
    v = np.asarray(v, float)
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    g = np.clip((n - v_dead) / (v_full - v_dead), 0.0, 1.0)
    return np.where(n > 1e-9, v / np.maximum(n, 1e-9) * g, 0.0)


def pointer(nodes_pos, weights=None, ok=None):
    """p = weighted mean of the node positions (N, 2 or 3 -> 2); None if the total weight is 0 (nobody to point)."""
    pos = np.asarray(nodes_pos, float)[:, :2]
    w = np.ones(len(pos)) if weights is None else np.asarray(weights, float)
    if ok is not None:
        w = w * np.asarray(ok, float)
    s = w.sum()
    return None if s <= 0 else (w[:, None] * pos).sum(0) / s


def gust(r, p, u, ell: float, gain: float = 1.0, mode: str = "source", shaped: bool = False) -> np.ndarray:
    """G at points r (..., 2): K(|r - p|) u gain, the pointer at p (2,) moving with velocity u (2,)."""
    if mode != "source":
        raise NotImplementedError("only mode='source' is implemented (a sink would point toward p)")
    r = np.asarray(r, float)[..., :2]
    d2 = ((r - np.asarray(p, float)[:2]) ** 2).sum(-1)
    K = np.exp(-d2 / (2.0 * ell**2))
    g = K[..., None] * np.asarray(u, float)[:2]
    return gain * (shape(g) if shaped else g)


def gust_force(r, p, u, ell: float, gain: float = 1.0, mode: str = "source") -> np.ndarray:
    """The force (3,) on a sphere at r (2 or 3 numbers) from a pointer at p with velocity u; the z component is 0."""
    return np.append(gust(np.asarray(r, float)[:2], p, u, ell, gain, mode), 0.0)


def set_flux_drive(flux, p, u, ell: float, gain: float = 1.0, mode: str = "source", shaped: bool = True) -> None:
    """Carrier hook: write G on the plane grid of a controlmode.Flux as its drive (call after observe, before step).

    p, u in cube coordinates (as flux.nodes); p = None (nobody in view) gives zero drive. The drive has the units of
    shape(v): Flux.step multiplies it by kappa, as for the uniform substrate."""
    flux.drive[:] = 0.0
    if p is None:
        return
    g = np.linspace(-1.0, 1.0, flux.n)
    gx, gy = np.meshgrid(g, g, indexing="ij")
    flux.drive[..., :2] = gust(np.stack([gx, gy], -1), p, u, ell, gain, mode, shaped)[:, :, None, :]


class PointerTracker:
    """Pointer and its velocity from successive frames: p from `pointer`, u = (p_t - p_{t-1}) / dt, smoothed by the
    exponential factor `smooth` in [0, 1) (0 = none). u is 0 on the first frame and when the pointer was lost."""

    def __init__(self, smooth: float = 0.0):
        self.smooth = smooth
        self.p = None
        self.t = None
        self.u = np.zeros(2)

    def __call__(self, nodes_pos, weights, ok, t: float):
        p = pointer(nodes_pos, weights, ok)
        if p is None or self.p is None or t <= self.t:
            self.u = np.zeros(2)
        else:
            self.u = self.smooth * self.u + (1 - self.smooth) * (p - self.p) / (t - self.t)
        self.p, self.t = p, t
        return p, self.u.copy()
