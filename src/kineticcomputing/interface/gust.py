"""Local gust effector on the planar substrate (WP7.20, proposal).

A gust is the drive of the substrate with a finite reach ell instead of the whole body driving everything:

    G(r) = shape( sum_n m_n K(|r - r_n|) u_n ),      K(d) = exp(-d^2 / 2 ell^2),      m_n = 1/N over the nodes used

r_n, u_n are plane position and velocity of node n (cube half-sides, the coordinates of the sphere), `shape` is the dead
zone and saturation of `controlmode.Flux.shape` applied to the summed vector. For ell -> infinity K = 1 and G is
shape(mean u), exactly the drive of the uniform substrate (`Flux.p`), which a test checks against the real Flux.

Carrier. The gust replaces the Gaussian node injection of `Flux._set_drive` and the wave substrate stays as the carrier:
`set_flux_drive` writes G(r) on the plane grid (the same on every z layer, zero z component) as `flux.drive`, and the
unchanged `Flux.step` turns it into F, P; the sphere samples F at its position as before. This is the cheapest consistent
option: no new state, the planar `wind_tpc.Substrate` is the same law, and a uniform gust is the uniform wind. The
predictor's wind state s = (F, P) is the carrier state, so it is causal, cue free, and local where the gust was.

`gust_force(r, ...)` is the same G(r) as an instantaneous push, for use without a carrier (the sphere force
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


def _weights(n: int, weights, ok):
    m = np.ones(n) if weights is None else np.asarray(weights, float).copy()
    if ok is not None:
        m = m * np.asarray(ok, float)
    s = m.sum()
    return m / s if weights is None and s > 0 else m


def gust(r, nodes_pos, nodes_vel, ell: float, weights=None, ok=None, shaped: bool = True) -> np.ndarray:
    """G at points r (..., 2): shape(sum_n m_n K(|r - r_n|) u_n). nodes_pos, nodes_vel: (N, 2) (or (N, 3), z ignored).

    weights m_n (N,) default to 1/N over the nodes with `ok`; give weights to pick a pointer (e.g. one fingertip, m = 1)."""
    pos = np.asarray(nodes_pos, float)[:, :2]
    vel = np.asarray(nodes_vel, float)[:, :2]
    r = np.asarray(r, float)[..., :2]
    m = _weights(len(pos), weights, ok)
    d2 = ((r[..., None, :] - pos) ** 2).sum(-1)
    K = np.exp(-d2 / (2.0 * ell**2))
    out = np.einsum("...n,n,nc->...c", K, m, vel)
    return shape(out) if shaped else out


def gust_force(r, nodes_pos, nodes_vel, ell: float, gain: float = 1.0, weights=None, ok=None) -> np.ndarray:
    """gain * G(r) as a force (3,) for a sphere at r (2 or 3 numbers); the z component is 0."""
    g = gust(np.asarray(r, float)[:2], nodes_pos, nodes_vel, ell, weights, ok)
    return np.append(gain * g, 0.0)


def set_flux_drive(flux, nodes_pos, nodes_vel, ell: float, weights=None, ok=None) -> None:
    """Carrier hook: write G on the plane grid of a controlmode.Flux as its drive (call after observe, before step).

    nodes_pos in cube coordinates (as flux.nodes); with nobody in view (no node ok) the drive is zero. The drive has
    the units of shape(v): Flux.step multiplies it by kappa, as for the uniform substrate."""
    g = np.linspace(-1.0, 1.0, flux.n)
    gx, gy = np.meshgrid(g, g, indexing="ij")
    P = np.stack([gx, gy], -1)
    flux.drive[:] = 0.0
    if ok is not None and not np.any(ok):
        return
    flux.drive[..., :2] = gust(P, nodes_pos, nodes_vel, ell, weights, ok)[:, :, None, :]


class NodeVelocity:
    """Finite-difference node velocities from successive positions (N, 2): u = (x_t - x_{t-1}) / dt, 0 on the first frame
    and for nodes not ok in both frames. No smoothing: filter outside if needed."""

    def __init__(self):
        self.prev = None
        self.t = None
        self.ok = None

    def __call__(self, pos, ok, t: float) -> np.ndarray:
        pos = np.asarray(pos, float)[:, :2]
        ok = np.asarray(ok, bool)
        vel = np.zeros_like(pos)
        if self.prev is not None and t > self.t:
            both = ok & self.ok
            vel[both] = (pos[both] - self.prev[both]) / (t - self.t)
        self.prev, self.t, self.ok = pos.copy(), t, ok.copy()
        return vel
