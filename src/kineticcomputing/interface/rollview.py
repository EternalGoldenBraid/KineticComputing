"""Rollout visual (WP7.4): the predicted sphere path with a covariance tube, from predict.rollout (Cairn).

`held` continues the present drive; `coast` sets it to zero (where the sphere stops if you let go). A visual aid only:
the reduced model is exact for the uniform substrate and local for the spatial one, and ignores walls and the speed cap.
"""

import numpy as np

from . import predict as PR
from . import theme as T

HORIZON, DT = 1.5, 0.05  # seconds ahead; the visual steps coarser than the sphere (30 steps)
P0_SD = (0.01, 0.03, 0.05, 0.2)  # initial std of r, v, F, dF/dt


def theta_of(fx, sphere) -> PR.Theta:
    if fx.dynamics == "second" and fx.rho > 0:
        return PR.Theta(fx.rho, fx.gamma_s, fx.k_s, fx.kappa * fx.gain_mod, sphere.mass, sphere.gamma)
    return PR.Theta(0.0, 1.0, 1.0 / fx.tau_s, fx.kappa * fx.gain_mod, sphere.mass, sphere.gamma)  # first order: F' = kappa u - F / tau_s


def predict_path(fx, sphere, mode: str, cue=None, horizon: float = HORIZON, dt: float = DT):
    """(means (h, 12), covs, loss): the rollout from the present state; loss is the KL trajectory loss to `cue` or None."""
    r = sphere.r
    spatial = fx.substrate == "spatial"
    F = fx.force(r)
    P = fx.sample(r, fx.mom) if spatial else fx.pmom
    u = fx.sample(r, fx.drive) * fx.gain_mod if spatial else fx.shape(fx.v_mean)
    m0 = np.concatenate([r, sphere.v, F, P])
    P0 = np.diag(np.repeat(np.square(P0_SD), 3))
    th = theta_of(fx, sphere)
    h = max(int(round(horizon / dt)), 1)
    means, covs = PR.rollout(m0, P0, u, th, h, dt, mode)
    loss = None
    if cue is not None:
        zm, zc = PR.output_moments(means, covs, th)
        tm, tc = PR.default_target(cue, h)
        loss = PR.trajectory_loss(zm, zc, tm, tc)
    return means, covs, loss


def _ellipse(cam, mean, cov, nsig=2.0, n=24):
    """2D outline of the projected covariance: the 3D covariance pushed through the local Jacobian of the camera."""
    c0 = np.asarray(cam.project(mean)[0], float)
    J = np.stack([np.asarray(cam.project(mean + e)[0], float) - c0 for e in 1e-3 * np.eye(3)], axis=1) / 1e-3
    w, V = np.linalg.eigh(J @ cov @ J.T)
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return c0 + (V @ (nsig * np.sqrt(np.maximum(w, 0))[:, None] * np.stack([np.cos(a), np.sin(a)])) ).T


def draw_rollout(pg, surf, cam, means, covs, colour, every: int = 5) -> None:
    out = np.flatnonzero((np.abs(means[:, 0:3]) > 1.0).any(axis=1))  # the model has no walls: draw only the part inside the cube
    if len(out):
        means, covs = means[: out[0]], covs[: out[0]]
    if len(means) < 2:
        return
    pts = [cam.project(m[0:3])[0] for m in means]
    layer = pg.Surface(surf.get_size(), pg.SRCALPHA)
    n = len(means)
    for k in range(every - 1, n, every):
        poly = _ellipse(cam, means[k, 0:3], covs[k, 0:3, 0:3])
        fade = 1.0 - 0.6 * k / n
        pg.draw.polygon(layer, (*colour, int(110 * fade)), poly)
        pg.draw.polygon(layer, (*colour, int(200 * fade)), poly, 1)
    surf.blit(layer, (0, 0))
    pg.draw.lines(surf, colour, False, pts, 2)
    pg.draw.circle(surf, colour, pts[-1], 4)


MODE_COLOUR = {"held": T.LILAC, "coast": T.MIST}
