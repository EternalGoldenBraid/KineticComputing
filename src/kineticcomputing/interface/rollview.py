"""Rollout visual (WP7.4): the predicted sphere path with a covariance tube, from predict.rollout (Cairn).

`coast` sets the source to zero (where the sphere stops if the wind is not driven further); the predicted path rolls the
predictor's source forecast through the same reduced wind and sphere dynamics. A visual aid only: nothing here ever applies
force to the live sphere. The reduced model is exact for the uniform substrate and local for the spatial one, and ignores
walls and the speed cap.
"""

import numpy as np

from . import predict as PR
from . import theme as T

HORIZON, DT = 1.0, 0.05  # seconds ahead; the visual steps coarser than the sphere (20 steps)
P0_SD = (0.01, 0.03, 0.05, 0.2)  # initial std of r, v, F, dF/dt


def theta_of(fx, sphere) -> PR.Theta:
    if fx.dynamics == "second" and fx.rho > 0:
        return PR.Theta(fx.rho, fx.gamma_s, fx.k_s, fx.kappa * fx.gain_mod, sphere.mass, sphere.gamma)
    return PR.Theta(0.0, 1.0, 1.0 / fx.tau_s, fx.kappa * fx.gain_mod, sphere.mass, sphere.gamma)  # first order: F' = kappa u - F / tau_s


def wind_state(fx, sphere):
    """The wind state at the sphere, s = (F, P): the force and its rate. This is all the predictor sees of the world."""
    r = sphere.r
    if fx.substrate == "spatial":
        return fx.force(r), (fx.sample(r, fx.mom) if fx.dynamics == "second" and fx.rho > 0 else np.zeros(3))
    return fx.force(r), (fx.pmom.copy() if fx.dynamics == "second" and fx.rho > 0 else np.zeros(3))


def predict_path(fx, sphere, us=None, horizon: float = HORIZON, dt: float = DT):
    """(means (h, 12), covs): the rollout from the present sphere and wind states.

    `us` is a (h, 3) source forecast from the predictor, or None for the coast reference (zero source, where the sphere
    stops if the wind stops being driven). Reads the live state, never changes it, and uses no cue.
    """
    F, P = wind_state(fx, sphere)
    m0 = np.concatenate([sphere.r, sphere.v, F, P])
    h = max(int(round(horizon / dt)), 1)
    th = theta_of(fx, sphere)
    if us is None:
        return PR.rollout(m0, np.diag(np.repeat(np.square(P0_SD), 3)), None, th, h, dt, "coast")
    return PR.rollout(m0, np.diag(np.repeat(np.square(P0_SD), 3)), us, th, h, dt, "held")


def _ellipse(cam, mean, cov, nsig=2.0, n=24):
    """2D outline of the projected covariance: the 3D covariance pushed through the local Jacobian of the camera."""
    c0 = np.asarray(cam.project(mean)[0], float)
    J = np.stack([np.asarray(cam.project(mean + e)[0], float) - c0 for e in 1e-3 * np.eye(3)], axis=1) / 1e-3
    w, V = np.linalg.eigh(J @ cov @ J.T)
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return c0 + (V @ (nsig * np.sqrt(np.maximum(w, 0))[:, None] * np.stack([np.cos(a), np.sin(a)])) ).T


def draw_rollout(pg, surf, cam, means, covs, colour, every: int = 5, label=None, font=None) -> None:
    out = np.flatnonzero((np.abs(means[:, 0:3]) > 1.0).any(axis=1))  # the model has no walls: draw only the part inside the cube
    if len(out):
        means, covs = means[: out[0]], None if covs is None else covs[: out[0]]
    if len(means) < 2:
        return
    pts = [cam.project(m[0:3])[0] for m in means]
    layer = pg.Surface(surf.get_size(), pg.SRCALPHA)
    n = len(means)
    for k in range(every - 1, n, every):
        if covs is None:
            break
        poly = _ellipse(cam, means[k, 0:3], covs[k, 0:3, 0:3])
        fade = 1.0 - 0.6 * k / n
        pg.draw.polygon(layer, (*colour, int(110 * fade)), poly)
        pg.draw.polygon(layer, (*colour, int(200 * fade)), poly, 1)
    surf.blit(layer, (0, 0))
    pg.draw.lines(surf, colour, False, pts, 2)
    pg.draw.circle(surf, colour, pts[-1], 4)
    if label and font is not None:  # horizon tick across the path end and its time
        d = np.array(pts[-1]) - np.array(pts[-2])
        nrm = np.array([-d[1], d[0]]) / max(float(np.linalg.norm(d)), 1e-9)
        pg.draw.line(surf, colour, np.array(pts[-1]) - 8 * nrm, np.array(pts[-1]) + 8 * nrm, 2)
        img = font.render(label, True, colour)
        box = img.get_rect(midbottom=(pts[-1][0], pts[-1][1] - 12))  # above the tick, on a ground patch so it never fights a cell label
        pg.draw.rect(surf, T.BG, box.inflate(8, 2), border_radius=3)
        surf.blit(img, box)


COAST_COLOUR = T.lerp(T.SAGE, T.BG, 0.45)  # dim: the reference
PREDICT_COLOUR = T.ACCENT
