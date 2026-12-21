"""Inference: MAP estimate of a Model by Levenberg-Marquardt with sparse direct solves."""

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve

from .model import Model


def map_estimate(model: Model, x0: np.ndarray, max_iter: int = 30) -> tuple[np.ndarray, dict]:
    """Minimise 0.5 * ||r(x)||^2 where r stacks the whitened factor residuals."""
    shape = (model.n_frames, model.n_joints, 3)
    x = x0.ravel().astype(float).copy()
    r = model.residual(x)
    cost = 0.5 * r @ r
    lam, eye = 1e-9, sp.identity(x.size, format="csc")
    for it in range(1, max_iter + 1):
        J = model.jacobian(x)
        H, g = (J.T @ J).tocsc(), J.T @ r
        while True:
            dx = spsolve(H + lam * eye, -g)
            r_new = model.residual(x + dx)
            cost_new = 0.5 * r_new @ r_new
            if cost_new <= cost:
                break
            lam *= 10
            if lam > 1e8:
                return x.reshape(shape), {"nfev": it, "cost": float(cost), "status": 0}
        x, r, lam = x + dx, r_new, max(lam / 10, 1e-12)
        done = cost - cost_new <= 1e-10 * cost or np.abs(dx).max() < 1e-9
        cost = cost_new
        if done:
            break
    return x.reshape(shape), {"nfev": it, "cost": float(cost), "status": 1}
