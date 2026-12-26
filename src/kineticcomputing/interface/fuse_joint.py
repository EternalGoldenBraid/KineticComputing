"""Joint camera fusion (proposal): one latent state, one Gaussian observation factor per camera that has a detection.

    x_t = node positions (N, 2) in the common plane, with velocities: per node s = (px, py, vx, vy)
    prior   constant-velocity dynamics with white-noise acceleration q (a Kalman prediction)
    factor  camera c, node i:  y_ci = A_c p_i + b_c + e,  e ~ N(0, R_ci I),
            R_ci = (bias_c^2 + sd_c^2 / max(conf_ci, conf_min)) / trust_c
    update  information form: Lambda = P_pred^-1 + sum_c H_c^T R_c^-1 H_c,  mean = Lambda^-1 (P_pred^-1 m_pred + sum_c H_c^T R_c^-1 (y_c - b_c))

A camera without a detection of a node in a frame (ok False, or not in the dict, or deselected) contributes no factor for it.
The per-frame posterior is the filtering marginal of the batch MAP over the whole history under the same model (tested), so
this is joint estimation, not a blend of per-camera estimates. `share` gives the fraction of each node's observation
information that each camera supplied, so a UI can show which camera dominates. Pure numpy; no estimator imports.

    jf = JointFuser(33, {"rgb": Camera(sd=0.02), "ir": Camera.from_mapping(mapping_ir_to_rgb, sd=0.04, bias=0.01)})
    post = jf.update(t, {"rgb": (y, conf, ok), "ir": (y, conf, ok)})    # y (N, 2) in each camera's own coordinates
    post.mean, post.cov, post.ok, post.share, post.cams

Cameras whose points are already in the common frame (e.g. through a homography `fuse.Mapping`) use `Camera()` (A = I, b = 0)
with the mapped points.
"""

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class Camera:
    """y = A x + b + noise in the camera's own coordinates (x in the common plane). sd: base noise sd in those units (at
    confidence 1); bias: per-camera floor on the sd that detection confidence cannot remove; conf_min caps the inflation."""

    A: np.ndarray = field(default_factory=lambda: np.eye(2))
    b: np.ndarray = field(default_factory=lambda: np.zeros(2))
    sd: float = 0.02
    bias: float = 0.0
    conf_min: float = 0.05

    @classmethod
    def from_mapping(cls, mapping, **kw) -> "Camera":
        """From a `fuse.Mapping` (camera coordinates -> common frame, similarity only): x = L y + t, so y = L^-1 (x - t)."""
        if mapping.kind != "similarity":
            raise ValueError("only a similarity maps to a linear factor; map the points with the homography instead")
        L, t = mapping.M[:, :2], mapping.M[:, 2]
        Li = np.linalg.inv(L)
        return cls(Li, -Li @ t, **kw)


@dataclass(frozen=True)
class Posterior:
    t: float
    mean: np.ndarray  # (N, 2) positions; NaN where not ok
    cov: np.ndarray  # (N, 2, 2) position covariance
    ok: np.ndarray  # (N,) bool: position sd below sd_ok
    share: np.ndarray  # (N, C) fraction of this frame's observation information from each camera (0 where none)
    cams: tuple[str, ...]
    vel: np.ndarray  # (N, 2) velocity mean

    def sd(self) -> np.ndarray:
        return np.sqrt(np.trace(self.cov, axis1=-2, axis2=-1) / 2.0)

    def dominant(self) -> list:
        """Per node the camera with the largest share this frame, None where no camera observed it."""
        return [self.cams[int(np.argmax(s))] if s.sum() > 0 else None for s in self.share]


def trust_from_blend(w: float, eps: float = 1e-3) -> tuple[float, float]:
    """The blend slider (weight w of the second camera) as trust factors (first, second): R_c is divided by the trust, so
    w = 0.5 trusts both equally. Not the same as fuse.blend: with both cameras present the joint weights also follow the noise."""
    w = float(np.clip(w, 0.0, 1.0))
    return max(1.0 - w, eps) * 2.0, max(w, eps) * 2.0


class JointFuser:
    def __init__(self, n_nodes: int, cameras: dict, q: float = 5.0, sd_ok: float = 0.5, p0: float = 1e4, v0: float = 1e2):
        self.n, self.cams, self.q, self.sd_ok = n_nodes, dict(cameras), q, sd_ok
        self.p0, self.v0 = p0, v0
        self.trust = {c: 1.0 for c in self.cams}
        self.active = set(self.cams)
        self.reset()

    def reset(self) -> None:
        self.m = np.zeros((self.n, 4))
        self.P = np.tile(np.diag([self.p0, self.p0, self.v0, self.v0]), (self.n, 1, 1))
        self.t = None

    def set_trust(self, cam: str, trust: float) -> None:
        self.trust[cam] = max(float(trust), 1e-6)

    def set_active(self, names) -> None:
        """The camera multiselect: only these cameras contribute factors."""
        self.active = {c for c in names if c in self.cams}

    def _predict(self, dt: float) -> None:
        F = np.eye(4)
        F[0, 2] = F[1, 3] = dt
        Q = np.zeros((4, 4))
        for a in (0, 1):
            Q[a, a], Q[a, a + 2], Q[a + 2, a], Q[a + 2, a + 2] = dt**3 / 3, dt**2 / 2, dt**2 / 2, dt
        self.m = self.m @ F.T
        self.P = F @ self.P @ F.T + self.q * Q

    def update(self, t: float, obs: dict) -> Posterior:
        """obs: {camera: (y (N, 2), conf (N,) or None, ok (N,) bool or None)}. Returns the posterior at t. A non-increasing t
        is a re-observation at the same time (no prediction)."""
        if self.t is not None and t > self.t:
            self._predict(t - self.t)
        self.t = t if self.t is None else max(self.t, t)
        cams = tuple(self.cams)
        Pinv = np.linalg.inv(self.P)
        Lam, eta = Pinv.copy(), np.einsum("nij,nj->ni", Pinv, self.m)
        info = np.zeros((self.n, len(cams)))
        for k, c in enumerate(cams):
            if c not in self.active or c not in obs:
                continue
            y, conf, ok = obs[c]
            cam = self.cams[c]
            y = np.asarray(y, float)[:, :2]
            v = np.isfinite(y).all(1) if ok is None else np.asarray(ok, bool) & np.isfinite(y).all(1)
            cf = np.ones(self.n) if conf is None else np.clip(np.nan_to_num(np.asarray(conf, float), nan=0.0), 0.0, 1.0)
            r = (cam.bias**2 + cam.sd**2 / np.maximum(cf, cam.conf_min)) / self.trust[c]
            w = np.where(v, 1.0 / r, 0.0)  # information weight per node
            H = np.zeros((2, 4))
            H[:, :2] = cam.A
            HtH = H.T @ H
            Lam += w[:, None, None] * HtH
            res = np.where(v[:, None], y - cam.b, 0.0)
            eta += w[:, None] * (res @ H)
            info[:, k] = w * float(np.trace(cam.A.T @ cam.A))
        self.P = np.linalg.inv(Lam)
        self.m = np.einsum("nij,nj->ni", self.P, eta)
        tot = info.sum(1, keepdims=True)
        share = np.divide(info, tot, out=np.zeros_like(info), where=tot > 0)
        cov = self.P[:, :2, :2].copy()
        ok = np.sqrt(np.trace(cov, axis1=1, axis2=2) / 2.0) < self.sd_ok
        mean = np.where(ok[:, None], self.m[:, :2], np.nan)
        return Posterior(self.t, mean, cov, ok, share, cams, self.m[:, 2:].copy())
