"""Multi-view 3D fusion with calibrated cameras (WP7.25 / WP7.6, proposal).

    latent  per node s = (X, V): 3D position and velocity in the reference camera's world frame, one global scale
    prior   constant-velocity dynamics with white-noise acceleration q (as `fuse_joint.JointFuser`)
    factor  camera c, node i:  y_ci = proj(K_c (R_c X_i + t_c)) + e,  e ~ N(0, R_ci I) in pixels,
            R_ci = (bias_c^2 + sd_c^2 / max(conf_ci, conf_min)) / trust_c
    update  iterated Gauss-Newton on  |s - s_pred|^2_{P^-1} + sum_c |y_c - h_c(X)|^2 / R_c  (an iterated EKF); the posterior
            covariance is the inverse of the Gauss-Newton information at the solution.

A camera with no new detection of a node (ok False, or not in the dict, or deselected) adds no factor for it. A node is initialised
on its first detections: triangulated if two or more cameras see it, otherwise placed on the ray at `depth0` with a wide prior, so a
single camera leaves the depth at the prior and `depth_sd` says so. With a small baseline (e.g. RGB and IR of one laptop camera) the
triangulation is nearly degenerate and `depth_sd` stays large: that is the honest answer, not a failure.

Requirements. Poses and K come from `calibrate_online` (`state()[cam]['pose']`, one global scale; units of the translation are the
units of the posterior). All cameras' timestamps must be on the common clock (`SyncResult.to_ref`) before `update(t, ...)`; the
fuser does not correct offsets, and an offset of dt shows up as an error of about |V| dt. A wrong pose shows as reprojection error
(`Posterior3D.reproj`) and as a biased position, not as a larger covariance: the model trusts the calibration, so check `reproj`.

    f3 = Fuser3D(33, {"rgb": Camera3D(pose_rgb, sd=2.0), "ir": Camera3D(pose_ir, sd=3.0, bias=1.0)})
    post = f3.update(t, {"rgb": (y_px, conf, ok), "ir": (y_px, conf, ok)})      # y (N, 2) pixels in each camera
    post.mean, post.cov, post.ok, post.share, post.depth_sd, post.reproj, post.dominant()
    f3.set_pose("ir", new_pose)                                                  # after a re-calibration
"""

from dataclasses import dataclass

import numpy as np

from .camgeom import CameraPose


@dataclass(frozen=True)
class Camera3D:
    """A calibrated camera: pose (R, t, K) in the reference frame. sd: pixel noise sd at confidence 1; bias: pixel floor that
    confidence cannot remove; conf_min caps the inflation."""

    pose: CameraPose
    sd: float = 2.0
    bias: float = 0.0
    conf_min: float = 0.05


@dataclass(frozen=True)
class Posterior3D:
    t: float
    mean: np.ndarray  # (N, 3) positions in the reference frame; NaN where not ok
    cov: np.ndarray  # (N, 3, 3)
    ok: np.ndarray  # (N,) bool: position sd below sd_ok
    share: np.ndarray  # (N, C) fraction of this frame's observation information from each camera
    cams: tuple
    vel: np.ndarray  # (N, 3)
    depth_sd: np.ndarray  # (N,) sd of the position along the reference camera's optical axis (z)
    reproj: np.ndarray  # (N, C) pixel distance between each camera's detection and the projected posterior; NaN without a factor

    def sd(self) -> np.ndarray:
        return np.sqrt(np.trace(self.cov, axis1=-2, axis2=-1) / 3.0)

    def dominant(self) -> list:
        return [self.cams[int(np.argmax(s))] if s.sum() > 0 else None for s in self.share]

    def reproj_median(self) -> dict:
        """Median reprojection error in px per camera over the nodes it observed this frame (nan if none)."""
        with np.errstate(all="ignore"):
            return {c: (float(np.nanmedian(self.reproj[:, k])) if np.isfinite(self.reproj[:, k]).any() else float("nan"))
                    for k, c in enumerate(self.cams)}


def bone_stats(points, edges) -> list:
    """Per-bone length statistics of a (T, N, 3) trajectory: [{bone, mean, sd, cv, n}] over the frames where both ends are finite.

    A rigid bone has a constant length: with a wrong calibration (scale or pose) triangulated bones stretch and shrink with motion,
    so a large cv is the honest, ground-truth-free warning."""
    P = np.asarray(points, float)
    out = []
    for a, b in edges:
        d = np.linalg.norm(P[:, a] - P[:, b], axis=1)
        d = d[np.isfinite(d)]
        m = float(d.mean()) if len(d) else float("nan")
        sd = float(d.std()) if len(d) > 1 else float("nan")
        out.append({"bone": (int(a), int(b)), "mean": m, "sd": sd, "cv": sd / m if len(d) > 1 and m > 0 else float("nan"), "n": int(len(d))})
    return out


def unproject(pose: CameraPose, pts_px):
    """Rays through pixel points in the reference frame: (origin (3,), unit directions (N, 3)). The point is origin + s * direction, s > 0."""
    p = np.asarray(pts_px, float)
    d_cam = np.c_[(p[:, 0] - pose.K[0, 2]) / pose.K[0, 0], (p[:, 1] - pose.K[1, 2]) / pose.K[1, 1], np.ones(len(p))]
    d = d_cam @ pose.R  # R^T applied to row vectors
    return pose.centre, d / np.linalg.norm(d, axis=1, keepdims=True)


def _sym(A):
    return 0.5 * (A + A.transpose(0, 2, 1))


def _solve(Lam, rhs):
    """Batched solve that never raises: a singular or non-finite system falls back to the pseudo-inverse, then to a zero step."""
    Lam = _sym(Lam) + 1e-9 * np.eye(Lam.shape[-1])
    try:
        out = np.linalg.solve(Lam, rhs[..., None])[..., 0]
    except np.linalg.LinAlgError:
        out = np.einsum("nij,nj->ni", np.linalg.pinv(np.nan_to_num(Lam)), np.nan_to_num(rhs))
    return np.where(np.isfinite(out), out, 0.0)


def _inv(Lam):
    Lam = _sym(Lam) + 1e-9 * np.eye(Lam.shape[-1])
    try:
        return np.linalg.inv(Lam)
    except np.linalg.LinAlgError:
        return np.linalg.pinv(np.nan_to_num(Lam))


def _project(pose: CameraPose, X: np.ndarray):
    """Pixels (N,2), camera-frame points (N,3) and the (N,2,3) Jacobian of the pixels w.r.t. the world point."""
    c = X @ pose.R.T + pose.t
    z = np.maximum(c[:, 2], 1e-6)
    fx, fy = pose.K[0, 0], pose.K[1, 1]
    u = np.stack([fx * c[:, 0] / z + pose.K[0, 2], fy * c[:, 1] / z + pose.K[1, 2]], 1)
    Jp = np.zeros((len(X), 2, 3))
    Jp[:, 0, 0], Jp[:, 0, 2] = fx / z, -fx * c[:, 0] / z**2
    Jp[:, 1, 1], Jp[:, 1, 2] = fy / z, -fy * c[:, 1] / z**2
    return u, c, Jp @ pose.R


class Fuser3D:
    def __init__(self, n_nodes: int, cameras: dict, q: float = 1.0, sd_ok: float = 0.25, depth0: float = 1.0, v0: float = 1.0,
                 iters: int = 6, gate_px: float = 20.0, history: int = 600, adapt_r: float = 0.1):
        self.n, self.cams, self.q, self.sd_ok, self.depth0, self.v0, self.iters = n_nodes, dict(cameras), q, sd_ok, depth0, v0, iters
        self.gate_px, self.history, self.adapt_r = gate_px, history, float(np.clip(adapt_r, 0.0, 1.0))
        self.trust = {c: 1.0 for c in self.cams}
        self.active = set(self.cams)
        self.reset()

    def reset(self) -> None:
        self.m = np.zeros((self.n, 6))
        self.P = np.tile(np.diag([self.depth0**2] * 3 + [self.v0**2] * 3), (self.n, 1, 1))
        self.init = np.zeros(self.n, bool)
        self.t = None
        self._r_extra = {c: 0.0 for c in self.cams}
        self._times, self._means, self._traces = [], [], []

    def eff_sd(self, cam) -> float:
        """Current effective pixel std for `cam` (base sd/bias plus online residual-calibrated variance)."""
        c = self.cams[cam]
        return float(np.sqrt(c.bias**2 + c.sd**2 + self._r_extra.get(cam, 0.0)))

    def cov_trace(self):
        """(times (T,), trace of the 3x3 position covariance (T, N)) over the retained history: the filter's own uncertainty."""
        return np.array(self._times), np.array(self._traces)

    def trajectory(self) -> np.ndarray:
        """(T, N, 3) posterior means over the retained history (NaN where not ok)."""
        return np.array(self._means)

    def bone_stats(self, edges) -> list:
        return bone_stats(self.trajectory(), edges) if self._means else []

    def unproject(self, cam, pts_px):
        return unproject(self.cams[cam].pose, pts_px)

    def set_trust(self, cam, trust: float) -> None:
        self.trust[cam] = max(float(trust), 1e-6)

    def set_active(self, names) -> None:
        self.active = {c for c in names if c in self.cams}

    def set_pose(self, cam, pose: CameraPose) -> None:
        """Replace a camera's pose after a re-calibration; the state is kept (it lives in the reference frame)."""
        c = self.cams[cam]
        self.cams[cam] = Camera3D(pose, c.sd, c.bias, c.conf_min)
        self._r_extra[cam] = 0.0

    def _predict(self, dt: float) -> None:
        F = np.eye(6)
        F[:3, 3:] = np.eye(3) * dt
        Q = np.zeros((6, 6))
        Q[:3, :3] = np.eye(3) * dt**3 / 3
        Q[:3, 3:] = Q[3:, :3] = np.eye(3) * dt**2 / 2
        Q[3:, 3:] = np.eye(3) * dt
        self.m = self.m @ F.T
        self.P = F @ self.P @ F.T + self.q * Q

    def _noise(self, c, conf, v):
        cam = self.cams[c]
        cf = np.ones(self.n) if conf is None else np.clip(np.nan_to_num(np.asarray(conf, float), nan=0.0), 0.0, 1.0)
        r = (cam.bias**2 + cam.sd**2 / np.maximum(cf, cam.conf_min) + self._r_extra.get(c, 0.0)) / self.trust[c]
        with np.errstate(all="ignore"):
            w = np.where(v, 1.0 / r, 0.0)
        return np.where(np.isfinite(w), w, 0.0)

    def _initialise(self, data):
        """data: {cam: (y, v)}. Triangulate (>= 2 cameras) or back-project at depth0 (1 camera) the nodes not yet initialised."""
        for i in np.flatnonzero(~self.init):
            seen = [c for c, (y, v) in data.items() if v[i]]
            if not seen:
                continue
            if len(seen) >= 2:
                A = []
                for c in seen:
                    p = self.cams[c].pose
                    x = (data[c][0][i] - p.K[:2, 2]) / np.array([p.K[0, 0], p.K[1, 1]])
                    P = p.P
                    A += [x[0] * P[2] - P[0], x[1] * P[2] - P[1]]
                X = np.linalg.svd(np.array(A))[2][-1]
                X = X[:3] / X[3] if abs(X[3]) > 1e-12 else None
                if X is None or not np.isfinite(X).all():
                    seen = seen[:1]
                else:
                    self.m[i, :3] = X
            if len(seen) == 1:
                p = self.cams[seen[0]].pose
                ray = np.linalg.inv(p.K) @ np.array([*data[seen[0]][0][i], 1.0])
                self.m[i, :3] = p.R.T @ (ray / ray[2] * self.depth0 - p.t)
            self.init[i] = True

    def _relocalise(self, data):
        """A node seen by two or more cameras whose predicted position is more than the effective gate from any detection has lost
        track (a long dropout let its depth drift): forget it, so it is triangulated again from the current detections."""
        exceeded, count = np.zeros(self.n, bool), np.zeros(self.n, int)
        for c, (y, v) in data.items():
            u = _project(self.cams[c].pose, self.m[:, :3])[0]
            d = np.where(v & np.isfinite(u).all(1), np.linalg.norm(y - u, axis=1), 0.0)
            gate = max(self.gate_px, 4.0 * self.eff_sd(c))
            exceeded |= d > gate
            count += v
        lost = self.init & (count >= 2) & exceeded
        if lost.any():
            self.m[lost] = 0.0
            self.P[lost] = np.diag([self.depth0**2] * 3 + [self.v0**2] * 3)
            self.init[lost] = False

    def update(self, t: float, obs: dict) -> Posterior3D:
        """obs: {camera: (y (N, 2) px, conf (N,) | None, ok (N,) bool | None)} with t on the common clock. A non-increasing t is a
        re-observation at the same time (no prediction)."""
        if self.t is not None and t > self.t:
            self._predict(t - self.t)
        self.t = t if self.t is None else max(self.t, t)
        cams = tuple(self.cams)
        data, weights = {}, {}
        for c in cams:
            if c not in self.active or c not in obs:
                continue
            y, conf, ok = obs[c]
            y = np.asarray(y, float)[:, :2]
            v = np.isfinite(y).all(1) if ok is None else np.asarray(ok, bool) & np.isfinite(y).all(1)
            data[c], weights[c] = (np.nan_to_num(y), v), self._noise(c, conf, v)
        bad = ~(np.isfinite(self.m).all(1) & np.isfinite(self.P).all((1, 2)))
        if bad.any():  # a corrupted node restarts from the prior instead of poisoning the solve
            self.m[bad], self.init[bad] = 0.0, False
            self.P[bad] = np.diag([self.depth0**2] * 3 + [self.v0**2] * 3)
        self._relocalise(data)
        init_before = self.init.copy()
        P_before = self.P[:, :3, :3].copy()
        m_before = self.m[:, :3].copy()
        self._initialise(data)

        Pinv = _inv(self.P)
        m_pred = self.m.copy()
        x = self.m.copy()

        def cost(z):
            d = z - m_pred
            out = np.einsum("ni,nij,nj->n", d, Pinv, d)
            for c, (y, v) in data.items():
                u = _project(self.cams[c].pose, z[:, :3])[0]
                out += weights[c] * np.where(v, np.sum((y - u) ** 2, 1), 0.0)
            return out

        c0 = cost(x)
        for _ in range(self.iters):
            Lam, rhs = Pinv.copy(), -np.einsum("nij,nj->ni", Pinv, x - m_pred)
            for c, (y, v) in data.items():
                u, _, J = _project(self.cams[c].pose, x[:, :3])
                w = np.where(v & np.isfinite(u).all(1), weights[c], 0.0)
                J6 = np.concatenate([J, np.zeros((self.n, 2, 3))], 2)
                Lam += w[:, None, None] * np.einsum("nki,nkj->nij", J6, J6)
                rhs += w[:, None] * np.einsum("nki,nk->ni", J6, y - u)
            step = _solve(Lam, rhs)
            best, alpha = c0.copy(), np.zeros(self.n)
            for a in (1.0, 0.5, 0.25, 0.1, 0.03):  # backtracking per node: the projection is nonlinear far from the solution
                ca = cost(x + a * step)
                better = (ca < best) & (alpha == 0)
                alpha, best = np.where(better, a, alpha), np.where(better, ca, best)
            x = x + alpha[:, None] * step
            c0 = best
            if np.abs(alpha[:, None] * step[:, :3]).max() < 1e-7:
                break
        info = np.zeros((self.n, len(cams)))
        reproj = np.full((self.n, len(cams)), np.nan)
        Lam = Pinv.copy()
        for k, c in enumerate(cams):
            if c not in data:
                continue
            y, v = data[c]
            u, _, J = _project(self.cams[c].pose, x[:, :3])
            w = np.where(v & np.isfinite(u).all(1), weights[c], 0.0)
            J6 = np.concatenate([J, np.zeros((self.n, 2, 3))], 2)
            JtJ = np.einsum("nki,nkj->nij", J6, J6)
            Lam += w[:, None, None] * JtJ
            info[:, k] = w * np.trace(JtJ, axis1=1, axis2=2)
            reproj[:, k] = np.where(w > 0, np.linalg.norm(y - u, axis=1), np.nan)
        P = _inv(Lam)
        w, V = np.linalg.eigh(0.5 * (P + P.transpose(0, 2, 1)))
        # the nearly unobserved depth next to well-conditioned lateral directions is ill-conditioned: keep P positive definite
        self.m, self.P = x, np.einsum("nij,nj,nkj->nik", V, np.maximum(w, 1e-10), V)
        if self.adapt_r > 0.0:
            # Online observation variance calibration combining post-update residual matching
            # E[||y - h(x+)||^2 + tr(J P+ J^T)] = 2 R_c (catches simultaneous cross-camera disagreement)
            # and pre-update innovation matching E[||y - h(m-)||^2 - tr(J P- J^T)] = 2 R_c
            # (catches alternating single-camera ticks pulling the mean back and forth).
            P3 = self.P[:, :3, :3]
            for k, c in enumerate(cams):
                if c not in data:
                    continue
                y, v = data[c]
                u, _, J = _project(self.cams[c].pose, x[:, :3])
                valid = init_before & v & np.isfinite(u).all(1) & np.isfinite(reproj[:, k])
                if valid.any():
                    res2 = reproj[valid, k] ** 2
                    proj_var = np.einsum("nij,njk,nik->n", J[valid], P3[valid], J[valid])
                    r_res = 0.5 * float(np.median(res2 + np.maximum(proj_var, 0.0)))
                    u_pre, _, J_pre = _project(self.cams[c].pose, m_before[valid])
                    innov2 = np.sum((y[valid] - u_pre) ** 2, axis=1)
                    pred_var = np.einsum("nij,njk,nik->n", J_pre, P_before[valid], J_pre)
                    r_innov = 0.5 * float(np.median(np.maximum(0.0, innov2 - np.maximum(pred_var, 0.0))))
                    r_hat = max(r_res, r_innov)
                    cam = self.cams[c]
                    r_base = cam.bias**2 + cam.sd**2
                    excess = max(0.0, r_hat - r_base)
                    prev = self._r_extra.get(c, 0.0)
                    self._r_extra[c] = (1.0 - self.adapt_r) * prev + self.adapt_r * excess
            if len(self.active) == 2:
                # Two disagreeing cameras cannot disambiguate which one is miscalibrated;
                # share excess variance symmetrically to prevent winner-take-all collapse.
                a2 = tuple(self.active)
                shared = 0.5 * (self._r_extra.get(a2[0], 0.0) + self._r_extra.get(a2[1], 0.0))
                self._r_extra[a2[0]] = self._r_extra[a2[1]] = shared
        tot = info.sum(1, keepdims=True)
        share = np.divide(info, tot, out=np.zeros_like(info), where=tot > 0)
        cov = self.P[:, :3, :3].copy()
        ok = self.init & (np.sqrt(np.trace(cov, axis1=1, axis2=2) / 3.0) < self.sd_ok)
        mean = np.where(ok[:, None], self.m[:, :3], np.nan)
        self._times.append(self.t), self._means.append(mean), self._traces.append(np.trace(cov, axis1=1, axis2=2))
        if len(self._times) > self.history:
            del self._times[0], self._means[0], self._traces[0]
        return Posterior3D(self.t, mean, cov, ok, share, cams, self.m[:, 3:].copy(), np.sqrt(np.maximum(cov[:, 2, 2], 0)), reproj)
