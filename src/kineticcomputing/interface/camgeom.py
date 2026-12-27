"""Two-camera geometry from matched keypoints (WP7.25, proposal). Pure numpy; no frames, numbers only.

    K = intrinsics(width, height, hfov_deg=60)                    # pinhole guess from a field of view
    cal = calibrate(K1, K2, frames, size1, size2, scale=...)       # frames: [(pts1 (N,2) px, pts2 (N,2) px, ok (N,) | None)]
    cal.pose1, cal.pose2, cal.verdict, cal.reasons, cal.reproj_px, cal.rotation_sd_deg

Camera 1 is the world frame: x2 = R X + t. Without a known length, t (and the 3D points) are up to scale (|t| = 1).
Scale comes from `scale=((i, j, length_m), ...)`: node pairs of known 3D distance (e.g. hand bones) measured in the triangulated points.
The honesty metric is the reprojection error (px and normalised, per camera and per node) plus the epipolar (Sampson) distance:
the essential matrix is fitted to the same points it is then tested on, so a small number means self-consistent, not correct, hence the
bootstrap over frames and the degeneracy flags (little parallax, planar points)."""

from dataclasses import dataclass, field

import numpy as np


def intrinsics(width: float, height: float, hfov_deg: float = 60.0, f: float | None = None) -> np.ndarray:
    """Pinhole K with the principal point at the image centre and square pixels. `f` (px) overrides the field-of-view guess."""
    f = f if f is not None else 0.5 * width / np.tan(np.radians(hfov_deg) / 2)
    return np.array([[f, 0, width / 2], [0, f, height / 2], [0, 0, 1.0]])


def normalise(pts: np.ndarray, K: np.ndarray) -> np.ndarray:
    p = np.asarray(pts, float)
    return (p - K[:2, 2]) / np.array([K[0, 0], K[1, 1]])


@dataclass
class CameraPose:
    R: np.ndarray
    t: np.ndarray
    K: np.ndarray

    @property
    def P(self) -> np.ndarray:
        return np.hstack([self.R, self.t.reshape(3, 1)])

    @property
    def centre(self) -> np.ndarray:
        return -self.R.T @ self.t

    def project(self, X: np.ndarray) -> np.ndarray:
        """3D points (N,3) in the world frame -> pixels (N,2); nan where behind the camera."""
        c = np.asarray(X, float) @ self.R.T + self.t
        z = np.where(c[:, 2] > 1e-9, c[:, 2], np.nan)
        return np.stack([self.K[0, 0] * c[:, 0] / z + self.K[0, 2], self.K[1, 1] * c[:, 1] / z + self.K[1, 2]], 1)


def _skew(t):
    return np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]])


def _eight_point(x1, x2):
    A = np.stack([x2[:, 0] * x1[:, 0], x2[:, 0] * x1[:, 1], x2[:, 0], x2[:, 1] * x1[:, 0], x2[:, 1] * x1[:, 1], x2[:, 1],
                  x1[:, 0], x1[:, 1], np.ones(len(x1))], 1)
    _, s, vt = np.linalg.svd(A)
    U, _, Vt = np.linalg.svd(vt[-1].reshape(3, 3))
    return U @ np.diag([1, 1, 0]) @ Vt, s


def sampson(E, x1, x2):
    """Sampson distance (normalised units) of each correspondence to the epipolar constraint x2' E x1 = 0."""
    h1, h2 = np.c_[x1, np.ones(len(x1))], np.c_[x2, np.ones(len(x2))]
    Ex1, Etx2 = h1 @ E.T, h2 @ E
    num = np.sum(h2 * Ex1, 1) ** 2
    den = Ex1[:, 0] ** 2 + Ex1[:, 1] ** 2 + Etx2[:, 0] ** 2 + Etx2[:, 1] ** 2
    return np.sqrt(num / np.maximum(den, 1e-18))


def essential_ransac(x1, x2, thresh: float = 0.005, iters: int = 200, seed: int = 0):
    """Essential matrix from normalised matches: 8-point inside RANSAC, then refit on the inliers. -> (E, inlier mask)."""
    n = len(x1)
    if n < 8:
        raise ValueError("need at least 8 matches")
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(iters):
        idx = rng.choice(n, 8, replace=False)
        E, _ = _eight_point(x1[idx], x2[idx])
        inl = sampson(E, x1, x2) < thresh
        if best is None or inl.sum() > best.sum():
            best = inl
    if best.sum() >= 8:
        E, _ = _eight_point(x1[best], x2[best])
        best = sampson(E, x1, x2) < thresh
    return E, best


def triangulate(P1, P2, x1, x2) -> np.ndarray:
    """Linear (DLT) triangulation of normalised points; P are 3x4 on normalised coordinates. -> (N,3)."""
    if len(x1) == 0:
        return np.empty((0, 3))
    A = np.stack([x1[:, 0, None] * P1[2] - P1[0], x1[:, 1, None] * P1[2] - P1[1],
                  x2[:, 0, None] * P2[2] - P2[0], x2[:, 1, None] * P2[2] - P2[1]], 1)
    X = np.linalg.svd(A)[2][:, -1]
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(np.abs(X[:, 3:]) > 1e-12, X[:, :3] / X[:, 3:], np.nan)


def recover_pose(E, x1, x2):
    """Decompose E into the four (R, t) candidates and keep the one with most points in front of both cameras. -> R, t (|t|=1), n_front."""
    U, _, Vt = np.linalg.svd(E)
    if np.linalg.det(U) < 0:
        U[:, -1] *= -1
    if np.linalg.det(Vt) < 0:
        Vt[-1] *= -1
    W = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.0]])
    P1, best = np.hstack([np.eye(3), np.zeros((3, 1))]), None
    if len(x1) > 64:  # cheirality needs only a sample
        sel = np.random.default_rng(0).choice(len(x1), 64, replace=False)
        x1, x2 = x1[sel], x2[sel]
    for R in (U @ W @ Vt, U @ W.T @ Vt):
        for t in (U[:, 2], -U[:, 2]):
            X = triangulate(P1, np.hstack([R, t.reshape(3, 1)]), x1, x2)
            z2 = X @ R[2] + t[2]
            n = int(np.sum((X[:, 2] > 0) & (z2 > 0)))
            if best is None or n > best[2]:
                best = (R, t, n)
    return best


def _reproj(poses, X, y1, y2):
    """Per-point reprojection error in px for both cameras."""
    return np.linalg.norm(poses[0].project(X) - y1, axis=1), np.linalg.norm(poses[1].project(X) - y2, axis=1)


def _rot_angle(R):
    return np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))


def _stack(frames):
    a, b, f, n = [], [], [], []
    for k, fr in enumerate(frames):
        p1, p2 = np.asarray(fr[0], float), np.asarray(fr[1], float)
        ok = np.ones(len(p1), bool) if len(fr) < 3 or fr[2] is None else np.asarray(fr[2], bool)
        ok = ok & np.all(np.isfinite(p1), 1) & np.all(np.isfinite(p2), 1)
        a.append(p1[ok]), b.append(p2[ok]), f.append(np.full(ok.sum(), k)), n.append(np.flatnonzero(ok))
    return np.concatenate(a), np.concatenate(b), np.concatenate(f), np.concatenate(n)


@dataclass
class Calibration:
    pose1: CameraPose
    pose2: CameraPose
    points: np.ndarray  # triangulated (M,3) for the inlier matches used
    frame: np.ndarray  # frame index of each point
    node: np.ndarray  # node index of each point
    reproj_px: tuple  # median (cam1, cam2) reprojection error, px
    reproj_norm: tuple  # same, divided by the focal length
    epipolar_px: float  # median Sampson distance in px (cam 2 focal)
    per_node_px: dict  # node -> mean reprojection error over both cameras
    inlier_share: float
    parallax_deg: float  # median triangulation angle
    planarity: float  # smallest/largest singular value of the centred 3D points
    conditioning: float  # 7th/1st singular value of the 8-point system on the inliers; ~1e-3 or less means planar or degenerate
    scale_known: bool
    rotation_sd_deg: float = np.nan
    direction_sd_deg: float = np.nan  # spread of the baseline direction
    verdict: str = "disagree"
    defined: bool = True  # False: too few matches (or a runaway solve) for the numbers above to mean anything; they are then NaN
    reasons: list = field(default_factory=list)


def calibrate(K1, K2, frames, scale=None, thresh_px: float = 3.0, boot: int = 20, min_parallax_deg: float = 2.0,
              min_planarity: float = 0.02, min_conditioning: float = 3e-3, min_matches: int = 30, max_reproj_px: float = 1e3, max_rotation_sd_deg: float = 2.0, seed: int = 0, iters: int = 200, _bootstrap: bool = True, _direct: bool = False) -> Calibration:
    """Relative pose of camera 2 w.r.t. camera 1 from matched keypoints over several frames, with a bootstrap over frames.

    `thresh_px` is the inlier and the "agree" threshold on the median reprojection error. The verdict is `agree` only if the pose
    is non-degenerate (enough parallax, non-planar points), the reprojection error is below `thresh_px` and the bootstrap rotation
    spread is below `max_rotation_sd_deg`; `reasons` lists what failed."""
    y1, y2, fi, ni = _stack(frames)
    x1, x2 = normalise(y1, K1), normalise(y2, K2)
    f = 0.5 * (K1[0, 0] + K2[0, 0])
    if _direct:  # bootstrap refit: matches are already the inliers of the main fit, so no RANSAC
        E, inl = _eight_point(x1, x2)[0], np.ones(len(x1), bool)
    else:
        E, inl = essential_ransac(x1, x2, thresh=thresh_px / f, iters=iters, seed=seed)
    R, t, _ = recover_pose(E, x1[inl], x2[inl])
    P1, P2 = np.hstack([np.eye(3), np.zeros((3, 1))]), np.hstack([R, t.reshape(3, 1)])
    X = triangulate(P1, P2, x1[inl], x2[inl])
    z2 = X @ R[2] + t[2]
    front = np.isfinite(X).all(1) & (X[:, 2] > 0) & (z2 > 0)
    X, y1i, y2i, fii, nii = X[front], y1[inl][front], y2[inl][front], fi[inl][front], ni[inl][front]

    known = False
    if scale:
        ratios = []
        for i, j, length in scale:
            for k in np.unique(fii):
                m = fii == k
                a, b = X[m & (nii == i)], X[m & (nii == j)]
                if len(a) and len(b):
                    ratios.append(length / max(np.linalg.norm(a[0] - b[0]), 1e-12))
        if ratios:
            s = float(np.median(ratios))
            X, t, known = X * s, t * s, True
    pose1, pose2 = CameraPose(np.eye(3), np.zeros(3), K1), CameraPose(R, t, K2)

    e1, e2 = _reproj((pose1, pose2), X, y1i, y2i)
    r1, r2 = float(np.median(e1)), float(np.median(e2))
    ray1, ray2 = X, X - pose2.centre
    cosang = np.sum(ray1 * ray2, 1) / (np.linalg.norm(ray1, axis=1) * np.linalg.norm(ray2, axis=1) + 1e-18)
    parallax = float(np.degrees(np.median(np.arccos(np.clip(cosang, -1, 1))))) if len(X) else 0.0
    sv = np.linalg.svd(X - X.mean(0), compute_uv=False) if len(X) >= 3 else np.zeros(3)
    planarity = float(sv[-1] / sv[0]) if sv[0] > 0 else 0.0
    per_node = {int(n): float(np.mean(np.r_[e1[nii == n], e2[nii == n]])) for n in np.unique(nii)}
    sv8 = _eight_point(x1[inl], x2[inl])[1] if inl.sum() >= 8 else np.zeros(9)
    cal = Calibration(pose1, pose2, X, fii, nii, (r1, r2), (r1 / K1[0, 0], r2 / K2[0, 0]),
                      float(np.median(sampson(E, x1[inl], x2[inl])) * f), per_node, float(inl.mean()), parallax, planarity, float(sv8[6] / sv8[0]) if sv8[0] > 0 else 0.0, known)

    if _bootstrap and boot > 0 and len(frames) > 1:
        rng, Rs, ts = np.random.default_rng(seed + 1), [], []
        okf = [np.zeros(len(fr[0]), bool) for fr in frames]
        for k, n in zip(fi[inl], ni[inl]):
            okf[k][n] = True
        inl_frames = [(np.asarray(fr[0], float), np.asarray(fr[1], float), okf[k]) for k, fr in enumerate(frames) if okf[k].sum() >= 4]
        for _ in range(boot if len(inl_frames) > 1 else 0):
            try:
                c = calibrate(K1, K2, [inl_frames[i] for i in rng.integers(0, len(inl_frames), len(inl_frames))], None, thresh_px, 0,
                              _bootstrap=False, _direct=True)
            except (ValueError, np.linalg.LinAlgError):
                continue
            Rs.append(c.pose2.R), ts.append(c.pose2.t / max(np.linalg.norm(c.pose2.t), 1e-12))
        if len(Rs) >= 3:
            ang = np.array([_rot_angle(Ri @ R.T) for Ri in Rs])
            cal.rotation_sd_deg = float(np.sqrt(np.mean(ang**2)))
            u = t / max(np.linalg.norm(t), 1e-12)
            cal.direction_sd_deg = float(np.sqrt(np.mean([np.degrees(np.arccos(np.clip(ti @ u, -1, 1))) ** 2 for ti in ts])))

    why = cal.reasons
    if len(y1) < min_matches or len(X) < 8 or not np.isfinite([r1, r2]).all() or max(r1, r2) > max_reproj_px:
        cal.defined = False
        cal.reproj_px = cal.reproj_norm = (float("nan"), float("nan"))
        cal.epipolar_px, cal.parallax_deg, cal.planarity = float("nan"), float("nan"), float("nan")
        cal.per_node_px = {}
        cal.verdict = "calibrating"
        why.append(f"too few usable matches ({len(X)} of {len(y1)} offered, {min_matches} needed) for a defined solution")
        return cal
    if parallax < min_parallax_deg:
        why.append(f"little parallax ({parallax:.1f} deg): near pure rotation or a very distant scene, translation unreliable")
    if planarity < min_planarity or cal.conditioning < min_conditioning:
        why.append(f"points nearly planar (3D ratio {planarity:.3f}, conditioning {cal.conditioning:.1e}): essential matrix poorly determined")
    if max(r1, r2) > thresh_px:
        why.append(f"reprojection error {max(r1, r2):.1f} px above {thresh_px:g} px")
    if np.isfinite(cal.rotation_sd_deg) and cal.rotation_sd_deg > max_rotation_sd_deg:
        why.append(f"rotation unstable over frames (sd {cal.rotation_sd_deg:.1f} deg)")
    if not np.isfinite(cal.rotation_sd_deg):
        why.append("no bootstrap (single frame or too few fits): uncertainty unknown")
    cal.verdict = "agree" if not why else "disagree"
    return cal
