"""Camera intrinsics: a spec-FOV table, a checkerboard calibration (Zhang) with radial distortion, and per-device storage (WP7.25).

    K, source = guess_intrinsics("Logitech C930e", 1280, 720)         # table of known models, else a blanket 60 deg guess
    res = calibrate_intrinsics(views, board=(9, 6, 0.025), size=(1280, 720))   # views: [(cols*rows, 2) corner pixels, row-major]
    save_intrinsics(identity, res)  /  load_intrinsics(identity) -> Intrinsics | None      # data/calibration/intrinsics/<id>.json

Pixel-free: only detected corner coordinates are used and stored (never frames). V4L2 exposes the resolution but no focal length,
so without a checkerboard the focal length is a guess: a spec value where the model is known, otherwise 60 deg horizontal. Entries
marked 'assumed' in the table are typical values for the model class, not read from a datasheet; replace them by a checkerboard run.
Distortion is the two-term radial model on normalised coordinates; `undistort_points` removes it before the pinhole pipeline
(`camgeom`, `fuse3d`), which does not model distortion itself."""

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .camgeom import intrinsics

DEFAULT_DIR = Path("data/calibration/intrinsics")  # gitignored with data/

# (substring of the lowercased device label, diagonal FOV in degrees, source)
FOV_TABLE = [
    ("c930e", 90.0, "Logitech C930e spec, 90 deg diagonal"),
    ("trust", 70.0, "assumed: typical 1080p webcam, not verified"),
    ("integrated camera", 75.0, "assumed: typical laptop camera, not verified"),
]


def guess_intrinsics(label: str, width: int, height: int):
    """(K, source): from the spec table when the model is known (horizontal FOV from the diagonal and the aspect), else 60 deg."""
    for key, dfov, src in FOV_TABLE:
        if key in (label or "").lower():
            hfov = 2 * np.degrees(np.arctan(np.tan(np.radians(dfov) / 2) * width / np.hypot(width, height)))
            return intrinsics(width, height, hfov), f"table: {src}"
    return intrinsics(width, height, 60.0), "blanket 60 deg horizontal FOV"


@dataclass
class Intrinsics:
    K: np.ndarray
    dist: np.ndarray  # (k1, k2) radial
    size: tuple
    rms_px: float
    n_views: int
    f_sd_px: float = float("nan")  # sd of the focal length from the fit's Jacobian
    source: str = "checkerboard"
    identity: dict = field(default_factory=dict)

    def undistort_points(self, pts, iters: int = 8) -> np.ndarray:
        """Pixels -> undistorted pixels (same K), by fixed-point inversion of the radial model."""
        p = np.asarray(pts, float)
        xd = (p - self.K[:2, 2]) / np.array([self.K[0, 0], self.K[1, 1]])
        x = xd.copy()
        for _ in range(iters):
            r2 = np.sum(x**2, 1, keepdims=True)
            x = xd / (1 + self.dist[0] * r2 + self.dist[1] * r2**2)
        return x * np.array([self.K[0, 0], self.K[1, 1]]) + self.K[:2, 2]


def _homography(src, dst):
    def norm(p):
        c, s = p.mean(0), np.sqrt(2) / max(np.mean(np.linalg.norm(p - p.mean(0), axis=1)), 1e-12)
        return np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1]])

    Ts, Td = norm(src), norm(dst)
    a, b = (np.c_[src, np.ones(len(src))] @ Ts.T)[:, :2], (np.c_[dst, np.ones(len(dst))] @ Td.T)[:, :2]
    A = []
    for (x, y), (u, v) in zip(a, b):
        A += [[x, y, 1, 0, 0, 0, -u * x, -u * y, -u], [0, 0, 0, x, y, 1, -v * x, -v * y, -v]]
    H = np.linalg.svd(np.array(A))[2][-1].reshape(3, 3)
    H = np.linalg.inv(Td) @ H @ Ts
    return H / H[2, 2]


def _vij(H, i, j):
    """Zhang's constraint row for zero skew: unknowns b = (B11, B22, B13, B23, B33), B = K^-T K^-1."""
    h = H.T
    return np.array([h[i, 0] * h[j, 0], h[i, 1] * h[j, 1], h[i, 2] * h[j, 0] + h[i, 0] * h[j, 2],
                     h[i, 2] * h[j, 1] + h[i, 1] * h[j, 2], h[i, 2] * h[j, 2]])


def _project(K, dist, rvec, t, P):
    c = P @ Rotation.from_rotvec(rvec).as_matrix().T + t
    x = c[:, :2] / c[:, 2:3]
    r2 = np.sum(x**2, 1, keepdims=True)
    x = x * (1 + dist[0] * r2 + dist[1] * r2**2)
    return x * np.array([K[0, 0], K[1, 1]]) + K[:2, 2]


def calibrate_intrinsics(views, board, size) -> Intrinsics:
    """Zhang's method with zero skew, then a joint least-squares refinement of K, (k1, k2) and every view's pose.

    views: list of (cols*rows, 2) detected inner-corner pixels, row-major, one per image (at least 3, tilted differently).
    board: (cols, rows, square size in metres). size: (width, height)."""
    cols, rows, sq = board
    P = np.array([[c * sq, r * sq, 0.0] for r in range(rows) for c in range(cols)])
    views = [np.asarray(v, float) for v in views]
    if len(views) < 3:
        raise ValueError("need at least 3 views")
    Hs = [_homography(P[:, :2], v) for v in views]
    A = np.array([row for H in Hs for row in (_vij(H, 0, 1), _vij(H, 0, 0) - _vij(H, 1, 1))])  # v12.b = 0, (v11 - v22).b = 0
    b = np.linalg.svd(A)[2][-1]
    if b[0] < 0:
        b = -b
    B11, B22, B13, B23, B33 = b
    cx, cy = -B13 / B11, -B23 / B22
    b33 = B33 - B13**2 / B11 - B23**2 / B22
    if min(B11, B22, b33) <= 0:
        raise ValueError("degenerate views (too similar or too few tilts)")
    fx, fy = np.sqrt(b33 / B11), np.sqrt(b33 / B22)
    K0 = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])
    poses = []
    for H in Hs:
        M = np.linalg.inv(K0) @ H
        lam = 1 / np.linalg.norm(M[:, 0])
        r1, r2, t = lam * M[:, 0], lam * M[:, 1], lam * M[:, 2]
        R = np.stack([r1, r2, np.cross(r1, r2)], 1)
        U, _, Vt = np.linalg.svd(R)
        R = U @ Vt
        if t[2] < 0:  # board in front of the camera
            R, t = R * np.array([-1, -1, 1]), -t
        poses.append(np.concatenate([Rotation.from_matrix(R).as_rotvec(), t]))
    x0 = np.concatenate([[fx, fy, cx, cy, 0.0, 0.0], np.concatenate(poses)])

    def resid(x):
        K = np.array([[x[0], 0, x[2]], [0, x[1], x[3]], [0, 0, 1.0]])
        out = []
        for k, v in enumerate(views):
            p = x[6 + 6 * k:12 + 6 * k]
            out.append((_project(K, x[4:6], p[:3], p[3:], P) - v).ravel())
        return np.concatenate(out)

    sol = least_squares(resid, x0, method="lm")
    r = sol.fun
    rms = float(np.sqrt(np.mean(r**2) * 2))  # per-point px error
    try:
        cov = np.linalg.inv(sol.jac.T @ sol.jac) * (r @ r) / max(len(r) - len(sol.x), 1)
        f_sd = float(np.sqrt(max(cov[0, 0], cov[1, 1])))
    except np.linalg.LinAlgError:
        f_sd = float("nan")
    x = sol.x
    return Intrinsics(np.array([[x[0], 0, x[2]], [0, x[1], x[3]], [0, 0, 1.0]]), x[4:6].copy(), tuple(size), rms, len(views), f_sd)


def intrinsics_path(identity: dict, directory=DEFAULT_DIR) -> Path:
    slug = re.sub(r"[^A-Za-z0-9]+", "-", f"{identity.get('label', 'cam')}-{identity.get('width', 0)}x{identity.get('height', 0)}")
    return Path(directory) / f"{slug.strip('-').lower()}.json"


def save_intrinsics(identity: dict, res: Intrinsics, directory=DEFAULT_DIR, now: str | None = None) -> Path:
    from datetime import datetime, timezone

    path = intrinsics_path(identity, directory)
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = {"version": 1, "saved": now or datetime.now(timezone.utc).isoformat(timespec="seconds"), "identity": identity,
           "K": res.K.tolist(), "dist": res.dist.tolist(), "size": list(res.size), "rms_px": res.rms_px, "n_views": res.n_views,
           "f_sd_px": None if not np.isfinite(res.f_sd_px) else res.f_sd_px, "source": res.source}
    path.write_text(json.dumps(doc, indent=1, allow_nan=False))
    return path


def load_intrinsics(identity: dict, directory=DEFAULT_DIR) -> Intrinsics | None:
    """The saved checkerboard calibration for this device identity (label and resolution), or None."""
    path = intrinsics_path(identity, directory)
    if not path.exists():
        return None
    d = json.loads(path.read_text())
    return Intrinsics(np.array(d["K"]), np.array(d["dist"]), tuple(d["size"]), d["rms_px"], d["n_views"],
                      float("nan") if d["f_sd_px"] is None else d["f_sd_px"], d["source"], d["identity"])
