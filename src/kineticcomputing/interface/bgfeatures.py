"""Static background features for extrinsic calibration (WP7.26b, proposal under test).

    m = BackgroundMatcher()                                    # SIFT by default, ORB optional
    fa, fb = m.extract(frame_a, boxes_a), m.extract(frame_b, boxes_b)   # boxes: detected hands/poses, masked out
    r = m.match(fa, fb, K_a, K_b)                              # r.uv_a, r.uv_b: inlier pixel correspondences; r.n_inliers, r.inlier_ratio
    calibrator.add_background_matches(cam_a, cam_b, r.uv_a, r.uv_b)

Only colour (RGB) frames are used: a grey or IR camera (R, G, B equal) returns None. Features are taken outside the detected hand
and pose boxes (grown by `margin`) so a moving hand cannot produce a "static" match. Matching: Lowe ratio test, mutual check, then an
essential-matrix RANSAC on normalised coordinates. A blank wall yields no keypoints and so zero inliers (never an exception), which
is the signal for the caller to fall back to the hand. Everything is in memory; no frame is stored."""

from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class Features:
    uv: np.ndarray  # (N, 2) keypoint pixels
    desc: np.ndarray | None
    size: tuple  # (width, height)


@dataclass
class BgMatch:
    uv_a: np.ndarray
    uv_b: np.ndarray
    n_raw: int = 0
    n_ratio: int = 0
    n_mutual: int = 0
    n_inliers: int = 0
    inlier_ratio: float = 0.0
    ok: bool = False
    reasons: list = field(default_factory=list)


def to_gray(frame):
    """Gray uint8 image of a colour frame, or None for a grey/IR camera (colour channels equal) or an unusable frame."""
    f = np.asarray(frame)
    if f.ndim == 2:
        return None
    if f.ndim != 3 or f.shape[2] < 3 or f.dtype != np.uint8:
        return None
    rgb = f[..., :3].astype(np.int16)
    if np.abs(rgb[..., 0] - rgb[..., 1]).mean() < 1.0 and np.abs(rgb[..., 1] - rgb[..., 2]).mean() < 1.0:
        return None
    return cv2.cvtColor(f[..., :3], cv2.COLOR_RGB2GRAY)


class BackgroundMatcher:
    def __init__(self, kind: str = "sift", n_features: int = 1500, ratio: float = 0.75, margin: float = 0.3, min_inliers: int = 25,
                 ransac_px: float = 1.5):
        if kind not in ("sift", "orb"):
            raise ValueError("kind must be 'sift' or 'orb'")
        self.kind, self.ratio, self.margin, self.min_inliers, self.ransac_px = kind, ratio, margin, min_inliers, ransac_px
        self.det = cv2.SIFT_create(nfeatures=n_features) if kind == "sift" else cv2.ORB_create(nfeatures=n_features)
        self.norm = cv2.NORM_L2 if kind == "sift" else cv2.NORM_HAMMING

    def mask(self, shape, boxes) -> np.ndarray:
        """255 where features may be taken: everywhere except the boxes (x0, y0, x1, y1), each grown by `margin` of its size."""
        m = np.full(shape[:2], 255, np.uint8)
        for x0, y0, x1, y1 in boxes:
            w, h = x1 - x0, y1 - y0
            a, b = int(max(x0 - self.margin * w, 0)), int(max(y0 - self.margin * h, 0))
            c, d = int(min(x1 + self.margin * w, shape[1])), int(min(y1 + self.margin * h, shape[0]))
            m[b:d, a:c] = 0
        return m

    def extract(self, frame, boxes=()):
        g = to_gray(frame)
        if g is None:
            return None
        kp, desc = self.det.detectAndCompute(g, self.mask(g.shape, boxes))
        if desc is None or len(kp) == 0:
            return Features(np.zeros((0, 2)), None, (g.shape[1], g.shape[0]))
        return Features(np.array([k.pt for k in kp], float), desc, (g.shape[1], g.shape[0]))

    def match(self, fa, fb, Ka, Kb) -> BgMatch:
        empty = BgMatch(np.zeros((0, 2)), np.zeros((0, 2)))
        if fa is None or fb is None:
            empty.reasons.append("a camera is grey/IR or has no frame")
            return empty
        if fa.desc is None or fb.desc is None or len(fa.uv) < 8 or len(fb.uv) < 8:
            empty.reasons.append("too few background features (blank wall?)")
            return empty
        bf = cv2.BFMatcher(self.norm)
        fwd = bf.knnMatch(fa.desc, fb.desc, k=2)
        back = bf.match(fb.desc, fa.desc)
        back_of = {m.queryIdx: m.trainIdx for m in back}
        n_ratio, pairs = 0, []
        for pr in fwd:
            if len(pr) < 2 or pr[0].distance >= self.ratio * pr[1].distance:
                continue
            n_ratio += 1
            if back_of.get(pr[0].trainIdx) == pr[0].queryIdx:
                pairs.append((pr[0].queryIdx, pr[0].trainIdx))
        res = BgMatch(empty.uv_a, empty.uv_b, n_raw=len(fwd), n_ratio=n_ratio, n_mutual=len(pairs))
        if len(pairs) < 8:
            res.reasons.append(f"only {len(pairs)} mutual matches")
            return res
        ia, ib = np.array(pairs).T
        ua, ub = fa.uv[ia], fb.uv[ib]
        xa, xb = _norm(ua, Ka), _norm(ub, Kb)
        f = 0.5 * (Ka[0, 0] + Kb[0, 0])
        E, mask = cv2.findEssentialMat(xa, xb, np.eye(3), method=cv2.RANSAC, prob=0.999, threshold=self.ransac_px / f)
        if E is None or mask is None:
            res.reasons.append("essential-matrix fit failed")
            return res
        inl = mask.ravel().astype(bool)
        res.n_inliers, res.inlier_ratio = int(inl.sum()), float(inl.mean())
        res.uv_a, res.uv_b = ua[inl], ub[inl]
        res.ok = res.n_inliers >= self.min_inliers
        if not res.ok:
            res.reasons.append(f"only {res.n_inliers} geometric inliers (need {self.min_inliers})")
        return res


def _norm(uv, K):
    return np.c_[(uv[:, 0] - K[0, 2]) / K[0, 0], (uv[:, 1] - K[1, 2]) / K[1, 1]]
