"""Runtime blend of two camera keypoint sets (WP7.6). Numpy only; no analysis dependencies.

    m = Mapping.load("fit.json")                    # IR -> RGB, identity by default
    x_ir = m(x_ir)                                  # bring IR into the RGB frame first
    x, ok = blend(x_rgb, x_ir, w, ok_rgb, ok_ir)    # w = weight of the SECOND camera (IR)

Blend: x = (1 - w) * x_a + w * x_b where both are available; the single available camera
where only one is (w is then irrelevant); NaN with ok = False where neither is.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


class Mapping:
    """Planar map from one camera's coordinates to another's: 'similarity' (2x3 affine) or 'homography' (3x3).

    Coordinates are whatever the fit was made in (the app's normalised image coords, unless built with
    `from_pixel_fit`); a map fitted in one unit must be applied to points in the same unit.
    """

    def __init__(self, M=None, kind: str = "similarity"):
        if M is None:
            M, kind = np.array([[1.0, 0, 0], [0, 1.0, 0]]), "similarity"
        self.M = np.asarray(M, float)
        self.kind = kind
        shape = {"similarity": (2, 3), "homography": (3, 3)}.get(kind)
        if shape is None or self.M.shape != shape:
            raise ValueError(f"{kind!r} map needs shape {shape}, got {self.M.shape}")

    def __call__(self, xy):
        xy = np.asarray(xy, float)
        flat = xy.reshape(-1, 2)
        if self.kind == "similarity":
            out = flat @ self.M[:, :2].T + self.M[:, 2]
        else:
            p = np.c_[flat, np.ones(len(flat))] @ self.M.T
            out = p[:, :2] / p[:, 2:3]
        return out.reshape(xy.shape)

    @classmethod
    def from_pixel_fit(cls, M, width_px: float, kind: str = "similarity"):
        """Convert a fit made in RGB-width pixels (fuse_bench) to normalised [0,1] image-width coords."""
        M = np.asarray(M, float).copy()
        if kind == "similarity":
            M[:, 2] /= width_px
        else:  # S^-1 H S with S = diag(w, w, 1)
            S = np.diag([width_px, width_px, 1.0])
            M = np.linalg.inv(S) @ M @ S
        return cls(M, kind)

    def to_json(self):
        return {"kind": self.kind, "M": self.M.tolist()}

    @classmethod
    def from_json(cls, d):
        return cls(np.array(d["M"], float), d["kind"])

    def save(self, path):
        Path(path).write_text(json.dumps(self.to_json()))

    @classmethod
    def load(cls, path):
        return cls.from_json(json.loads(Path(path).read_text()))


def blend(x_a, x_b, w, ok_a, ok_b):
    """Fuse per-node positions from cameras a and b: (fused, ok). x_*: (..., 2); ok_*: (...) bool; w in [0, 1] -> weight of b."""
    w = float(np.clip(w, 0.0, 1.0))
    xa, xb = np.asarray(x_a, float), np.asarray(x_b, float)
    oa = np.asarray(ok_a, bool) & np.isfinite(xa).all(-1)
    ob = np.asarray(ok_b, bool) & np.isfinite(xb).all(-1)
    oa_, ob_ = oa[..., None], ob[..., None]
    both = (1 - w) * xa + w * xb
    out = np.where(oa_ & ob_, both, np.where(oa_, xa, np.where(ob_, xb, np.nan)))
    return out, oa | ob
