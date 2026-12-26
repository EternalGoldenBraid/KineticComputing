"""Draw primitives for the live fusion view (WP7.23, proposal): the joint posterior as a pose graph with covariance ellipses and
each camera's observed points. A pure function of numbers, no pygame: the app's view scales common-plane coordinates to the
screen and draws the list in order.

    prims = fusion_primitives(posterior, cam_points, edges, colours=None)
    cam_points = {camera: (pts (N, 2) in the common plane, ok (N,) bool or None)}

Primitives are dicts with "kind" and (x, y) pairs in common-plane units; "colour" is a hex string:
    edge     {a, b, colour}                         between two nodes that are both ok
    residual {a, b, colour, cam}                    observed point -> posterior mean (the disagreement between a camera and the fusion)
    point    {pos, colour, cam}                     a camera's observed point
    ellipse  {centre, rx, ry, angle, colour}        2-sigma covariance ellipse of the position (angle of rx in radians)
    node     {centre, colour, dominant, share, node} filled circle tinted by the dominant camera (grey: none this frame)
Order: edges, ellipses, residuals, points, nodes. Nodes that are not ok are skipped.
"""

import numpy as np

from .. import palette

NO_CAMERA = "#9e9e9e"


def default_colours(cams) -> dict:
    cyc = [palette.COLOUR[k] for k in ("model: camera+IMU+bones", "model: camera+bones", "model: camera+IMU", "wrist: MediaPipe HandLandmarker", "wrist: RTMPose-hand")]
    return {c: cyc[i % len(cyc)] for i, c in enumerate(cams)}


def ellipse_axes(cov, n_sigma: float = 2.0) -> tuple[float, float, float]:
    """Semi-axes (rx >= ry) and the angle of the major axis of the n-sigma ellipse of a 2 x 2 covariance."""
    c = np.asarray(cov, float)
    w, V = np.linalg.eigh(0.5 * (c + c.T))
    w = np.sqrt(np.clip(w, 0.0, None)) * n_sigma
    return float(w[1]), float(w[0]), float(np.arctan2(V[1, 1], V[0, 1]))


def fusion_primitives(posterior, cam_points: dict | None, edges, colours: dict | None = None, n_sigma: float = 2.0) -> list:
    col = default_colours(posterior.cams) if colours is None else colours
    ok = np.asarray(posterior.ok, bool)
    mean = np.asarray(posterior.mean, float)
    out = []
    for a, b in edges:
        if ok[a] and ok[b]:
            out.append({"kind": "edge", "a": tuple(mean[a]), "b": tuple(mean[b]), "colour": palette.GRID})
    for i in np.flatnonzero(ok):
        rx, ry, ang = ellipse_axes(posterior.cov[i], n_sigma)
        out.append({"kind": "ellipse", "centre": tuple(mean[i]), "rx": rx, "ry": ry, "angle": ang,
                    "colour": NO_CAMERA})
    obs = []
    for cam, (pts, cok) in (cam_points or {}).items():
        pts = np.asarray(pts, float)[:, :2]
        v = np.isfinite(pts).all(1) if cok is None else np.asarray(cok, bool) & np.isfinite(pts).all(1)
        for i in np.flatnonzero(v):
            obs.append((cam, i))
    for cam, i in obs:
        if ok[i]:
            out.append({"kind": "residual", "a": tuple(np.asarray(cam_points[cam][0], float)[i, :2]), "b": tuple(mean[i]),
                        "colour": col.get(cam, NO_CAMERA), "cam": cam})
    for cam, i in obs:
        out.append({"kind": "point", "pos": tuple(np.asarray(cam_points[cam][0], float)[i, :2]), "colour": col.get(cam, NO_CAMERA), "cam": cam})
    dom = posterior.dominant()
    for i in np.flatnonzero(ok):
        out.append({"kind": "node", "centre": tuple(mean[i]), "colour": col.get(dom[i], NO_CAMERA) if dom[i] else NO_CAMERA,
                    "dominant": dom[i], "share": dict(zip(posterior.cams, map(float, posterior.share[i]))), "node": int(i)})
    return out
