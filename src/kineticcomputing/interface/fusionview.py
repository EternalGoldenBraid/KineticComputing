"""Live fusion view (WP7.23): the joint posterior as the pose graph in the common plane, a 1-sigma covariance ellipse per node, and
each camera's observed points mapped into the same plane in its own colour, so disagreement between cameras is visible.
Everything goes through the plane mapping (`CameraMap.plane`, then the plane camera), the one the force and the backdrop use."""

from dataclasses import dataclass

import numpy as np

from . import theme as T
from .fusion_draw import fusion_primitives
from .graph import HAND21

CAM_COLOURS = (T.SAGE, T.ACCENT)  # first camera (RGB), second (IR)


@dataclass
class FusionView:
    """What an input publishes for the view: the latest posterior and, per camera, (name, points in the common image frame (N, 2), ok (N,))."""

    post: object
    obs: list


def ellipse_points(mean, cov, nsig=1.0, n=24) -> np.ndarray:
    """(n, 2) points of the nsig covariance ellipse around mean (2,)."""
    w, v = np.linalg.eigh(np.asarray(cov, float))
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.asarray(mean, float) + (np.stack([np.cos(a), np.sin(a)], 1) * (nsig * np.sqrt(np.maximum(w, 0)))) @ v.T


def draw_fusion(pg, surf, inp, font, cmap, cam, quiet=False) -> str:
    """Draw inp.fusion over `surf`; returns the header text."""
    fv = getattr(inp, "fusion", None)
    if fv is None or fv.post is None:
        return "fusion: needs the hand source with a camera"
    post = fv.post
    edges = getattr(inp, "edges", None) or (HAND21.edges if len(post.mean) == HAND21.n else ())
    px = lambda xy: np.array([cam.project([*q, 0.0])[0] for q in cmap.plane(np.atleast_2d(xy))])
    cams = [n for n, _, _ in fv.obs]
    hexc = lambda c: "#%02x%02x%02x" % tuple(c)
    colours = {n: hexc(CAM_COLOURS[k % len(CAM_COLOURS)]) for k, n in enumerate(cams)}
    cam_points = {n: (pts, ok) for n, pts, ok in fv.obs}
    prims = fusion_primitives(post, cam_points, edges, colours=colours, n_sigma=1.0)
    nodes = np.flatnonzero(post.ok)
    k_ell = 0
    for p in prims:  # edges, ellipses, residuals, points, nodes: drawn in that order
        kind = p["kind"]
        if kind == "edge":
            pg.draw.line(surf, T.MIST, px(p["a"])[0], px(p["b"])[0], 1)
        elif kind == "ellipse":
            j = nodes[k_ell]
            k_ell += 1
            if len(post.mean) > 21 or j % 4 == 0:  # hand: wrist and fingertips only, the rest would be a blur
                t = np.linspace(0, 2 * np.pi, 24, endpoint=False)
                c, s_ = np.cos(p["angle"]), np.sin(p["angle"])
                E = np.stack([p["rx"] * np.cos(t), p["ry"] * np.sin(t)], 1) @ np.array([[c, s_], [-s_, c]]) + p["centre"]
                pg.draw.polygon(surf, T.CLAY, px(E), 1)
        elif kind == "residual":
            pg.draw.line(surf, pg.Color(p["colour"]), px(p["a"])[0], px(p["b"])[0], 1)
        elif kind == "point":
            pg.draw.circle(surf, pg.Color(p["colour"]), px(p["pos"])[0], 3)
        elif kind == "node":
            pg.draw.circle(surf, T.TEXT, px(p["centre"])[0], 2)
    dom = [d for d in post.dominant() if d]
    head = "fusion  " + "  ".join(n for n, _, _ in fv.obs) + (f"   dominant {max(set(dom), key=dom.count)}" if dom else "") + "   ring = 1 sigma"
    if not quiet:
        T.backing(pg, surf, pg.Rect(4, 4, font.size(head)[0] + 14, font.get_linesize() + 6))
        surf.blit(font.render(head, True, T.DIM), (10, 7))
    return head
