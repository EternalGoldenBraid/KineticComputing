"""Graph view: the full skeleton an input sees, drawn in image space over the (camera or synthetic) backdrop.

Draws the 33-node pose bones or the 21-node hand edges, node colour by visibility (red low, green high), the nodes the
mapper actually uses (wrist and the normaliser's anchor nodes) enlarged, the raw wrist (grey) next to the filtered wrist
(red ring, what the force uses), and the calibrated neutral with its dead-zone box. Drawn in displayed coordinates, i.e.
mirrored when the mapper is mirrored, so it matches the force.
Inputs publish `graph = (xy (N, 2) normalised image coordinates or None, vis (N,) or None)`.
Mapper units to pixels is approximate for pose (shoulder width from the 2-D image) and exact for hand (the normaliser's rest anchor).
"""

import numpy as np

from .capture import BONES
from .graph import HAND21, HandNormaliser
from .pose_control import pseudo_image  # noqa: F401  (re-exported for callers)

C_RAW, C_FILT, C_NEUTRAL, C_DEAD, C_EDGE = (200, 200, 200), (239, 83, 80), (255, 213, 79), (129, 199, 132), (79, 195, 247)
POSE_ANCHORS, HAND_ANCHORS = (11, 12), (0, 9)


def vis_colour(v: float) -> tuple[int, int, int]:
    v = min(max(float(v), 0.0), 1.0)
    return (int(239 * (1 - v) + 100 * v), int(83 * (1 - v) + 220 * v), int(80 * (1 - v) + 120 * v))


class Geometry:
    """Mapper units (shoulder-width-equivalent, y up) to displayed pixels of a W x H scene, or None if no anchor yet."""

    def __init__(self, inp, W: int, H: int):
        self.W, self.H = W, H
        m = inp.map
        self.mirror, self.origin, self.k = m.mirror, None, None
        xy = (getattr(inp, "graph", None) or (None, None))[0]
        norm = m.normalise_fn
        if isinstance(norm, HandNormaliser):
            if norm._rest is not None:
                (ox, oy), size = norm._rest
                self.origin = self._disp(np.array([ox / norm.aspect, oy]))
                self.k = np.array([size / norm.unit_sw / norm.aspect * W, size / norm.unit_sw * H])
        elif xy is not None and len(xy) > max(POSE_ANCHORS):
            a, b = (self._disp(xy[i]) for i in POSE_ANCHORS)
            self.origin, self.k = (a + b) / 2, np.full(2, np.linalg.norm(a - b))

    def _disp(self, p) -> np.ndarray:
        x = 1.0 - p[0] if self.mirror else p[0]
        return np.array([x * self.W, p[1] * self.H])

    def px(self, p) -> np.ndarray | None:
        if self.origin is None or p is None:
            return None
        return self.origin + np.array([p[0], -p[1]]) * self.k


def draw_graph(pg, surf, inp, font, anchor=True):
    m = inp.map
    W, H = surf.get_size()
    xy, vis = getattr(inp, "graph", None) or (None, None)
    geo = Geometry(inp, W, H)
    if anchor and m.neutral is not None and geo.origin is not None:  # neutral and the dead-zone box around it
        c, r = geo.px(m.neutral), m.dead * geo.k
        pg.draw.rect(surf, C_DEAD, (c[0] - r[0], c[1] - r[1], 2 * r[0], 2 * r[1]), 1)
        pg.draw.circle(surf, C_NEUTRAL, c, 4)
    if xy is None:
        surf.blit(font.render("graph: no nodes (input missing)", True, C_FILT), (10, 8))
        return
    pts = np.array([geo._disp(p) for p in xy])
    hand = len(xy) == HAND21.n
    for a, b in (HAND21.edges if hand else BONES):
        pg.draw.line(surf, C_EDGE, pts[a], pts[b], 1)
    used = set((HAND_ANCHORS if hand else POSE_ANCHORS) + (m.wrist,)) if anchor else set()
    for i, p in enumerate(pts):
        v = 1.0 if vis is None else vis[i]
        if i in used:
            pg.draw.circle(surf, vis_colour(v), p, 6)
            pg.draw.circle(surf, (255, 255, 255), p, 8, 1)
        else:
            pg.draw.circle(surf, vis_colour(v), p, 3)
    if not anchor:
        surf.blit(font.render(f"graph: {'hand21' if hand else 'pose33'}   node colour = visibility", True, (230, 230, 230)), (10, 8))
        return
    raw = pts[m.wrist]
    pg.draw.circle(surf, C_RAW, raw, 4)
    f = geo.px(m.wrist_xyz)
    if f is not None:
        pg.draw.line(surf, C_FILT, raw, f, 1)
        pg.draw.circle(surf, C_FILT, f, 10, 2)
    surf.blit(font.render(f"graph: {'hand21' if hand else 'pose33'}   big nodes = used by the mapper", True, (230, 230, 230)), (10, 8))
    surf.blit(font.render("grey dot raw wrist   red ring filtered wrist   green box dead zone", True, (230, 230, 230)), (10, 28))


def draw_flux(pg, surf, inp, flux, font):
    """WP7.13: mean node velocity v_mean (cyan) and the substrate momentum p (orange) as arrows from the shoulder midpoint."""
    W, H = surf.get_size()
    geo = Geometry(inp, W, H)
    o = geo.origin if geo.origin is not None else np.array([W / 2, H / 2])
    L = 0.3 * min(W, H)  # arrow length at a saturated drive
    for vec, scale, col, name, dy in ((flux.v_mean, flux.v_full, (90, 220, 255), "v_mean", 48), (flux.felt if flux.substrate == "spatial" else flux.p, flux.kappa * flux.tau_s, (255, 170, 60), "F at sphere" if flux.substrate == "spatial" else "p", 68)):
        tip = o + np.array([vec[0], -vec[1]]) * (L / max(scale, 1e-9))
        pg.draw.line(surf, col, o, tip, 4)
        pg.draw.circle(surf, col, tip, 6)
        surf.blit(font.render(f"{name} ({vec[0]:+.2f}, {vec[1]:+.2f}, {vec[2]:+.2f})", True, col), (10, dy))
    surf.blit(font.render("flux: cyan = mean node velocity, orange = substrate momentum (the force)", True, (230, 230, 230)), (10, 88))
