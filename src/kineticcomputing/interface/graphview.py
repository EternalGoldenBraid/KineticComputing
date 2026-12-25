"""Graph view: the full skeleton an input sees, drawn in image space over the (camera or synthetic) backdrop.

Draws the 33-node pose bones or the 21-node hand edges, node colour by visibility (clay-grey low, fern high), and the flux
arrows. Drawn in displayed coordinates, i.e. mirrored when the mapper is mirrored, so it matches the force.
Inputs publish `graph = (xy (N, 2) normalised image coordinates or None, vis (N,) or None)`.
Mapper units to pixels is approximate for pose (shoulder width from the 2-D image) and exact for hand (the normaliser's rest anchor).
"""

import numpy as np

from .capture import BONES
from .face_input import FaceNormaliser
from .graph import HAND21, HandNormaliser
from .pose_control import pseudo_image  # noqa: F401  (re-exported for callers)

from . import theme as T

C_FILT, C_EDGE = T.ACCENT, T.MIST
POSE_ANCHORS = (11, 12)


vis_colour = T.vis_colour


class Geometry:
    """Mapper units (shoulder-width-equivalent, y up) to displayed pixels of a W x H scene, or None if no anchor yet."""

    def __init__(self, inp, W: int, H: int):
        self.W, self.H = W, H
        m = inp.map
        self.mirror, self.origin, self.k = m.mirror, None, None
        xy = (getattr(inp, "graph", None) or (None, None))[0]
        norm = m.normalise_fn
        if isinstance(norm, (HandNormaliser, FaceNormaliser)):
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


C_DIM = T.FAINT
SLOT_COLOURS = T.SLOTS


def draw_graph(pg, surf, inp, font, sel=None, labels=None, cmap=None, cam=None, quiet=False):
    """Skeleton of every filled slot: bones in the slot colour, node dots by visibility; nodes outside `sel` (a graph.Selection) dimmed.

    `labels`: pointer cluster per node (slot-stacked, -1 unselected); nodes are then ringed in their cluster colour.
    `cmap` + `cam` (viewmap.CameraMap, PlaneCamera): draw through the plane mapping, the one the force and the backdrop use."""
    W, H = surf.get_size()
    slots = getattr(inp, "slots", None)
    if slots is not None and slots.occupied.any():
        people = [(s, slots.img[s], slots.m[s]) for s in np.flatnonzero(slots.occupied)]
    else:
        xy, vis = getattr(inp, "graph", None) or (None, None)
        people = [] if xy is None else [(0, xy, vis)]
    geo = Geometry(inp, W, H)
    if not people:
        if not quiet:
            surf.blit(font.render("graph: no nodes (input missing)", True, T.CLAY), (10, 8))
        return "graph: no nodes (input missing)"
    n = len(people[0][1])
    hand = n == HAND21.n
    edges = getattr(inp, "edges", None) or (HAND21.edges if hand else BONES)
    in_sel = sel.mask() > 0 if sel is not None and len(sel.mask()) == n else np.ones(n, bool)
    for s, xy, vis in people:
        pts = (np.array([cam.project([*q, 0.0])[0] for q in cmap.plane(xy)]) if cmap is not None else np.array([geo._disp(p) for p in xy]))
        col = SLOT_COLOURS[s % len(SLOT_COLOURS)] if slots is not None and slots.capacity > 1 else C_EDGE
        for a, b in edges:
            pg.draw.line(surf, col if in_sel[a] and in_sel[b] else C_DIM, pts[a], pts[b], 1)
        for i, p in enumerate(pts):
            if in_sel[i]:
                pg.draw.circle(surf, vis_colour(1.0 if vis is None else vis[i]), p, 5)
                if labels is not None and 0 <= (lab := int(labels[s * n + i] if s * n + i < len(labels) else -1)):
                    pg.draw.circle(surf, T.CLUSTERS[lab % len(T.CLUSTERS)], p, 9, 2)
            else:
                pg.draw.circle(surf, C_DIM, p, 2)
        if slots is not None and slots.capacity > 1:
            surf.blit(font.render(f"#{s}", True, col), pts[0] + (8, -22))
    text = f"graph {getattr(inp, 'graph_name', None) or ('hand21' if hand else 'pose33')}   " + ("rings = pointer clusters" if labels is not None else "node colour = visibility") + ("   absolute map" if cmap is not None else "") + (f"   selection {sel.name}" if sel is not None else "")
    if not quiet:  # quiet: the caller writes the returned header elsewhere (window margin, or nowhere)
        T.backing(pg, surf, pg.Rect(4, 4, font.size(text)[0] + 14, font.get_linesize() + 6))
        surf.blit(font.render(text, True, T.DIM), (10, 7))
    return text


def draw_flux(pg, surf, inp, flux, font, origin=None, quiet=False):
    """WP7.13: mean node velocity v_mean (blue-grey) and the force at the sphere (amber) as arrows from the shoulder midpoint."""
    W, H = surf.get_size()
    geo = Geometry(inp, W, H)
    o = np.asarray(origin, float) if origin is not None else geo.origin if geo.origin is not None else np.array([W / 2, H / 2])
    L = 0.3 * min(W, H)  # arrow length at a saturated drive
    lh, y = font.get_linesize() + 2, 8 + font.get_linesize() + 12
    texts = []
    for vec, scale, col, name in ((flux.v_mean, flux.v_full, T.MIST, "v_mean"), (flux.felt, flux.push_gain * 0.6, T.ACCENT, "F at sphere")):
        tip = o + np.array([vec[0], -vec[1]]) * (L / max(scale, 1e-9))
        pg.draw.line(surf, col, o, tip, 4)
        pg.draw.circle(surf, col, tip, 6)
        texts.append((name, f"{vec[0]:+.2f} {vec[1]:+.2f} {vec[2]:+.2f}", col))
    kin, pot = flux.energy_parts()
    texts.append(("energy", f"K {kin:.2f}  U {pot:.2f}", T.DIM))
    line = "   ".join(f"{n.replace('F at sphere', 'F').replace('v_mean', 'v')} {v}" for n, v, _ in texts)
    if quiet:
        return line
    vx = 10 + font.size("F at sphere")[0] + 14
    T.backing(pg, surf, pg.Rect(4, y - 4, vx - 4 + max(font.size(v)[0] for _, v, _ in texts) + 10, lh * len(texts) + 6))
    for k, (name, val, col) in enumerate(texts):
        surf.blit(font.render(name, True, T.DIM), (10, y + k * lh))
        surf.blit(font.render(val, True, col), (vx, y + k * lh))
