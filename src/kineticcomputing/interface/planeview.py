"""Planar (2D) views for the app (WP7.19): an orthographic camera and the hexagonal cell layer.

The plane is the cube cross-section z = 0, drawn with no perspective, no floor and no shadow, so nothing encodes depth.
Cell layers: the cue is berry; coast p(cell) fills the hexagon in sage, the predicted p(cell) fills a smaller inner hexagon in amber, and the
likeliest cell of each is outlined. The cue cell has a full berry outline; the sphere's cell has a bone outline.
"""

import numpy as np

from . import theme as T


class PlaneCamera:
    """Orthographic top view of the plane: x right, y up, `unit` pixels per half-side. Same API as the other cameras."""

    def __init__(self, size, unit=0.42):
        self.w, self.h = size
        self.unit = unit * size[1]

    def project(self, p):
        p = np.asarray(p, float)
        return (self.w / 2 + self.unit * p[0], self.h / 2 - self.unit * p[1]), self.unit, 1.0


def corners(cells, i, scale=1.0):
    """The six corners of cell i (pointy top), shrunk toward the centre by `scale`."""
    c = cells.lat.centres[i]
    ang = np.radians(30 + 60 * np.arange(6))
    rad = cells.lat.a / np.sqrt(3.0) * scale
    return c + rad * np.stack([np.cos(ang), np.sin(ang)], axis=1)


def draw_cells(pg, surf, cam, cells, font, mode="both", p_coast=None, p_pred=None, cue_cell=None, sphere_cell=None):
    """Lattice outlines and labels, then the p(cell) layers selected by `mode` (off | coast | predict | both)."""
    pts = lambda i, s=1.0: [cam.project(np.append(v, 0.0))[0] for v in corners(cells, i, s)]
    layer = pg.Surface(surf.get_size(), pg.SRCALPHA)
    n = len(cells.lat.centres)
    for i in range(n):
        pg.draw.polygon(surf, T.FAINT, pts(i), 1)
    top_c = int(np.argmax(p_coast)) if p_coast is not None else None
    top_p = int(np.argmax(p_pred)) if p_pred is not None else None
    if mode in ("coast", "both") and p_coast is not None:
        for i in np.flatnonzero(p_coast > 0.01):
            pg.draw.polygon(layer, (*T.SAGE, int(30 + 170 * p_coast[i])), pts(i, 0.96))
    if mode in ("predict", "both") and p_pred is not None:
        for i in np.flatnonzero(p_pred > 0.01):
            pg.draw.polygon(layer, (*T.ACCENT, int(30 + 190 * p_pred[i])), pts(i, 0.55))
    if cue_cell is not None:
        pg.draw.polygon(layer, (*T.BERRY, 56), pts(cue_cell, 0.96))
    surf.blit(layer, (0, 0))
    if mode in ("coast", "both") and top_c is not None:
        pg.draw.polygon(surf, T.SAGE, pts(top_c, 0.94), 3)
    if mode in ("predict", "both") and top_p is not None:
        pg.draw.polygon(surf, T.ACCENT, pts(top_p, 0.55), 2)
    if sphere_cell is not None:
        pg.draw.polygon(surf, T.TEXT, pts(sphere_cell, 0.98), 2)
    if cue_cell is not None:
        pg.draw.polygon(surf, T.BERRY, pts(cue_cell, 0.9), 3)
    for i in range(n):
        lab = cells.lat.label(i)
        if lab:
            hot = i == cue_cell
            img = font.render(lab, True, T.BERRY if hot else T.DIM)
            c = cam.project(np.append(cells.lat.centres[i], 0.0))[0]
            surf.blit(img, (c[0] - img.get_width() / 2, c[1] - img.get_height() / 2 + (0 if hot else 0)))


def legend(pg, surf, font, mode, p_coast, p_pred, cells, cue=None, people=()):
    """Quiet key bottom-right (the field legend owns the bottom-left): the slot entities (people, then the cue marker, each with its own colour) and the two overlays.

    The cue is a marker slot of the view only: it never enters the flux or the predictor."""
    items = [(T.SLOTS[int(s) % len(T.SLOTS)], f"person {int(s) + 1}") for s in people]
    if cue is not None:
        items.append((T.BERRY, f"cue: {cue}"))
    if mode in ("coast", "both") and p_coast is not None:
        i = int(np.argmax(p_coast))
        items.append((T.SAGE, f"coast stop: {cells.lat.label(i)} {p_coast[i]:.0%}"))
    if mode in ("predict", "both") and p_pred is not None:
        i = int(np.argmax(p_pred))
        items.append((T.ACCENT, f"predicted stop: {cells.lat.label(i)} {p_pred[i]:.0%}"))
    lh = font.get_linesize() + 1
    y = surf.get_height() - lh * len(items) - 10
    if not items:
        return
    w = max(font.size(t)[0] for _, t in items) + 16
    x = surf.get_width() - w - 14
    for k, (col, text) in enumerate(items):
        pg.draw.rect(surf, col, (x, y + k * lh + 4, 10, lh - 8))
        surf.blit(font.render(text, True, T.TEXT), (x + 16, y + k * lh))


def pointers(nodes, ok, sphere_r, limit=4):
    """Pointer nodes in plane coordinates (the cube positions the substrate is driven at), nearest to the sphere first, at most `limit`."""
    if nodes is None or ok is None or not np.any(ok):
        return np.zeros((0, 2))
    p = np.asarray(nodes, float)[np.asarray(ok, bool)][:, :2]
    d = np.linalg.norm(p - np.asarray(sphere_r, float)[:2], axis=1)
    return p[np.argsort(d)[:limit]]


def draw_pointers(pg, surf, cam, nodes, ok, ell, sphere_r, font):
    """Pointer mode (WP7.20): the selected nodes, a soft disc of the reach `ell` around the nearest ones, and a line to the sphere.

    The disc is the region where a gust acts; the line is green-dim when the sphere is outside the reach (move closer) and amber inside.
    View only until the gust effector lands: the physics is the global flux regardless of `ell`.
    """
    pts = pointers(nodes, ok, sphere_r)
    if not len(pts):
        return
    sp = cam.project(sphere_r)[0]
    layer = pg.Surface(surf.get_size(), pg.SRCALPHA)
    for p in pts[:2] if ell else ():
        c, unit, _ = cam.project([p[0], p[1], 0.0])
        for k in range(6, 0, -1):  # soft edge: stacked translucent discs
            pg.draw.circle(layer, (*T.ACCENT, 26), c, max(2, int(ell * unit * k / 6)))
    surf.blit(layer, (0, 0))
    for i, p in enumerate(pts):
        c = cam.project([p[0], p[1], 0.0])[0]
        pg.draw.circle(surf, T.ACCENT if i == 0 else T.DIM, c, 6 if i == 0 else 3, 0 if i == 0 else 1)
    near = pts[0]
    d = float(np.linalg.norm(near - np.asarray(sphere_r, float)[:2]))
    inside = ell is None or not ell or d <= ell
    c0 = cam.project([near[0], near[1], 0.0])[0]
    pg.draw.line(surf, T.ACCENT if inside else T.FAINT, c0, sp, 2 if inside else 1)
    txt = f"pointer to sphere {d:.2f}" + (f" / reach {ell:g}" if ell else "") + ("" if inside else "  move closer")
    img = font.render(txt, True, T.TEXT if inside else T.DIM)
    box = img.get_rect(midtop=(sp[0], sp[1] + 22))
    pg.draw.rect(surf, T.BG, box.inflate(8, 2), border_radius=3)
    surf.blit(img, box)
