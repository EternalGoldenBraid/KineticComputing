"""Planar (2D) views for the app (WP7.19): an orthographic camera and the hexagonal cell layer.

The plane is the cube cross-section z = 0, drawn with no perspective, no floor and no shadow, so nothing encodes depth.
Cell layers: the cue is berry; coast p(cell) fills the hexagon in sage, the predicted p(cell) fills a smaller inner hexagon in amber, and the
likeliest cell of each is outlined. The cue cell has a full berry outline; the sphere's cell has a bone outline.
"""

import numpy as np

from . import theme as T


class PlaneCamera:
    """Orthographic top view of the plane: x right, y up, `unit` pixels per half-side. Same API as the other cameras.
    `canvas=True`: the box [-1, 1]^2 fills the whole window, stretched to its aspect (px per half-side ux, uy), so a camera image of
    that aspect maps onto it without crop or margin; `unit` (radii) is the smaller of the two."""

    def __init__(self, size, unit=0.42, canvas=False):
        self.w, self.h = size
        self.ux, self.uy = (size[0] / 2, size[1] / 2) if canvas else (unit * size[1],) * 2
        self.unit = min(self.ux, self.uy)

    def project(self, p):
        p = np.asarray(p, float)
        return (self.w / 2 + self.ux * p[0], self.h / 2 - self.uy * p[1]), self.unit, 1.0


def corners(cells, i, scale=1.0):
    """The six corners of cell i (pointy top), shrunk toward the centre by `scale`."""
    c = np.asarray(cells.lat.centres)[i]
    ang = np.radians(30 + 60 * np.arange(6))
    rad = cells.lat.a / np.sqrt(3.0) * scale
    return c[..., None, :] + rad * np.stack([np.cos(ang), np.sin(ang)], axis=1)


_GEO = {}  # (lattice, camera) -> (lattice, {scale: (n, 6, 2) screen corners}, label centres); static per lattice and window size
_LABELS = {}  # (label, colour) -> rendered text; fonts are stable within a run


def _geometry(cam, cells):
    key = (id(cells.lat), cam.w, cam.h, cam.ux, cam.uy)
    g = _GEO.get(key)
    if g is None or g[0] is not cells.lat:
        if len(_GEO) > 8:
            _GEO.clear()
        cen = np.asarray(cells.lat.centres, float)
        g = _GEO[key] = (cells.lat, {}, np.stack([cam.w / 2 + cam.ux * cen[:, 0], cam.h / 2 - cam.uy * cen[:, 1]], axis=1))
    return g


def _label(font, text, colour):
    img = _LABELS.get((id(font), text, colour))
    if img is None:
        img = _LABELS[(id(font), text, colour)] = font.render(text, True, colour)
    return img


def draw_cells(pg, surf, cam, cells, font, mode="both", p_coast=None, p_pred=None, cue_cell=None, sphere_cell=None):
    """Lattice outlines and labels, then the p(cell) layers selected by `mode` (off | coast | predict | both)."""
    lat, scaled, centres = _geometry(cam, cells)

    def pts(i, s=1.0):
        if s not in scaled:
            c = corners(cells, slice(None), s)  # (n, 6, 2) in plane coordinates
            scaled[s] = np.stack([cam.w / 2 + cam.ux * c[..., 0], cam.h / 2 - cam.uy * c[..., 1]], axis=-1)
        return scaled[s][i]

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
            img = _label(font, lab, T.BERRY if hot else T.DIM)
            c = centres[i]
            surf.blit(img, (c[0] - img.get_width() / 2, c[1] - img.get_height() / 2))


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


def draw_pointer(pg, surf, cam, p, ell, sphere_r, font, ids=None, mode="source", label=True):
    """Pointer mode: one marker and one soft disc of radius `ell` per pointer (P is (J, 2), or a single (2,)), tinted by cluster id,
    and a line from the nearest pointer to the sphere: amber inside the reach, dim outside ("move closer"). `mode` is "source" (force
    along the pointer's velocity); "sink" (force toward the pointer) will change only the marker glyph.
    """
    if p is None or len(p) == 0:
        return
    P = np.atleast_2d(np.asarray(p, float))
    ids = np.arange(len(P)) if ids is None or len(ids) != len(P) else ids
    sp = cam.project(sphere_r)[0]
    cols = [T.CLUSTERS[int(i) % len(T.CLUSTERS)] for i in ids]
    if ell:
        layer = pg.Surface(surf.get_size(), pg.SRCALPHA)
        for q, col in zip(P, cols):
            c, unit, _ = cam.project([q[0], q[1], 0.0])
            for k in range(6, 0, -1):  # soft edge: stacked translucent discs
                pg.draw.circle(layer, (*col, 22), c, max(2, int(ell * unit * k / 6)))
        surf.blit(layer, (0, 0))
    ds = np.linalg.norm(P - np.asarray(sphere_r, float)[:2], axis=1)
    j = int(np.argmin(ds))
    d, inside = float(ds[j]), (not ell or float(ds[j]) <= ell)
    c = cam.project([P[j][0], P[j][1], 0.0])[0]
    pg.draw.line(surf, T.ACCENT if inside else T.FAINT, c, sp, 2 if inside else 1)
    for q, col in zip(P, cols):
        c = cam.project([q[0], q[1], 0.0])[0]
        pg.draw.circle(surf, col, c, 7)
        pg.draw.circle(surf, T.BG, c, 7, 2)
    txt = f"{len(P)} pointer{'s' if len(P) != 1 else ''}, nearest to sphere {d:.2f}" + (f" / reach {ell:g}" if ell else "") + ("" if inside else "  move closer")
    if not label:
        return
    img = font.render(txt, True, T.TEXT if inside else T.DIM)
    box = img.get_rect(midtop=(sp[0], sp[1] + 22))
    pg.draw.rect(surf, T.BG, box.inflate(8, 2), border_radius=3)
    surf.blit(img, box)
