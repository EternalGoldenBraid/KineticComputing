"""Cube-view rendering of the spatial flux substrate (WP7.13 stage 2): a dense arrow field and a scalar heatmap on a slice.

The slice is the plane through the sphere normal to `axis`. Arrows show F, coloured by |F|. The heatmap shows the energy
density 0.5 |F|^2. Flux is not curl-free, so F has no true potential; the energy density is only a magnitude picture.
"""

import numpy as np

from . import theme

AXES = "xyz"


ramp = theme.ramp


def slice_points(axis: int, level: float, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Points of the plane normal to `axis` at `level`, a (len a, len b, 3) lattice over the two other axes."""
    i, j = [k for k in range(3) if k != axis]
    P = np.zeros((len(a), len(b), 3))
    P[..., axis] = level
    P[..., i] = a[:, None]
    P[..., j] = b[None, :]
    return P


def draw_slice(pg, surf, cam, fn, axis: int, level: float, f_ref: float, n_cells: int, font, arrows: int = 9, legend: bool = True, efn=None, e_ref=None, kind: str = "0.5|F|^2 (flux has no potential)"):
    """Heatmap (cells at the substrate's own resolution) under a dense arrow field; `f_ref` is the |F| that maps to the top colour."""
    half = 1.0 / (n_cells - 1)
    g = np.linspace(-1.0, 1.0, n_cells)
    layer = pg.Surface(surf.get_size(), pg.SRCALPHA)
    e_ref = 0.5 * f_ref**2 if e_ref is None else e_ref
    centres = slice_points(axis, level, g, g)
    i, j = [k for k in range(3) if k != axis]
    for u in range(n_cells):
        for v in range(n_cells):
            F = fn(centres[u, v])
            e = efn(centres[u, v]) if efn is not None else 0.5 * float(F @ F)
            if e < 1e-4 * e_ref:
                continue
            corners = []
            for du, dv in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                c = centres[u, v].copy()
                c[i] = np.clip(c[i] + du * half, -1, 1)
                c[j] = np.clip(c[j] + dv * half, -1, 1)
                corners.append(cam.project(c)[0])
            pg.draw.polygon(layer, (*ramp(e / e_ref), 120), corners)
    surf.blit(layer, (0, 0))
    ga = np.linspace(-0.9, 0.9, arrows)
    for p in slice_points(axis, level, ga, ga).reshape(-1, 3):
        F = fn(p)
        n = float(np.linalg.norm(F))
        if n < 1e-3:
            continue
        col = ramp(0.3 + 0.7 * n / f_ref)
        a, _, _ = cam.project(p)
        b, _, _ = cam.project(p + F / n * min(0.25, 0.25 * n / f_ref + 0.04))
        pg.draw.line(surf, col, a, b, 2)
        pg.draw.circle(surf, col, b, 3)
    if not legend:
        return
    lines = (f"heat: energy density {kind}", "arrows: F, colour |F|", f"slice {AXES[axis]} = {level:+.2f} through the sphere")
    lh = font.get_linesize() + 1
    w = max(font.size(t)[0] for t in lines) + 86
    x, y = 8, surf.get_height() - lh * len(lines) - 10
    theme.backing(pg, surf, pg.Rect(x - 4, y - 4, w, lh * len(lines) + 8))
    for k in range(70):
        pg.draw.line(surf, ramp(k / 69), (x + k, y + 4), (x + k, y + lh - 4))
    for k, t in enumerate(lines):
        surf.blit(font.render(t, True, theme.TEXT if k == 0 else theme.DIM), (x + (78 if k == 0 else 0), y + k * lh))


def draw_diff_slice(pg, surf, cam, fn, base, axis: int, level: float, d_ref: float, n_cells: int, font, arrows: int = 9):
    """Difference view: dF = F_adapted - F_baseline on the slice. Amber where the adapted field is stronger along the
    baseline direction, moss where weaker; opacity grows with |dF| / d_ref, so zero difference draws nothing."""
    half = 1.0 / (n_cells - 1)
    g = np.linspace(-1.0, 1.0, n_cells)
    layer = pg.Surface(surf.get_size(), pg.SRCALPHA)
    centres = slice_points(axis, level, g, g)
    i, j = [k for k in range(3) if k != axis]

    def sgn_colour(p):
        F0, dF = base(p), fn(p) - base(p)
        s = float(dF @ F0)
        return (theme.ACCENT if s >= 0 else theme.MOSS), dF

    for u in range(n_cells):
        for v in range(n_cells):
            col, dF = sgn_colour(centres[u, v])
            a = min(float(np.linalg.norm(dF)) / d_ref, 1.0)
            if a < 0.02:
                continue
            corners = []
            for du, dv in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                c = centres[u, v].copy()
                c[i], c[j] = np.clip(c[i] + du * half, -1, 1), np.clip(c[j] + dv * half, -1, 1)
                corners.append(cam.project(c)[0])
            pg.draw.polygon(layer, (*col, int(40 + 150 * a)), corners)
    surf.blit(layer, (0, 0))
    ga = np.linspace(-0.9, 0.9, arrows)
    for p in slice_points(axis, level, ga, ga).reshape(-1, 3):
        col, dF = sgn_colour(p)
        n = float(np.linalg.norm(dF))
        if n / d_ref < 0.05:
            continue
        a, _, _ = cam.project(p)
        b, _, _ = cam.project(p + dF / n * min(0.25, 0.25 * n / d_ref + 0.04))
        pg.draw.line(surf, col, a, b, 2)
        pg.draw.circle(surf, col, b, 3)
    lines = ("F_adapted - F_baseline", "amber stronger, moss weaker", f"slice {AXES[axis]} = {level:+.2f} through the sphere")
    lh = font.get_linesize() + 1
    w = max(font.size(t)[0] for t in lines) + 12
    x, y = 8, surf.get_height() - lh * len(lines) - 10
    theme.backing(pg, surf, pg.Rect(x - 4, y - 4, w, lh * len(lines) + 8))
    for k, t in enumerate(lines):
        surf.blit(font.render(t, True, theme.TEXT if k == 0 else theme.DIM), (x, y + k * lh))
