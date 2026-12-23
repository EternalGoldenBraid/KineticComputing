"""Cube-view rendering of the spatial flux substrate (WP7.13 stage 2): a dense arrow field and a scalar heatmap on a slice.

The slice is the plane through the sphere normal to `axis`. Arrows show F, coloured by |F|. The heatmap shows the energy
density 0.5 |F|^2. Flux is not curl-free, so F has no true potential; the energy density is only a magnitude picture.
"""

import numpy as np

AXES = "xyz"


def ramp(x: float) -> tuple[int, int, int]:
    """0 -> dark navy, 0.5 -> teal, 1 -> yellow."""
    x = float(np.clip(x, 0.0, 1.0))
    stops = ((0.0, (24, 34, 70)), (0.5, (40, 170, 160)), (1.0, (255, 220, 80)))
    for (x0, c0), (x1, c1) in zip(stops, stops[1:]):
        if x <= x1:
            t = (x - x0) / (x1 - x0)
            return tuple(int(a + t * (b - a)) for a, b in zip(c0, c1))
    return stops[-1][1]


def slice_points(axis: int, level: float, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Points of the plane normal to `axis` at `level`, a (len a, len b, 3) lattice over the two other axes."""
    i, j = [k for k in range(3) if k != axis]
    P = np.zeros((len(a), len(b), 3))
    P[..., axis] = level
    P[..., i] = a[:, None]
    P[..., j] = b[None, :]
    return P


def draw_slice(pg, surf, cam, fn, axis: int, level: float, f_ref: float, n_cells: int, font, arrows: int = 9, legend: bool = True):
    """Heatmap (cells at the substrate's own resolution) under a dense arrow field; `f_ref` is the |F| that maps to the top colour."""
    half = 1.0 / (n_cells - 1)
    g = np.linspace(-1.0, 1.0, n_cells)
    layer = pg.Surface(surf.get_size(), pg.SRCALPHA)
    e_ref = 0.5 * f_ref**2
    centres = slice_points(axis, level, g, g)
    i, j = [k for k in range(3) if k != axis]
    for u in range(n_cells):
        for v in range(n_cells):
            F = fn(centres[u, v])
            e = 0.5 * float(F @ F)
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
        col = ramp(n / f_ref)
        a, _, _ = cam.project(p)
        b, _, _ = cam.project(p + F / n * min(0.25, 0.25 * n / f_ref + 0.04))
        pg.draw.line(surf, col, a, b, 2)
        pg.draw.circle(surf, col, b, 3)
    if not legend:
        return
    x, y = 10, surf.get_height() - 62
    for k in range(70):
        pg.draw.line(surf, ramp(k / 69), (x + k, y), (x + k, y + 8))
    for dy, text, col in ((-4, "heat: energy density 0.5|F|^2 (not a potential: flux is", (200, 205, 215)),
                          (12, "not curl-free)   arrows: F, colour |F|", (200, 205, 215)),
                          (28, f"slice {AXES[axis]} = {level:+.2f} through the sphere", (140, 150, 165))):
        surf.blit(font.render(text, True, col), (x + (80 if dy < 28 else 0), y + dy))
