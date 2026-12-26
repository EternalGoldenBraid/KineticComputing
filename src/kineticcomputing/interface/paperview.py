"""WP7.22 paper view: a synthetic page (grid and text-like rules, theme colours) drawn transformed by q = (tx, ty, log s, theta),
an amber ghost outline at the predicted glide q(t + h), and a short trail. Pure drawing: the state and the glide rollout come from
transform.py; nothing here touches a camera frame."""

import numpy as np

from . import theme as T

PAGE = (0.6, 0.8)  # half-width, half-height in plane units (3:4 page)


def quad(q, half=PAGE):
    """Page corners in plane coordinates for q: scale, rotate by theta, then translate."""
    tx, ty, ls, th = q
    c, s = np.cos(th) * np.exp(ls), np.sin(th) * np.exp(ls)
    a = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], float) * half
    return a @ np.array([[c, s], [-s, c]]) + (tx, ty)


def _xf(q, pts, half=PAGE):
    tx, ty, ls, th = q
    c, s = np.cos(th) * np.exp(ls), np.sin(th) * np.exp(ls)
    return np.asarray(pts, float) @ np.array([[c, s], [-s, c]]) + (tx, ty)


def draw_paper(pg, surf, cam, q, ghost=None, trail=(), font=None, grid=6):
    """Page body, grid lines, text-like rules, border; ghost outline (amber) and trail (dim dots). Returns the 4 pixel corners."""
    px = lambda p: [cam.project(v)[0] for v in p]
    body = px(quad(q))
    pg.draw.polygon(surf, T.PANEL, body)
    u = np.linspace(-1, 1, grid + 1)
    for k in u[1:-1]:  # grid lines in page coordinates, so they rotate and scale with the page
        for a, b in (((k, -1), (k, 1)), ((-1, k), (1, k))):
            p = px(_xf(q, np.array([a, b], float) * PAGE))
            pg.draw.line(surf, T.FAINT, p[0], p[1], 1)
    for k in np.linspace(-0.7, 0.7, 9):  # rules that read as lines of text and show the orientation (top is shorter)
        p = px(_xf(q, np.array([(-0.7, k), (0.7 if k < 0.6 else 0.2, k)]) * PAGE))
        pg.draw.line(surf, T.DIM, p[0], p[1], 2)
    pg.draw.polygon(surf, T.BARK, body, 2)
    if ghost is not None:
        pg.draw.polygon(surf, T.ACCENT, px(quad(ghost)), 2)
    pts = [cam.project((x, y))[0] for x, y in np.asarray(list(trail), float).reshape(-1, 2)[:, :2]]
    for i, p in enumerate(pts):
        pg.draw.circle(surf, T.lerp(T.FAINT, T.SAGE, (i + 1) / len(pts)), p, 2)
    return body
