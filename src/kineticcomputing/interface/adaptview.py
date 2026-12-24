"""The adaptation card (WP7.4): theta traces with the trust band, per-trial time to the cue (adapted vs baseline), effect size.

Drawn into the scene's lower right. It reads only numbers from the adapter and the shadow run.
"""

import numpy as np

from . import theme as T
from .adapt import NAMES, TRUST

SPAN = 0.7  # the plotted ratio range is 1 +- SPAN, so the +-TRUST band sits inside with a margin


def sparkline(pg, surf, rect, ys, lo, hi, band=None, col=T.ACCENT):
    pg.draw.rect(surf, T.PANEL, rect)
    if band is not None:
        y0, y1 = (rect.bottom - (b - lo) / (hi - lo) * rect.height for b in band)
        shade = pg.Surface((rect.width, max(int(abs(y1 - y0)), 1)), pg.SRCALPHA)
        shade.fill((*T.BARK, 70))
        surf.blit(shade, (rect.x, int(min(y0, y1))))
        for yy in (y0, y1):
            pg.draw.line(surf, T.BARK, (rect.x, yy), (rect.right - 1, yy), 1)
    mid = rect.bottom - (1.0 - lo) / (hi - lo) * rect.height
    pg.draw.line(surf, T.FAINT, (rect.x, mid), (rect.right - 1, mid), 1)
    if len(ys) > 1:
        xs = np.linspace(rect.x, rect.right - 1, len(ys))
        pts = [(x, rect.bottom - (min(max(y, lo), hi) - lo) / (hi - lo) * rect.height) for x, y in zip(xs, ys)]
        pg.draw.lines(surf, col, False, pts, 2)


def draw_card(pg, surf, font, adapter, fx, shadow, effect: float, aniso: float, rect=None):
    lh = font.get_linesize() + 1
    note = "theta is scalar: scale only, not direction"
    w = max(font.size(note)[0] + 16, font.size("gamma_s  +100%  ")[0] + 150)
    rows = 1 + len(NAMES) + 1 + 1 + 1
    rh = int(lh * 1.5)  # taller trace rows so a drift is readable
    H = lh * 4 + rh * (len(NAMES) + 1) + 14
    r = rect or pg.Rect(surf.get_width() - w - 8, surf.get_height() - H - 8, w, H)
    T.backing(pg, surf, r)
    x, y = r.x + 8, r.y + 6
    state = {"on": "ADAPTING", "frozen": "FROZEN", "off": "OFF"}[adapter.state]
    surf.blit(font.render(f"adaptation {state}", True, T.ACCENT if adapter.state == "on" else T.TEXT), (x, y))
    eff = font.render(f"effect {100 * effect:.0f}%", True, T.DIM)
    surf.blit(eff, (r.right - eff.get_width() - 8, y))
    y += lh
    lab = font.size("gamma_s ")[0]
    sw = r.width - 16 - lab - font.size("+100%")[0] - 8
    for k, n in enumerate(NAMES):
        ys = [t[k] for t in adapter.trace]
        v = ys[-1] if ys else 1.0
        surf.blit(font.render(n, True, T.DIM), (x, y + (rh - lh) // 2))
        sparkline(pg, surf, pg.Rect(x + lab, y + 2, sw, rh - 4), ys, 1 - SPAN, 1 + SPAN, (1 - TRUST, 1 + TRUST),
                  T.CLAY if abs(v - 1) >= TRUST - 1e-3 else T.ACCENT)
        surf.blit(font.render(f"{100 * (v - 1):+.0f}%", True, T.TEXT), (x + lab + sw + 6, y + (rh - lh) // 2))
        y += rh
    surf.blit(font.render("time to cue", True, T.DIM), (x, y + (rh - lh) // 2))
    rows_ = shadow.rows[-12:] if shadow is not None else []
    pts = [(row["adapted"]["time"], row["baseline"]["time"]) for row in rows_]
    top = max([t for p in pts for t in p if t is not None] + [1.0])
    bx = x + font.size("time to cue ")[0]
    box = pg.Rect(bx, y + 2, r.right - 8 - bx, rh - 4)
    pg.draw.rect(surf, T.PANEL, box)
    for k, (a, b) in enumerate(pts):
        cx = box.x + (k + 0.5) * box.width / 12
        for val, col, dx in ((b, T.MIST, -2), (a, T.ACCENT, 2)):
            if val is not None:
                pg.draw.circle(surf, col, (cx + dx, box.bottom - val / top * box.height), 2)
    leg = font.render("adapted", True, T.ACCENT), font.render("baseline", True, T.MIST)
    y += rh
    surf.blit(font.render(f"field Jacobian anisotropy {aniso:.1f}", True, T.DIM), (x, y))
    y += lh
    surf.blit(font.render(note, True, T.DIM), (x, y))
    y += lh
    surf.blit(leg[0], (x, y))
    surf.blit(leg[1], (x + leg[0].get_width() + 12, y))
