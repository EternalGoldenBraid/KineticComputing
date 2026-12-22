"""Developer panel for the pose-driven sandbox: shows what the mapper sees, so the user can see why the sphere moves.

Two normalised views of the upper body (front: x/y, side: z/y) with the calibrated neutral, the dead zone and the
saturation box around it, plus the current wrist, force bars, calibration progress and tracking health.
Units are shoulder widths, as in the mapper. Drawn with pygame only.
"""

import numpy as np

from .capture import BONES

UPPER = [(a, b) for a, b in BONES if max(a, b) <= 24]
BG, FG, DIM = (17, 20, 24), (230, 230, 230), (90, 96, 106)
C_BONE, C_WRIST, C_NEUTRAL, C_DEAD, C_FULL = (79, 195, 247), (239, 83, 80), (255, 213, 79), (129, 199, 132), (186, 104, 200)
C_BAD = (239, 83, 80)
AXES = ("x", "y", "z")
W, VIEW = 330, 156


def _view(pg, surf, font, ox, oy, mapper, ax, ay, title, flip=(1, 1)):
    """One 2-D projection of the normalised pose. (ax, ay) are the axes shown horizontally / vertically."""
    s = VIEW / 4.0  # px per shoulder width; the panel shows +-2
    cx, cy = ox + VIEW // 2, oy + VIEW // 2
    pg.draw.rect(surf, (24, 28, 34), (ox, oy, VIEW, VIEW))
    surf.blit(font.render(title, True, DIM), (ox + 4, oy + 2))
    pt = lambda p: (int(cx + flip[0] * s * p[ax]), int(cy - flip[1] * s * p[ay]))
    n = mapper.neutral
    if n is not None:
        box = lambda r, c: pg.draw.rect(surf, c, (cx + flip[0] * s * n[ax] - r * s, cy - flip[1] * s * n[ay] - r * s, 2 * r * s, 2 * r * s), 1)
        box(mapper.full, C_FULL)
        box(mapper.dead, C_DEAD)
        pg.draw.circle(surf, C_NEUTRAL, pt(n), 3)
    p = mapper.pose
    if p is None:
        surf.blit(font.render("no pose", True, C_BAD), (ox + 40, oy + VIEW // 2 - 8))
        return
    for a, b in UPPER:
        pg.draw.line(surf, C_BONE, pt(p[a]), pt(p[b]), 2)
    w = mapper.wrist_xyz
    if w is not None:
        pg.draw.circle(surf, C_WRIST, pt(w), 6, 2)


def draw_dev(pg, surf, font, inp, force, fps):
    m = inp.map
    x0 = surf.get_width() - W
    pg.draw.rect(surf, BG, (x0, 0, W, surf.get_height()))
    _view(pg, surf, font, x0 + 6, 8, m, 0, 1, "front (x,y)", flip=(-1 if m.mirror else 1, 1))
    _view(pg, surf, font, x0 + 6 + VIEW + 6, 8, m, 2, 1, "side (z,y)")
    y = VIEW + 20
    if m.calibrating:
        pg.draw.rect(surf, C_NEUTRAL, (x0 + 8, y, int((W - 16) * m.calib_progress), 10))
        pg.draw.rect(surf, DIM, (x0 + 8, y, W - 16, 10), 1)
        surf.blit(font.render("calibrating: hold hand at rest", True, C_NEUTRAL), (x0 + 8, y + 14))
    else:
        surf.blit(font.render("neutral set  [C] recalibrate", True, C_DEAD), (x0 + 8, y))
    y += 36
    d = None if (m.wrist_xyz is None or m.neutral is None) else m.wrist_xyz - m.neutral
    for i, ax in enumerate(AXES):  # offset (shoulder widths) and the resulting force per axis
        dd = 0.0 if d is None else float(d[i])
        surf.blit(font.render(f"{ax}  offset {dd:+.2f}  force {force[i]:+.1f}", True, FG), (x0 + 8, y))
        mid = x0 + W // 2
        pg.draw.line(surf, DIM, (mid, y + 20), (mid, y + 32), 1)
        pg.draw.rect(surf, C_DEAD, (mid - m.dead * 60, y + 22, 2 * m.dead * 60, 8), 1)  # dead zone, 60 px per width
        pg.draw.rect(surf, C_WRIST if abs(dd) > m.dead else DIM, (mid + min(0, dd * 60), y + 24, abs(dd) * 60, 4))
        y += 38
    y += 8
    miss = 100.0 * m.n_missing / max(m.n_seen, 1)
    rows = [f"render {fps:4.0f} fps", f"estimator {getattr(inp, 'latency_ms', 0):.0f} ms", f"pose missing {miss:.0f} %"]
    for r in rows:
        surf.blit(font.render(r, True, C_BAD if r.startswith("pose") and miss > 20 else FG), (x0 + 8, y))
        y += 20
    y += 8
    for r in ("green box: dead zone (no force)", "purple box: full force", "yellow dot: calibrated neutral", "red ring: wrist now",
              "[D] panel  [V] view  [C] recalibrate", "[R] new cue  [Esc] quit"):
        surf.blit(font.render(r, True, DIM), (x0 + 8, y))
        y += 18
