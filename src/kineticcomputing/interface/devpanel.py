"""Developer panel for the pose-driven sandbox: shows what the mapper sees, so the user can see why the sphere moves.

Two normalised views of the upper body (front: x/y, side: z/y) with the calibrated neutral, the dead zone and the
saturation box around it, plus the current wrist, force bars, calibration progress and tracking health.
Units are shoulder widths, as in the mapper. Drawn with pygame only.
"""

import numpy as np

from .capture import BONES
from .graph import HAND21

UPPER = [(a, b) for a, b in BONES if max(a, b) <= 24]
BG, FG, DIM = (17, 20, 24), (230, 230, 230), (90, 96, 106)
C_BONE, C_WRIST, C_NEUTRAL, C_DEAD, C_FULL = (79, 195, 247), (239, 83, 80), (255, 213, 79), (129, 199, 132), (186, 104, 200)
C_BAD, C_OK = (239, 83, 80), (129, 199, 132)
AXES = ("x", "y", "z")
W, VIEW = 330, 156


def _view(pg, surf, font, ox, oy, mapper, ax, ay, title, flip=(1, 1), anchor=True):
    """One 2-D projection of the normalised pose. (ax, ay) are the axes shown horizontally / vertically.

    Everything is drawn in the mapper's frame (x mirrored when mapper.mirror), so skeleton, neutral and wrist agree with the force.
    """
    s = VIEW / 4.0  # px per shoulder width; the panel shows +-2
    cx, cy = ox + VIEW // 2, oy + VIEW // 2
    pg.draw.rect(surf, (24, 28, 34), (ox, oy, VIEW, VIEW))
    surf.blit(font.render(title, True, DIM), (ox + 4, oy + 2))
    pt = lambda p: (int(cx + flip[0] * s * p[ax]), int(cy - flip[1] * s * p[ay]))
    n = mapper.neutral if anchor else None
    if n is not None:
        box = lambda r, c: pg.draw.rect(surf, c, (cx + flip[0] * s * n[ax] - r * s, cy - flip[1] * s * n[ay] - r * s, 2 * r * s, 2 * r * s), 1)
        box(mapper.full, C_FULL)
        box(mapper.dead, C_DEAD)
        pg.draw.circle(surf, C_NEUTRAL, pt(n), 3)
    p = mapper.pose
    if p is not None and mapper.mirror:
        p = p * np.array([-1.0, 1.0, 1.0])
    if p is None:
        surf.blit(font.render("no pose", True, C_BAD), (ox + 40, oy + 22))
        return
    for a, b in (HAND21.edges if len(p) == HAND21.n else UPPER):  # hand21 vs 33-node pose
        pg.draw.line(surf, C_BONE, pt(p[a]), pt(p[b]), 2)
    if not anchor:
        return
    pg.draw.circle(surf, (170, 170, 170), pt(p[mapper.wrist]), 3)  # raw wrist, before the filter
    w = mapper.wrist_xyz
    if w is not None:
        pg.draw.circle(surf, C_WRIST, pt(w), 6, 2)  # filtered wrist: what the force uses


def draw_dev(pg, surf, font, inp, force, fps, panel=None, mode=None, pill=None, title_font=None, anchor=True):
    m = inp.map
    x0 = surf.get_width() - W
    pg.draw.rect(surf, BG, (x0, 0, W, surf.get_height()))
    top = 8
    if mode is not None:  # persistent input label, same pill as the viewer
        r = pill(pg, surf, title_font or font, x0 + 6, 6, *mode)
        top = r.bottom + 6
    _view(pg, surf, font, x0 + 6, top, m, 0, 1, "front (x,y)", anchor=anchor)
    _view(pg, surf, font, x0 + 6 + VIEW + 6, top, m, 2, 1, "side (z,y)", anchor=anchor)
    y = top + VIEW + 12
    if not anchor:
        pass  # flux mode has no neutral to set
    elif m.calibrating:
        pg.draw.rect(surf, C_NEUTRAL, (x0 + 8, y, int((W - 16) * m.calib_progress), 10))
        pg.draw.rect(surf, DIM, (x0 + 8, y, W - 16, 10), 1)
        surf.blit(font.render("calibrating: hold hand at rest", True, C_NEUTRAL), (x0 + 8, y + 14))
    else:
        surf.blit(font.render("neutral set  [C] recalibrate", True, C_DEAD), (x0 + 8, y))
    y += 36
    d = None if (m.wrist_xyz is None or m.neutral is None) else m.wrist_xyz - m.neutral
    for i, ax in enumerate(AXES):  # offset (shoulder widths) and the resulting force per axis
        dd = 0.0 if d is None else float(d[i])
        label = f"{ax}  offset {dd:+.2f}  force {force[i]:+.1f}" if anchor else f"{ax}  force {force[i]:+.1f}"
        surf.blit(font.render(label, True, FG), (x0 + 8, y))
        mid = x0 + W // 2
        pg.draw.line(surf, DIM, (mid, y + 20), (mid, y + 32), 1)
        if anchor:
            pg.draw.rect(surf, C_DEAD, (mid - m.dead * 60, y + 22, 2 * m.dead * 60, 8), 1)  # dead zone, 60 px per width
            pg.draw.rect(surf, C_WRIST if abs(dd) > m.dead else DIM, (mid + min(0, dd * 60), y + 24, abs(dd) * 60, 4))
        else:
            pg.draw.rect(surf, C_WRIST, (mid + min(0, max(force[i] * 20, -120)), y + 24, min(abs(force[i]) * 20, 120), 4))
        y += 38
    y += 8
    miss = 100.0 * m.n_missing / max(m.n_seen, 1)
    rows = [f"render {fps:4.0f} fps", f"estimator {getattr(inp, 'latency_ms', 0):.0f} ms", f"pose missing {miss:.0f} %"]
    for r in rows:
        surf.blit(font.render(r, True, C_BAD if r.startswith("pose") and miss > 20 else FG), (x0 + 8, y))
        y += 20
    y += 8
    if panel is not None:
        y += 4
        panel.draw(pg, surf, font, x0 + 8, y, W)


HOLD_KEYS = ("right", "left", "up", "down", "away", "toward", "lost", "lift", "lower")  # held for a time span; "lost" drops the tracking
TAP_KEYS = ("reset", "recal", "cue", "graph", "help", "focus", "j", "k", "h", "l", "H", "L")  # one-shot actions at a time


class Script:
    """Scripted avatar keys for headless regression shots: "right:1.5-2.5,up:3-4,lost:5-6,reset@7" (times in sim seconds)."""

    def __init__(self, text: str):
        self.holds, self.taps = [], []
        for tok in filter(None, (t.strip() for t in text.split(","))):
            if "@" in tok:
                name, t = tok.split("@")
                if name not in TAP_KEYS:
                    raise ValueError(f"unknown tap {name!r}; use one of {TAP_KEYS}")
                self.taps.append((float(t), name))
            else:
                name, span = tok.split(":")
                if name not in HOLD_KEYS:
                    raise ValueError(f"unknown key {name!r}; use one of {HOLD_KEYS}")
                t0, t1 = span.split("-")
                self.holds.append((name, float(t0), float(t1)))
        self.taps.sort()
        self._next = 0

    def held(self, t: float) -> set[str]:
        return {n for n, t0, t1 in self.holds if t0 <= t < t1}

    def due(self, t: float) -> list[str]:
        """Taps whose time has come, each returned once."""
        out = []
        while self._next < len(self.taps) and self.taps[self._next][0] <= t:
            out.append(self.taps[self._next][1])
            self._next += 1
        return out


class Feedback:
    """Short-lived on-screen messages on named channels, expiring in simulation time."""

    def __init__(self):
        self._m = {}

    def say(self, channel: str, text: str, t: float, colour=FG, dur: float = 2.0):
        self._m[channel] = (text, colour, t + dur)

    def get(self, channel: str, t: float):
        m = self._m.get(channel)
        return (m[0], m[1]) if m and t < m[2] else None


def input_state(inp) -> str:
    """'lost' (no body in view), 'calibrating', 'ok', or 'none' for inputs without a pose mapper."""
    m = getattr(inp, "map", None)
    if m is None:
        return "none"
    if m.n_seen > 0 and m.pose is None:
        return "lost"
    return "calibrating" if m.calibrating else "ok"


def draw_banner(pg, surf, fonts, rect, title, sub="", colour=FG, progress=None):
    """Large centred message over the scene rect, with an optional progress bar."""
    big, small = fonts
    tw, sw = big.size(title)[0], small.size(sub)[0] if sub else 0
    w, h = max(tw, sw, 260) + 40, 62 + (26 if sub else 0) + (16 if progress is not None else 0)
    r = pg.Rect(0, 0, w, h)
    r.center = rect.center
    box = pg.Surface(r.size, pg.SRCALPHA)
    box.fill((10, 12, 15, 225))
    surf.blit(box, r.topleft)
    pg.draw.rect(surf, colour, r, 2)
    surf.blit(big.render(title, True, colour), (r.centerx - tw // 2, r.y + 12))
    y = r.y + 58
    if sub:
        surf.blit(small.render(sub, True, FG), (r.centerx - sw // 2, y))
        y += 26
    if progress is not None:
        pg.draw.rect(surf, colour, (r.x + 20, y, int((w - 40) * progress), 8))
        pg.draw.rect(surf, DIM, (r.x + 20, y, w - 40, 8), 1)
