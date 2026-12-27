"""Developer panel for the pose-driven Kinetic app: shows what the flux sees, so the user can see why the sphere moves.

Two normalised views of the skeleton (front: x/y, side: z/y), force bars and tracking health.
Units are shoulder widths. Drawn with pygame only.
"""

import numpy as np

from .capture import BONES
from .face_input import EDGES as FACE_EDGES
from .face_input import N_FACE
from .graph import HAND21

UPPER = [(a, b) for a, b in BONES if max(a, b) <= 24]
from . import theme as T
from .theme import BG, DIM, TEXT as FG

C_BONE, C_WRIST, C_NEUTRAL, C_DEAD, C_FULL = T.MIST, T.ACCENT, T.ACCENT, T.SAGE, T.LILAC
C_BAD, C_OK = T.CLAY, T.SAGE
AXES = ("x", "y", "z")
W, VIEW = 330, 156


def _view(pg, surf, font, ox, oy, mapper, ax, ay, title, flip=(1, 1)):
    """One 2-D projection of the normalised pose. (ax, ay) are the axes shown horizontally / vertically.

    Drawn in the mapper's frame (x mirrored when mapper.mirror), so the skeleton agrees with the force.
    """
    s = VIEW / 4.0  # px per shoulder width; the panel shows +-2
    cx, cy = ox + VIEW // 2, oy + VIEW // 2
    pg.draw.rect(surf, T.PANEL, (ox, oy, VIEW, VIEW))
    surf.blit(font.render(title, True, DIM), (ox + 4, oy + 2))
    pt = lambda p: (int(cx + flip[0] * s * p[ax]), int(cy - flip[1] * s * p[ay]))
    p = mapper.pose
    if p is not None and mapper.mirror:
        p = p * np.array([-1.0, 1.0, 1.0])
    if p is None or not np.isfinite(p[:, (ax, ay)]).any():
        surf.blit(font.render("no pose", True, C_BAD), (ox + 40, oy + 22))
        return
    for a, b in (HAND21.edges if len(p) == HAND21.n else FACE_EDGES if len(p) == N_FACE else UPPER):  # hand21, face or 33-node pose
        if np.isfinite(p[a, (ax, ay)]).all() and np.isfinite(p[b, (ax, ay)]).all():
            pg.draw.line(surf, C_BONE, pt(p[a]), pt(p[b]), 2)



def draw_dev(pg, surf, font, inp, force, fps, panel=None, mode=None, pill=None, title_font=None, timing=None, hands=()):
    m = inp.map
    x0 = surf.get_width() - W
    pg.draw.rect(surf, BG, (x0, 0, W, surf.get_height()))
    top = 8
    if mode is not None:  # persistent input label, same pill as the viewer
        r = pill(pg, surf, title_font or font, x0 + 6, 6, *mode)
        top = r.bottom + 6
    _view(pg, surf, font, x0 + 6, top, m, 0, 1, "front (x,y)")
    _view(pg, surf, font, x0 + 6 + VIEW + 6, top, m, 2, 1, "side (z,y)")
    y = top + VIEW + 10
    lh = font.get_linesize() + 2
    mid = x0 + W // 2 + 40
    for i, ax in enumerate(AXES):  # force per axis: label, value, centred bar on one row
        fi = float(force[i]) if np.isfinite(force[i]) else 0.0
        surf.blit(font.render(ax, True, DIM), (x0 + 8, y))
        surf.blit(font.render(f"{fi:+.1f}", True, FG), (x0 + 30, y))
        pg.draw.line(surf, T.BARK, (mid, y + 2), (mid, y + lh - 4), 1)
        pg.draw.rect(surf, C_WRIST, (mid + min(0, max(fi * 20, -120)), y + lh // 2 - 3, min(abs(fi) * 20, 120), 5))
        y += lh
    y += 6
    miss = 100.0 * m.n_missing / max(m.n_seen, 1)
    surf.blit(font.render(f"{fps:.0f} fps   estimator {getattr(inp, 'latency_ms', 0):.0f} ms", True, DIM), (x0 + 8, y))
    surf.blit(font.render(f"missing {miss:.0f} %", True, C_BAD if miss > 20 else DIM), (x0 + W - 12 - font.size(f"missing {miss:.0f} %")[0], y))
    y += lh
    if timing and "frame" in timing:  # rolling mean (p95) ms per stage, the three costliest
        top3 = sorted(((v["mean_ms"], k, v["p95_ms"]) for k, v in timing.items() if k not in ("frame", "wait")), reverse=True)[:3]
        fr = timing["frame"]
        for line in (f"frame {fr['mean_ms']:.0f} ms (p95 {fr['p95_ms']:.0f}) in ms:", "  ".join(f"{k} {mean:.1f}" for mean, k, _ in top3)):
            surf.blit(font.render(line, True, DIM), (x0 + 8, y))
            y += lh
    for line in hands:  # per-hand detection rate, node speed and force on the sphere
        surf.blit(font.render(T.fit(font, line, W - 16), True, DIM), (x0 + 8, y))
        y += lh
    y += 8
    if panel is not None:
        panel.draw(pg, surf, font, x0 + 8, y, W, surf.get_height() - 4)


HOLD_KEYS = ("right", "left", "up", "down", "away", "toward", "lost", "lift", "lower")  # held for a time span; "lost" drops the tracking
TAP_KEYS = ("reset", "recal", "calibrate", "cue", "graph", "help", "focus", "j", "k", "h", "l", "H", "L")  # one-shot actions at a time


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
    """'lost' (no body in view), 'ok', or 'none' for inputs without a pose mapper."""
    m = getattr(inp, "map", None)
    if m is None:
        return "none"
    if m.n_seen > 0 and m.pose is None:
        return "lost"
    return "ok"


class TrackingGate:
    """Debounced tracking state for the banner and the trial loop: lost after `lost_after` s without a valid detection,
    found again after `found_after` s of valid ones. Time, not frame counts, so 20 and 30 fps behave alike."""

    def __init__(self, found_after: float = 0.15):
        self.found_after, self.lost, self._last_ok, self._ok_since = found_after, False, None, None

    def update(self, t: float, valid: bool, lost_after: float) -> bool:
        """True while tracking counts as lost."""
        if self._last_ok is None:
            self._last_ok = t
        if valid:
            self._last_ok = t
            self._ok_since = t if self._ok_since is None else self._ok_since
            if self.lost and t - self._ok_since >= self.found_after:
                self.lost = False
        else:
            self._ok_since = None
            if not self.lost and t - self._last_ok >= lost_after:
                self.lost = True
        return self.lost


def draw_banner(pg, surf, fonts, rect, title, sub="", colour=FG, progress=None):
    """Large centred message over the scene rect, with an optional progress bar."""
    big, small = fonts
    tw, sw = big.size(title)[0], small.size(sub)[0] if sub else 0
    w, h = max(tw, sw, 260) + 40, 62 + (26 if sub else 0) + (16 if progress is not None else 0)
    r = pg.Rect(0, 0, w, h)
    r.center = rect.center
    box = pg.Surface(r.size, pg.SRCALPHA)
    box.fill((*T.BG, 232))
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
