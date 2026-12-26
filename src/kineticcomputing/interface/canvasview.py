"""WP7.22 virtual canvas: the screen is a viewport onto a large synthetic canvas of hex cells; hand motion moves it as paper on a table.

World coordinates are isotropic (x in aspect units, y in [-1, 1] at the home view). The paper transform q = (tx, ty, log s, theta) of
`transform.PaperState` maps world to screen: p_screen = s R(theta) p_world + t. The canvas holds two cell levels, words (big hexagons)
and letters (small ones inside them), faded by zoom. Letters stay upright. The cue is one letter cell. The amber outline is the
viewport after the glide (`transform.coast`), drawn in the current view; the minimap shows the whole canvas, the viewport, the ghost and
the cue. Pure synthetic drawing: nothing here reads a camera frame."""

from collections import deque
from pathlib import Path

import numpy as np

from . import theme as T
from . import transform as TR

HALF = np.array([3.2, 2.4])  # canvas half-extent in world units
R_LET, R_WORD = 0.12, 0.72
LETTERS = "ETAOINSHRDLUCMFWYPVBGKQJXZ"
WORDS = ("move", "glide", "paper", "slide", "turn", "zoom", "swipe", "flick", "pan", "drift", "coast", "brake", "clutch", "plane", "hand",
         "cell", "word", "letter", "page", "field", "flow", "wind", "spin", "reach")
ZOOM = (-2.5, 1.5)  # log s limits
_V = np.array([[np.cos(np.pi / 6 + k * np.pi / 3), np.sin(np.pi / 6 + k * np.pi / 3)] for k in range(6)])  # pointy-top hexagon


def rot(theta: float) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, s], [-s, c]])


def to_screen(q, p):
    """World points (n, 2) -> screen plane (isotropic units) under q."""
    return np.exp(q[2]) * (np.asarray(p, float) @ rot(q[3])) + np.asarray(q[:2])


def to_world(q, x):
    return ((np.asarray(x, float) - np.asarray(q[:2])) @ rot(q[3]).T) / np.exp(q[2])


def lattice(R, half=HALF):
    """Pointy-top hex centres of radius R covering the half-extent, rows alternate by half a cell."""
    dx, dy = np.sqrt(3) * R, 1.5 * R
    rows = np.arange(-int(half[1] / dy), int(half[1] / dy) + 1)
    pts = [((np.arange(-int(half[0] / dx) - 1, int(half[0] / dx) + 2) + 0.5 * (r % 2)) * dx, r * dy) for r in rows]
    C = np.array([(x, y) for xs, y in pts for x in xs])
    return C[(np.abs(C[:, 0]) <= half[0]) & (np.abs(C[:, 1]) <= half[1])]


class Canvas:
    """The world: letter and word lattices, labels, one cue letter (seeded)."""

    def __init__(self, seed: int = 0):
        self.letters, self.words = lattice(R_LET), lattice(R_WORD)
        rng = np.random.default_rng(seed)
        self.cue = int(np.argmin(((self.letters - rng.uniform(-0.6, 0.6, 2) * HALF) ** 2).sum(1)))
        self.cue_word = self.word_of(self.letters[self.cue])

    def word_of(self, p) -> int:
        return int(np.argmin(((self.words - np.asarray(p)) ** 2).sum(1)))

    def letter_label(self, i: int) -> str:
        return LETTERS[i % len(LETTERS)]

    def word_label(self, i: int) -> str:
        return WORDS[i % len(WORDS)]

    @property
    def cue_text(self) -> str:
        return f"{self.letter_label(self.cue)} in {self.word_label(self.cue_word)}"

    def new_cue(self, rng) -> None:
        self.cue = int(rng.integers(len(self.letters)))
        self.cue_word = self.word_of(self.letters[self.cue])


def level_alpha(q):
    """(letters, words) visibility from the zoom: words alone zoomed out, letters alone zoomed in, both between."""
    s = float(np.exp(q[2]))
    return float(np.clip((s - 0.45) / 0.35, 0, 1)), float(np.clip((1.1 - s) / 0.5, 0, 1))


def level_name(q) -> str:
    a, b = level_alpha(q)
    return "letters" if b == 0 else "words" if a == 0 else "words+letters"


class _Labels:
    def __init__(self, pg):
        self.pg, self.fonts, self.cache = pg, {}, {}

    def get(self, text, px, colour):
        size = min(max(int(px), 8), 72)
        size = 8 if size < 12 else int(round(size / 4) * 4)
        key = (text, size, colour)
        if key not in self.cache:
            f = self.fonts.setdefault(size, self.pg.font.SysFont("dejavusans", size))
            self.cache[key] = f.render(text, True, colour)
        return self.cache[key]


_labels = {}


def reset_fonts():
    """Drop cached fonts: they dangle after pygame.quit()."""
    _labels.clear()


def viewport_corners(aspect):
    return np.array([[-aspect, -1], [aspect, -1], [aspect, 1], [-aspect, 1]], float)


def draw_canvas(pg, surf, rect, canvas: Canvas, q, ghost=None, trail=(), font=None, minimap=True, trail_world=(), prints=None, now=0.0):
    """Draws the canvas in `rect` of surf. q is the current transform, ghost the transform after the glide, trail the past view centres
    (world coordinates). Returns nothing."""
    lab = _labels.setdefault(id(pg), _Labels(pg))
    sub = surf.subsurface(rect)
    sub.fill(T.BG)
    w, h = rect.size
    a = w / h
    px = lambda P: np.column_stack([w / 2 + (h / 2) * P[:, 0], h / 2 - (h / 2) * P[:, 1]])
    s = float(np.exp(q[2]))
    al, aw = level_alpha(q)
    for C, R, alpha, fill_idx, labeller, hue in ((canvas.words, R_WORD, 1.0, canvas.cue_word, canvas.word_label, aw),
                                                  (canvas.letters, R_LET, al, canvas.cue, canvas.letter_label, al)):
        if alpha <= 0.02 and hue <= 0.02:
            continue
        P = px(to_screen(q, C))
        r = R * s * h / 2
        vis = (P[:, 0] > -2 * r) & (P[:, 0] < w + 2 * r) & (P[:, 1] > -2 * r) & (P[:, 1] < h + 2 * r)
        idx = np.flatnonzero(vis)
        V = (_V @ rot(q[3]))
        edge = T.lerp(T.BG, T.BARK if R == R_WORD else T.FAINT, 1.0 if R == R_WORD else alpha)
        for i in idx:
            poly = P[i] + r * 0.96 * V * np.array([1, -1])
            if i == fill_idx:
                pg.draw.polygon(sub, T.lerp(T.BG, T.BERRY, 0.55 if R == R_LET else 0.18 * max(hue, 0.3)), poly)
                pg.draw.polygon(sub, T.BERRY, poly, 2)
            else:
                pg.draw.polygon(sub, edge, poly, 1)
            if hue > 0.08 and r > 6:
                col = T.lerp(T.BG, T.TEXT if i == fill_idx else (T.DIM if R == R_LET else T.SAGE), hue)
                im = lab.get(labeller(int(i)), r * (0.9 if R == R_LET else 0.45), col)
                sub.blit(im, im.get_rect(center=(int(P[i, 0]), int(P[i, 1]))))
    corners = viewport_corners(a)
    if ghost is not None:
        g = px(to_screen(q, to_world(ghost, corners)))
        pg.draw.polygon(sub, T.ACCENT, g, 2)
    for k, c in enumerate(trail):
        p = px(to_screen(q, np.asarray(c)[None]))[0]
        pg.draw.circle(sub, T.lerp(T.FAINT, T.SAGE, (k + 1) / len(trail)), p, 2)
    if prints is not None:
        prints.draw(pg, sub, px, q, now)
    if minimap:
        mw = max(120, w // 5)
        mh = round(mw * HALF[1] / HALF[0])
        m = pg.Rect(w - mw - 8, h - mh - 8, mw, mh)
        pg.draw.rect(sub, T.PANEL, m)
        mp = lambda P: np.column_stack([m.centerx + m.w / 2 * P[:, 0] / HALF[0], m.centery - m.h / 2 * P[:, 1] / HALF[1]])
        old = sub.get_clip()
        sub.set_clip(m)
        for p in mp(canvas.words):
            pg.draw.circle(sub, T.FAINT, p, 2)
        if len(trail):
            for p in mp(np.asarray(trail, float)):
                pg.draw.circle(sub, T.SAGE, p, 1)
        pg.draw.polygon(sub, T.TEXT, mp(to_world(q, corners)), 1)
        if ghost is not None:
            pg.draw.polygon(sub, T.ACCENT, mp(to_world(ghost, corners)), 1)
        pg.draw.circle(sub, T.BERRY, mp(canvas.letters[canvas.cue][None])[0], 3)
        sub.set_clip(old)
        pg.draw.rect(sub, T.BARK, m, 1)


class Handprints:
    """Faint stamps of the tracked hand skeleton in canvas-world coordinates (they move with pan, zoom and rotation), from
    skeleton nodes only. `add(t, q, slot_xy, dim)` stamps when `interval` has passed; stamps fade over `fade` seconds."""

    HUES = (T.SAGE, T.ACCENT)  # one per hand slot

    def __init__(self, interval: float = 0.3, fade: float = 4.0, cap: int = 24, on: bool = True):
        self.interval, self.fade, self.cap, self.on = interval, fade, cap, on
        self.items = deque()  # (t, world pts (N,2), slot, dim)
        self.last = -1e9

    def add(self, t, q, slots_xy, dim=False):
        """slots_xy: list of (slot, pts (21,2) in screen-plane units, or None when that hand is missing)."""
        if not self.on or t - self.last < self.interval:
            return
        stamped = False
        for slot, xy in slots_xy:
            if xy is not None and len(xy) == 21:
                self.items.append((t, to_world(q, np.asarray(xy, float)), slot, dim))
                stamped = True
        if stamped:
            self.last = t
        while len(self.items) > self.cap:
            self.items.popleft()

    def clear(self):
        self.items.clear()

    def draw(self, pg, sub, px, q, now):
        if not self.on:
            return
        from .graph import HAND21

        while self.items and now - self.items[0][0] > self.fade:
            self.items.popleft()
        for t, W, slot, dim in self.items:
            a = (1.0 - (now - t) / self.fade) * (0.35 if dim else 0.7)
            col = T.lerp(T.BG, self.HUES[slot % 2], max(a, 0.0))
            P = px(to_screen(q, W))
            for i, j in HAND21.edges:
                pg.draw.line(sub, col, P[i], P[j], 1)
            for p in P:
                pg.draw.circle(sub, col, p, 2)


class CanvasMode:
    """Hand points -> transform increment -> PaperState (with the clutch and brake gains), plus gestures.

    `update(t, x, ok, pg, bg, keys)` once per new sample; x (n, 2) points in isotropic plane units. `rest_deadband` (units/s in the
    increment rate, per component) removes hand jitter creep."""

    HIST = 90  # trail length (frames)
    KEY_RATE = {"rot+": (3, 1.5), "rot-": (3, -1.5), "zoom+": (2, 1.0), "zoom-": (2, -1.0)}  # keyboard stand-ins: component, rate

    def __init__(self, seed: int = 0, store_path="data/gestures/gestures.json", deadband: float = 0.02, horizon: float = 0.6):
        self.canvas, self.state = Canvas(seed), TR.PaperState()
        self.deadband, self.horizon = deadband, horizon
        self.prev = self.prev_ok = self.t = None
        self.path = Path(store_path)
        self.store = TR.GestureStore.load(self.path) if self.path.exists() else TR.GestureStore()
        self.hist = deque(maxlen=self.HIST)  # past view centres in the world
        self.recent = deque(maxlen=200)  # (t, q) for matching
        self.rec = None  # (name, [t], [q]) while recording
        self.play = None  # (t0, t, q) while a stored gesture plays
        self.match_on, self.matched, self.matched_t, self._active = False, [], -9.0, False
        self.last = None
        self.prints = Handprints()
        self.selected = 0  # index into store.names for the panel and Play

    @property
    def selected_name(self) -> str:
        names = self.store.names
        return names[min(self.selected, len(names) - 1)] if names else ""

    def select(self, d: int) -> None:
        n = len(self.store.names)
        self.selected = (self.selected + d) % n if n else 0

    def next_name(self) -> str:
        taken, k = set(self.store.names), 1
        while f"g{k}" in taken:
            k += 1
        return f"g{k}"

    def _deadband(self, r):
        a = np.abs(r)
        return np.sign(r) * np.maximum(a - self.deadband, 0.0)

    def update(self, t, x, ok=None, pointer_gain=1.0, brake_gain=0.0, keys=()):
        """Returns q. A playing gesture overrides the state; otherwise the hand drives it and it glides."""
        x = None if x is None else np.asarray(x, float)[:, :2]
        st = self.state
        if self.play is not None:
            t0, tt, Q = self.play
            u = t - t0
            if u >= tt[-1]:
                st.q = Q[-1].copy()
                self.play = None
            else:
                q_new = np.array([np.interp(u, tt, Q[:, d]) for d in range(4)])
                st.v = (q_new - st.q) / max(t - (self.t if self.t is not None else t - 1e-3), 1e-3)
                st.q = q_new
        elif self.t is not None and t > self.t:
            dt = t - self.t
            rate = np.zeros(4)
            self.last = None
            if x is not None and self.prev is not None:
                self.last = TR.increment(self.prev, x, None, (self.prev_ok, np.ones(len(x), bool) if ok is None else np.asarray(ok, bool)))
                if self.last.n:
                    rate = self._deadband(self.last.vector() / dt)
            for k in keys:
                if k in self.KEY_RATE:
                    d, v = self.KEY_RATE[k]
                    rate[d] += v
            st.step(dt, rate, pointer_gain, brake_gain)
            lo, hi = ZOOM
            if not lo <= st.q[2] <= hi:
                st.q[2], st.v[2] = float(np.clip(st.q[2], lo, hi)), 0.0
            st.q[:2] = np.clip(st.q[:2], -6.0, 6.0)
        if x is not None:
            self.prev, self.prev_ok = x.copy(), np.ones(len(x), bool) if ok is None else np.asarray(ok, bool).copy()
        else:
            self.prev = None
        self.t = t
        self.hist.append(to_world(st.q, np.zeros((1, 2)))[0])
        self.recent.append((t, st.q.copy()))
        if self.rec is not None:
            self.rec[1].append(t)
            self.rec[2].append(st.q.copy())
        self._match(t)
        return st.q.copy()

    def ghost(self, brake_gain=0.0, dt=1 / 30):
        h = max(int(self.horizon / dt), 1)
        Q, _ = TR.coast(self.state, h, dt, brake_gain)
        return Q[-1]

    def _match(self, t):
        if not self.match_on or self.rec is not None or self.play is not None or len(self.store.items) == 0:
            return
        v = np.abs(self.state.v)
        if float(v.max()) > 0.03:
            self._active = True
        elif self._active:
            self._active = False
            traj = np.array([q for tt, q in self.recent if tt > t - 2.0])
            if len(traj) >= 8 and float(np.abs(traj - traj[0]).max()) > 0.1:
                self.matched, self.matched_t = TR.match(traj, self.store), t

    def command(self, args, now: float) -> str:
        sub = args[0] if args else ""
        name = args[1] if len(args) > 1 else ""
        if sub == "rec" and name:
            self.rec = (name, [], [])
            return f"recording gesture {name} (:gesture stop)"
        if sub == "stop":
            if self.rec is None:
                return "not recording"
            n, t, q = self.rec
            self.rec = None
            if len(t) < 2:
                return "too short, nothing saved"
            self.store.add(n, np.array(t) - t[0], q)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.store.save(self.path)
            self.selected = self.store.names.index(n) if n in self.store.names else self.selected
            return f"saved {n} ({len(t)} samples) to {self.path}"
        if sub == "play" and name:
            items = [(tt, qq) for nn, tt, qq in self.store.items if nn == name]
            if not items:
                return f"no gesture {name}; :gesture list"
            tt, qq = items[-1]
            self.play = (self.t or 0.0, tt, qq)
            return f"playing {name}"
        if sub == "list":
            return "gestures: " + (", ".join(f"{n} ×{sum(1 for m, _, _ in self.store.items if m == n)}" for n in self.store.names) or "none")
        if sub == "match" and name in ("on", "off"):
            self.match_on = name == "on"
            return f"match {name}"
        return "usage: gesture rec NAME | stop | play NAME | list | match on|off"

    @property
    def status(self) -> str:
        q = self.state.q
        s = (f"pan {q[0]:+.2f} {q[1]:+.2f}  zoom x{np.exp(q[2]):.2f}  rot {np.degrees(q[3]):+.0f}°  {level_name(q)}  cue {self.canvas.cue_text}")
        if self.rec is not None:
            s += f"   REC {self.rec[0]}"
        if self.play is not None:
            s += "   PLAY"
        return s
