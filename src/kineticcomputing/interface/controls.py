"""In-window control panel with vim-style keys (pygame, no curses): live parameters, a `:` command line, `?` help.

Focus: Tab or ` toggles whether j/k/h/l act on the panel. Arrows and Q/E always drive the sphere (they are polled, not
handled here). `:` and `?` work from either focus. While the command line or the help is open it swallows every key.
`ControlPanel.handle(pg, event)` returns True when it consumed a KEYDOWN, so the caller skips its own bindings.
"""

from dataclasses import dataclass
from typing import Callable

FG, DIM, ACCENT, C_OK, C_BAD = (230, 230, 230), (90, 96, 106), (255, 213, 79), (129, 199, 132), (239, 83, 80)

HELP = [
    ("Sphere", [("arrows", "x / y force"), ("Q / E", "depth: away / toward"), ("W / S", "avatar: raise / lower both hands"), ("Space", "reset sphere to centre, restart trial"),
                ("R", "new cue"), ("P", "pause")]),
    ("View", [("V", "camera overlay <-> free 3D"), ("G", "graph view (skeleton, node colour = visibility)"),
              ("D", "dev panel on / off"), ("F11", "fullscreen (window is resizable)"), ("C", "recalibrate: hold the hand at rest")]),
    ("Flux", [(":set substrate spatial", "field over the cube (default); uniform = one force everywhere"), (":set slice x", "slice axis of the arrow field")]),
    ("Panel", [("Tab or `", "focus the panel / the sphere keys"), ("j / k", "next / previous parameter"), ("h / l", "decrease / increase"), ("H / L", "coarse step")]),
    ("Command line", [(":set kappa 8", "set a parameter by name"), (":recal :reset :cue :pause :calibrate", "same as the keys (K = calibrate: hold still for 3 + 4 s)"),
                      (":help kappa", "what a parameter does"), (":mode", "show the input mode"), (":q", "quit"), ("Esc / Enter", "cancel / run"),
                      ("?", "this help (any key closes)"), ("Esc", "quit")]),
]


# Single source of truth for what each parameter means: name -> (unit, one-line effect). Read by the panel hint, `?`
# help, `:help <param>` and the docs generator (param_clips).
PARAM_DOC = {
    "kappa": ("force per s", "how hard a gesture pushes: larger = stronger force from the same motion"),
    "tau_s": ("s", "how long the field remembers a gesture: larger = longer glide"),
    "substrate": ("choice", "uniform: one force everywhere from the mean motion; spatial: each node pushes near itself"),
    "sigma": ("cube half-sides", "how far a node's push spreads: larger = broader, softer field"),
    "diffuse": ("1/s", "how fast the field smooths out: larger = blurrier field"),
    "v_dead": ("shoulder widths/s", "deadband: node speeds below this give no force, so a still body keeps the field at rest (set by calibrate)"),
    "min_cutoff": ("Hz", "velocity filter at rest: lower = calmer idle field but slower to follow a gesture (set by calibrate)"),
    "beta": ("s", "how quickly the velocity filter opens up when the node accelerates: higher = less lag, more noise passes"),
    "slice": ("axis", "view only: the arrow slice is normal to this axis"),
    "mirror": ("switch", "flip left/right so the sphere moves like your reflection (recalibrates)"),
    "slots": ("count", "how many people or hands are tracked at once (each gets its own slot; all push the one shared field); changing it restarts tracking"),
    "select": ("choice", "which pose nodes count: all, a preset (hands+feet, face-min, ...) or custom; the others are dimmed in the graph and add no momentum"),
    "group": ("choice", "the node group the next row acts on (face.min, hand, foot, arm, ...)"),
    "use_group": ("switch", "add or remove the chosen group from the selection (makes it custom; the origin is then the centroid of the visible selected nodes)"),
    "mouth": ("switch", "face only: an open mouth multiplies kappa by 1 to 3"),
    "overlay": ("switch", "view only: camera image behind the cube"),
    "graph": ("switch", "view only: draw the skeleton and the nodes that count"),
}


@dataclass
class Param:
    name: str
    get: Callable[[], float | bool]
    set: Callable[[float | bool], None]
    step: float = 0.0  # 0 marks a boolean
    lo: float = 0.0
    hi: float = 1.0
    choices: tuple = ()  # a named setting that cycles instead of stepping
    when: Callable[[], bool] | None = None  # shown only while true (parameters of one control mode)

    @property
    def is_bool(self) -> bool:
        return self.step == 0.0 and not self.choices

    @property
    def range_text(self) -> str:
        return "/".join(self.choices) if self.choices else "on/off" if self.is_bool else f"{self.lo:g} to {self.hi:g}"

    @property
    def doc(self) -> str:
        unit, effect = PARAM_DOC[self.name]
        return f"{self.name} ({unit}; {self.range_text}): {effect}"

    def text(self) -> str:
        v = self.get()
        return str(v) if self.choices else ("on" if v else "off") if self.is_bool else f"{v:.0f}" if self.step >= 1 else f"{v:.2f}"

    def adjust(self, direction: int, coarse: bool = False):
        if self.choices:
            cur = self.get()
            i = self.choices.index(cur) if cur in self.choices else 0  # a custom selection is not among the presets
            self.set(self.choices[(i + direction) % len(self.choices)])
        elif self.is_bool:
            self.set(not self.get())
        else:
            self.set(round(min(max(self.get() + direction * self.step * (5 if coarse else 1), self.lo), self.hi), 4))

    def parse(self, s: str):
        if self.choices:
            if s not in self.choices:
                raise ValueError(f"{self.name} takes {'/'.join(self.choices)}")
            self.set(s)
        elif self.is_bool:
            if s.lower() not in ("on", "off", "1", "0", "true", "false"):
                raise ValueError(f"{self.name} takes on/off")
            self.set(s.lower() in ("on", "1", "true"))
        else:
            self.set(round(min(max(float(s), self.lo), self.hi), 4))


def build_params(mapper, state: dict, recalibrate: Callable, on_view: Callable, flux=None) -> list[Param]:
    """Parameters edited live. `mapper` is a PoseToForce (the input's pose normaliser) or None; `state` holds the viewer
    flags overlay and graph; `flux` is a controlmode.Flux."""
    P = []
    if mapper is not None:
        m = mapper
        if flux is not None:
            fx = flux
            spatial = lambda: fx.substrate == "spatial"
            P += [Param("kappa", lambda: fx.kappa, lambda v: setattr(fx, "kappa", v), 0.5, 0.0, 50.0),
                  Param("tau_s", lambda: fx.tau_s, lambda v: setattr(fx, "tau_s", max(v, 0.05)), 0.1, 0.05, 5.0),
                  Param("substrate", lambda: fx.substrate, lambda v: setattr(fx, "substrate", v), choices=("uniform", "spatial")),
                  Param("v_dead", lambda: fx.v_dead, lambda v: setattr(fx, "v_dead", min(max(v, 0.0), 0.8 * fx.v_full)), 0.005, 0.0, 0.3),
                  Param("min_cutoff", lambda: fx.node_filter.min_cutoff, lambda v: [setattr(f, "min_cutoff", max(v, 0.2)) for f in (fx.vel_filter, fx.node_filter)], 0.25, 0.2, 10.0),
                  Param("beta", lambda: fx.node_filter.beta, lambda v: [setattr(f, "beta", max(v, 0.0)) for f in (fx.vel_filter, fx.node_filter)], 0.05, 0.0, 5.0),
                  Param("sigma", lambda: fx.sigma, lambda v: setattr(fx, "sigma", max(v, 0.05)), 0.05, 0.05, 1.0, when=spatial),
                  Param("diffuse", lambda: fx.diffuse, lambda v: setattr(fx, "diffuse", v), 0.1, 0.0, 2.0, when=spatial),
                  Param("slice", lambda: fx.slice, lambda v: setattr(fx, "slice", v), choices=("x", "y", "z"), when=spatial)]

        def set_mirror(v):
            m.mirror = bool(v)
            recalibrate()  # the normaliser and velocity history live in the mirrored frame

        P.append(Param("mirror", lambda: m.mirror, set_mirror))
        P.append(Param("slots", lambda: state.get("slots", 1), lambda v: on_view("slots", int(round(v))), 1, 1, 4, when=lambda: state.get("has_slots", False)))
        P.append(Param("mouth", lambda: state.get("mouth", False), lambda v: on_view("mouth", bool(v)), when=lambda: state.get("has_mouth", False)))  # mouth_open scales kappa (face input)
    if (sel := state.get("select")) is not None:
        has = lambda: state.get("has_select", False)
        P += [Param("select", lambda: sel.name, sel.choose, choices=tuple(sel.names), when=has),
              Param("group", lambda: sel.group, lambda v: setattr(sel, "group", v), choices=sel.groups, when=has),
              Param("use_group", lambda: sel.has(sel.group), lambda v: sel.toggle(on=bool(v)), when=has)]
    P.append(Param("overlay", lambda: state["overlay"], lambda v: on_view("overlay", bool(v))))
    if mapper is not None:
        P.append(Param("graph", lambda: state["graph"], lambda v: on_view("graph", bool(v))))
    return P


class ControlPanel:
    def __init__(self, params: list[Param], actions: dict[str, Callable[[list[str]], str]]):
        self.params, self.actions = params, actions
        self.focus, self.sel, self.cmd, self.help, self.msg = False, 0, None, False, ""
        self.page = 0  # help page: 0 keys, 1 parameters

    @property
    def shown(self) -> list[Param]:
        return [p for p in self.params if p.when is None or p.when()]

    def handle(self, pg, e) -> bool:
        if e.type != pg.KEYDOWN:
            return False
        ch = getattr(e, "unicode", "") or ""
        if self.cmd is not None:
            return self._cmd_key(pg, e, ch)
        if self.help:
            if e.key in (pg.K_TAB, pg.K_RIGHT) or ch == "?":  # next page; any other key closes
                self.page = 1 - self.page
            else:
                self.help, self.page = False, 0
            return True
        if ch == ":":
            self.cmd = ""
            return True
        if ch == "?":
            self.help, self.page = True, 0
            return True
        if e.key in (pg.K_TAB, pg.K_BACKQUOTE):
            self.focus = not self.focus
            self.msg = "panel focus: j/k select, h/l change" if self.focus else "sphere focus"
            return True
        shown = self.shown
        if self.focus and ch in ("j", "k", "h", "l", "H", "L") and shown:
            self.sel = min(self.sel, len(shown) - 1)
            if ch in "jk":
                self.sel = (self.sel + (1 if ch == "j" else -1)) % len(shown)
            else:
                p = shown[self.sel]
                p.adjust(1 if ch in "lL" else -1, coarse=ch.isupper())
                self.msg = f"{p.name} = {p.text()}"
            return True
        return False

    def _cmd_key(self, pg, e, ch) -> bool:
        if e.key == pg.K_ESCAPE:
            self.cmd = None
        elif e.key in (pg.K_RETURN, pg.K_KP_ENTER):
            text, self.cmd = self.cmd, None
            self.msg = self.run(text)
        elif e.key == pg.K_BACKSPACE:
            self.cmd = self.cmd[:-1] if self.cmd else None
        elif ch.isprintable() and ch:
            self.cmd += ch
        return True

    def run(self, text: str) -> str:
        parts = text.split()
        if not parts:
            return ""
        verb, rest = parts[0], parts[1:]
        if verb == "set":
            names = {p.name: p for p in self.params}
            if len(rest) != 2 or rest[0] not in names:
                return f"usage: set <{'|'.join(names)}> <value>"
            try:
                names[rest[0]].parse(rest[1])
            except ValueError as err:
                return f"bad value: {err}"
            return f"{rest[0]} = {names[rest[0]].text()}"
        verb = {"q": "quit", "recalibrate": "recal"}.get(verb, verb)
        if verb == "help":
            if rest:
                hit = {p.name: p for p in self.params}.get(rest[0])
                return hit.doc if hit else f"no parameter {rest[0]!r}; try :help {self.params[0].name}"
            self.help = True
            return ""
        if verb in self.actions:
            try:
                return self.actions[verb](rest)
            except KeyError as err:
                return str(err.args[0])
        return f"unknown command: {verb}"

    def draw(self, pg, surf, font, x, y, w):
        head = "PARAMETERS  [panel focus]" if self.focus else "PARAMETERS  (Tab: focus)"
        surf.blit(font.render(head, True, ACCENT if self.focus else DIM), (x, y))
        y += 22
        for i, p in enumerate(self.shown):
            sel = self.focus and i == self.sel
            if sel:
                pg.draw.rect(surf, (45, 50, 58), (x - 4, y - 1, w - 8, 19))
            col = ACCENT if sel else FG
            surf.blit(font.render(("> " if sel else "  ") + p.name, True, col), (x, y))
            surf.blit(font.render(p.text(), True, col), (x + 150, y))
            y += 20
        shown = self.shown
        if self.focus and shown:  # hint for the selected row: what it is, its unit and range, what it does
            hint, line, y = shown[min(self.sel, len(shown) - 1)].doc, "", y + 6
            for word in hint.split():
                if line and font.size(line + " " + word)[0] > w - 12:
                    surf.blit(font.render(line, True, (170, 176, 186)), (x, y))
                    line, y = word, y + 18
                else:
                    line = (line + " " + word).strip()
            surf.blit(font.render(line, True, (170, 176, 186)), (x, y))
            y += 18
        return y

    def draw_cmdline(self, pg, surf, font, x, y):
        if self.cmd is not None:
            surf.blit(font.render(":" + self.cmd + "_", True, ACCENT), (x, y))


def draw_help(pg, surf, fonts, rect, params=(), page=0):
    big, small = fonts
    box = pg.Surface(rect.size, pg.SRCALPHA)
    box.fill((10, 12, 15, 255))
    surf.blit(box, rect.topleft)
    pg.draw.rect(surf, ACCENT, rect, 2)
    surf.blit(big.render("PARAMETERS" if page else "KEYS", True, ACCENT), (rect.x + 16, rect.y + 8))
    surf.blit(small.render("Tab / ?: " + ("keys" if page else "parameters") + "    any other key closes", True, DIM), (rect.right - 330, rect.y + 16))
    y = rect.y + 48
    if page:
        for p in params:
            unit, effect = PARAM_DOC[p.name]
            surf.blit(small.render(p.name, True, FG), (rect.x + 28, y))
            surf.blit(small.render(f"{unit};  {p.range_text}", True, ACCENT), (rect.x + 150, y))
            surf.blit(small.render(effect, True, DIM), (rect.x + 28, y + 18))
            y += 44
        return
    for title, rows in HELP:
        surf.blit(small.render(title, True, ACCENT), (rect.x + 16, y))
        y += 20
        for k, d in rows:
            surf.blit(small.render(k, True, FG), (rect.x + 28, y))
            surf.blit(small.render(d, True, DIM), (rect.x + 260, y))
            y += 18
        y += 4
