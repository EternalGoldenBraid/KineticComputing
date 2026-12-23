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
    ("Command line", [(":set kappa 8", "set a parameter by name"), (":recal :reset :cue :pause", "same as the keys"),
                      (":mode", "show the input mode"), (":q", "quit"), ("Esc / Enter", "cancel / run"),
                      ("?", "this help (any key closes)"), ("Esc", "quit")]),
]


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

    def text(self) -> str:
        v = self.get()
        return str(v) if self.choices else ("on" if v else "off") if self.is_bool else f"{v:.2f}"

    def adjust(self, direction: int, coarse: bool = False):
        if self.choices:
            self.set(self.choices[(self.choices.index(self.get()) + direction) % len(self.choices)])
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
                  Param("sigma", lambda: fx.sigma, lambda v: setattr(fx, "sigma", max(v, 0.05)), 0.05, 0.05, 1.0, when=spatial),
                  Param("diffuse", lambda: fx.diffuse, lambda v: setattr(fx, "diffuse", v), 0.1, 0.0, 2.0, when=spatial),
                  Param("slice", lambda: fx.slice, lambda v: setattr(fx, "slice", v), choices=("x", "y", "z"), when=spatial)]

        def set_mirror(v):
            m.mirror = bool(v)
            recalibrate()  # the normaliser and velocity history live in the mirrored frame

        P.append(Param("mirror", lambda: m.mirror, set_mirror))
        P.append(Param("mouth", lambda: state.get("mouth", False), lambda v: on_view("mouth", bool(v)), when=lambda: state.get("has_mouth", False)))  # mouth_open scales kappa (face input)
    P.append(Param("overlay", lambda: state["overlay"], lambda v: on_view("overlay", bool(v))))
    if mapper is not None:
        P.append(Param("graph", lambda: state["graph"], lambda v: on_view("graph", bool(v))))
    return P


class ControlPanel:
    def __init__(self, params: list[Param], actions: dict[str, Callable[[list[str]], str]]):
        self.params, self.actions = params, actions
        self.focus, self.sel, self.cmd, self.help, self.msg = False, 0, None, False, ""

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
            self.help = False
            return True
        if ch == ":":
            self.cmd = ""
            return True
        if ch == "?":
            self.help = True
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
            self.help = True
            return ""
        if verb in self.actions:
            return self.actions[verb](rest)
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
        return y

    def draw_cmdline(self, pg, surf, font, x, y):
        if self.cmd is not None:
            surf.blit(font.render(":" + self.cmd + "_", True, ACCENT), (x, y))


def draw_help(pg, surf, fonts, rect):
    big, small = fonts
    box = pg.Surface(rect.size, pg.SRCALPHA)
    box.fill((10, 12, 15, 255))
    surf.blit(box, rect.topleft)
    pg.draw.rect(surf, ACCENT, rect, 2)
    surf.blit(big.render("KEYS", True, ACCENT), (rect.x + 16, rect.y + 8))
    y = rect.y + 48
    for title, rows in HELP:
        surf.blit(small.render(title, True, ACCENT), (rect.x + 16, y))
        y += 20
        for k, d in rows:
            surf.blit(small.render(k, True, FG), (rect.x + 28, y))
            surf.blit(small.render(d, True, DIM), (rect.x + 260, y))
            y += 18
        y += 4
