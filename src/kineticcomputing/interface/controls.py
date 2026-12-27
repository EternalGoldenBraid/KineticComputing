"""In-window control panel with vim-style keys (pygame, no curses): live parameters, a `:` command line, `?` help.

Focus: Tab or ` toggles whether j/k/h/l act on the panel. Arrows and Q/E always drive the sphere (they are polled, not
handled here). `:` and `?` work from either focus. While the command line or the help is open it swallows every key.
`ControlPanel.handle(pg, event)` returns True when it consumed a KEYDOWN, so the caller skips its own bindings.
"""

from dataclasses import dataclass
from typing import Callable

from . import theme as T
from .theme import ACCENT, DIM, TEXT as FG

C_OK, C_BAD = T.SAGE, T.CLAY

HELP = [
    ("Sphere", [("arrows", "x / y force"), ("W / S", "avatar: raise / lower both hands"), ("Space", "reset sphere to centre, restart trial"),
                ("R", "new cue (skips the trial in trial mode)"), ("P", "pause"), ("T", "cue trials on / off"), ("N", "skip trial")]),
    ("View", [("V", "camera backdrop on / off"), ("G", "graph view (skeleton)"),
              ("D", "dev panel on / off"), ("F / F11", "fullscreen with the clean view (canvas only); again to return"), ("[ / ]", "hold: clutch (left-fist stand-in) / brake (right-fist stand-in)"), (", . - =", "--canvas: hold to rotate / zoom the canvas"), ("H", "hide / show the HUD, legends and panel"), ("Esc", "leave fullscreen, then quit"), ("C", "recalibrate: hold the hand at rest")]),
    ("Modes", [("sphere", "global flux pushes the sphere (default; --mode sphere)"), ("plane", "pointer mode on the hex cells (--mode plane = --coarsen top)"), ("canvas", "viewport onto a large canvas: the hand pans, rotates (, .) and zooms (- =) it, fists clutch and brake (--mode canvas)"), ("start menu", "run kinetic with no flags: m cycles the mode, Space ticks up to two cameras, the source rows pick hand / pose / face")]),
    ("Panel", [("Tab or `", "focus the panel / the sphere keys"), ("j / k", "next / previous parameter"), ("h / l", "decrease / increase"), ("H / L", "coarse step")]),
    ("Command line", [(":set push_gain 8", "set a parameter by name"), (":recal :cue :pause :calibrate", "same as the keys"),
                      (":help push_gain", "what a parameter does"), (":trial start 5|stop|skip", "cue trials, logged to data/trials/"),
                      (":predict on|off|coast|both", "predicted motion (amber) and coast reference (key O)"), (":cells on|off|coast|predict|both", "shade cells by p(stop cell)"), (":wells DEPTH [W]", "lattice wells; 0 = readout only"), (":ui on|off", "hide the HUD, legends and panel, leaving only the canvas (key H; F / F11 = fullscreen, same view)"), (":mapping absolute|relative", "camera image to plane: position decides, or relative to calibration"), (":reach_box X Y SCALE|reset", "the plane box: offset and zoom (key B: calibrate by hand extremes)"), (":coarsen off|N|top|anat N|edge N", "pointer mode: one local gust per cluster of the coarsened graph (anatomical levels for the body and hand); off = global flux"), (":learn on|off|freeze|reset", "the predictor's online learning"), (":theta save|load|list NAME", "versioned parameter sets, data/theta/"), (":mode sphere|plane|canvas", "view mode: global flux, pointer mode on the cells, or the viewport onto the canvas (no argument shows the mode)"), (":source hand|pose|face", "live input source"), (":cameras 0,1  :blend 0.5", "cameras (up to two, jointly estimated) and their trust"), (":calib on|off", "calibration pane: camera poses in 3D, per-camera health and reprojection (key Y; fusion mode shown in the HUD)"), (":fusion on|off", "fused hand graph with covariance ellipses and each camera's points (key U)"), (":sync", "clap three times to align camera and microphone clocks (:sync cancel)"), (":prints on|off", "canvas mode: faint stamps of the hand skeleton in canvas coordinates, fading (rows prints_interval_s, prints_fade_s)"), (":gesture rec NAME|stop|play NAME|list|match on|off", "canvas mode: record, replay and match gestures, data/gestures/"), (":q", "quit"), ("Esc / Enter", "cancel / run"),
                      ("?", "this help (any key closes)"), ("Esc", "quit")]),
]


# Single source of truth for what each parameter means: name -> (unit, one-line effect). Read by the panel hint, `?`
# help, `:help <param>` and the docs generator (param_clips).
PARAM_DOC = {
    "push_gain": ("force per s", "how hard a gesture pushes: larger = stronger force from the same motion"),
    "inertia": ("s", "inertia of the medium: larger = slower to start and to stop, repeated swipes accumulate more"),
    "damping": ("1/s", "damping of the medium: momentum dies out in inertia / damping seconds; a steady drive moves the field at push_gain / damping"),
    "restoring_pull": ("1/s", "restoring pull toward zero: 0 = free momentum, the field may drift on; larger = it relaxes back sooner and builds up less"),
    "wave_speed": ("half-sides/s", "wave speed: how fast a push spreads through the cube as a wave; 0 = no propagation"),
    "lost_after_s": ("s", "a detection gap shorter than this is bridged (last nodes and drive held, TRACKING LOST not shown): a strobing IR camera misses about half the frames; longer gaps count as lost and the force decays"),
    "smoothing": ("1/s", "how fast the field smooths out: larger = blurrier field"),
    "rest_deadband": ("shoulder widths/s", "deadband: node speeds below this give no force, so a still body keeps the field at rest (set by calibrate)"),
    "rest_filter_hz": ("Hz", "velocity filter at rest: lower = calmer idle field but slower to follow a gesture (set by calibrate)"),
    "filter_opening": ("s", "how quickly the velocity filter opens up when the node accelerates: higher = less lag, more noise passes"),
    "mirror": ("switch", "flip left/right so the sphere moves like your reflection (recalibrates)"),
    "slots": ("count", "how many people or hands are tracked at once (each gets its own slot; all push the one shared field); changing it restarts tracking"),
    "select": ("choice", "which pose nodes count: all, a preset (hands+feet, face-min, ...) or custom; the others are dimmed in the graph and add no momentum"),
    "group": ("choice", "the node group the next row acts on (face.min, hand, foot, arm, ...)"),
    "use_group": ("switch", "add or remove the chosen group from the selection (makes it custom; the origin is then the centroid of the visible selected nodes)"),
    "mouth": ("switch", "face only: an open mouth multiplies push_gain by 1 to 3"),
    "trials": ("switch", "cue trials: a translucent target appears, steer the sphere onto it and hold; each trial is logged to data/trials/ (node positions only); the cue exerts no force"),
    "hold_time": ("s", "how long the sphere must stay within the cue radius to count as reached"),
    "cells": ("choice", "view only: shade each hexagon by the probability that the sphere stops there; coast = if you let go (sage), predict = the predictor's guess (amber inner cell); outlines mark the likeliest cell"),
    "clutch_fade_s": ("s", "left fist (or hold [): the pointer force fades to 0 over this time and the sphere coasts; opening the fist fades it back"),
    "brake_damping": ("1/s", "right fist (or hold ]): extra damping on the sphere while held, on top of the damping row"),
    "fist_on": ("curl 0 to 1", "a hand counts as a fist once its finger curl stays above this; above fist_off"),
    "fist_off": ("curl 0 to 1", "a fist is released once the curl stays below this; below fist_on"),
    "source": ("choice", "what drives the flux, switched live: hand, pose (body wrists and nodes) or face; the old input is closed and the new one opened on the chosen cameras"),
    "cameras": ("choice", "the camera or pair of cameras (RGB / IR), switched live; two cameras estimate the hand jointly (hand source only; pose and face use the first)"),
    "camera_blend": ("trust, 0 to 1", "two cameras: how far the second (IR) camera is trusted against the first (RGB). 0.5 = equal; it scales the cameras' noise, not a blend of outputs. The HUD shows each camera's share and the calibration state"),
    "canvas_deadband": ("1/s", "canvas mode: hand speed (per transform component) below this is ignored, so jitter does not creep the canvas"),
    "canvas_gamma": ("1/s", "canvas mode: damping of the glide, and the input gain with it (steady hand speed = canvas speed); lower = a flick glides further"),
    "canvas_horizon_s": ("s", "canvas mode: how far ahead the amber ghost viewport shows the glide"),
    "mapping": ("mode", "camera image to plane: absolute = where the hand is in the image is where the pointer is in the plane (default for live input); relative = from the wrist at calibration. The skeleton, pointers, force and the camera backdrop all use the same map"),
    "reach_scale": ("zoom", "absolute mapping: 1 = the whole image spans the plane box; above 1 a smaller hand motion reaches further. B sets it by holding the hand at the 4 extremes"),
    "reach_x": ("plane", "absolute mapping: plane offset of the image centre, right (mirrored view: the image moves with it)"),
    "reach_y": ("plane", "absolute mapping: plane offset of the image centre, up"),
    "coarsen": ("level", "pointer mode: off = the global flux; 0 = every node its own pointer; pose: 1 parts, 2 hands/feet, 3 limbs, 4 sides, 5 or top = one pointer (hand: 1 finger halves, 2 fingers, 3 thumb|rest, 4 one); graphs without anatomical levels merge nearest neighbours. :coarsen edge N forces nearest-neighbour matching. Each pointer is a marker with a soft disc (dev constant), tinted like the rings in the graph view"),
    "depth": ("0 to 3, 0 = off", "well depth of the cell lattice: 0 = readout only, the physics is unchanged; above 0 each cell centre attracts the sphere, so it tends to settle in a cell"),
    "w": ("0.02 to 0.3 half-sides", "well width of the lattice: small = narrow wells at the centres, large = wide, smooth basins"),
    "predict": ("choice", "view only: where the predictor expects the sphere to go (amber, ~1 s, never a force) and the coast reference (dim sage: where it stops if the wind is not driven further)"),
    "learn": ("choice", "the predictor's online learning, independent of the substrate: on = learns from the wind it observes, frozen = keeps what it knows, off = no prediction"),
    "overlay": ("switch", "view only: camera image behind the cube"),
    "fusion": ("switch", "view only (U): the fused hand as a graph with a 1-sigma ellipse per node, and each camera's own points in its colour, joined to the fused node by a line"),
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


def build_params(mapper, state: dict, recalibrate: Callable, on_view: Callable, flux=None, loop=None) -> list[Param]:
    """Parameters edited live. `mapper` is a PoseToForce (the input's pose normaliser) or None; `state` holds the viewer
    flags overlay and graph; `flux` is a controlmode.Flux."""
    P = []
    if (sw := state.get("switch")) is not None:  # live source and camera choice (hand / pose / face; one or two cameras)
        P += [Param("source", sw["source"], lambda v: sw["go"](source=v), choices=tuple(sw["sources"])),
              Param("cameras", sw["cams"], lambda v: sw["go"](cams=sw["opts"][v]), choices=sw["cam_choices"]),
              Param("camera_blend", sw["blend"], sw["set_blend"], 0.05, 0.0, 1.0, when=sw["two"])]
    if mapper is not None:
        m = mapper
        if flux is not None:
            fx = flux
            P += [Param("push_gain", lambda: fx.push_gain, lambda v: setattr(fx, "push_gain", v), 0.5, 0.0, 50.0),
                  Param("inertia", lambda: fx.inertia, lambda v: setattr(fx, "inertia", max(v, 0.05)), 0.1, 0.05, 5.0),
                  Param("damping", lambda: fx.damping, lambda v: setattr(fx, "damping", max(v, 0.05)), 0.1, 0.05, 10.0),
                  Param("restoring_pull", lambda: fx.restoring_pull, lambda v: setattr(fx, "restoring_pull", max(v, 0.0)), 0.1, 0.0, 10.0),
                  Param("wave_speed", lambda: fx.wave_speed, lambda v: setattr(fx, "wave_speed", max(v, 0.0)), 0.1, 0.0, 3.0),
                  Param("rest_deadband", lambda: fx.rest_deadband, lambda v: setattr(fx, "rest_deadband", min(max(v, 0.0), 0.8 * fx.v_full)), 0.005, 0.0, 0.3),
                  Param("rest_filter_hz", lambda: fx.node_filter.min_cutoff, lambda v: [setattr(f, "min_cutoff", max(v, 0.2)) for f in (fx.vel_filter, fx.node_filter)], 0.25, 0.2, 10.0),
                  Param("filter_opening", lambda: fx.node_filter.beta, lambda v: [setattr(f, "beta", max(v, 0.0)) for f in (fx.vel_filter, fx.node_filter)], 0.05, 0.0, 5.0),
                  Param("smoothing", lambda: fx.smoothing, lambda v: setattr(fx, "smoothing", v), 0.1, 0.0, 2.0),
                  Param("lost_after_s", lambda: fx.lost_after, lambda v: setattr(fx, "lost_after", min(max(v, 0.1), 2.0)), 0.05, 0.1, 2.0)]

        def set_mirror(v):
            m.mirror = bool(v)
            recalibrate()  # the normaliser and velocity history live in the mirrored frame

        P.append(Param("mirror", lambda: m.mirror, set_mirror))
        P.append(Param("slots", lambda: state.get("slots", 1), lambda v: on_view("slots", int(round(v))), 1, 1, 4, when=lambda: state.get("has_slots", False)))
        P.append(Param("mouth", lambda: state.get("mouth", False), lambda v: on_view("mouth", bool(v)), when=lambda: state.get("has_mouth", False)))  # mouth_open scales push_gain (face input)
    if (sel := state.get("select")) is not None:
        has = lambda: state.get("has_select", False)
        P += [Param("select", lambda: sel.name, sel.choose, choices=tuple(sel.names), when=has),
              Param("group", lambda: sel.group, lambda v: setattr(sel, "group", v), choices=sel.groups, when=has),
              Param("use_group", lambda: sel.has(sel.group), lambda v: sel.toggle(on=bool(v)), when=has)]
    if (cb := state.get("cb")) is not None and (ft := state.get("fist")) is not None:
        hs = list(ft.hands.values())  # thresholds live on the per-hand Fist objects

        def set_on(v):
            for f in hs:
                f.on = max(v, f.off + 0.05)

        def set_off(v):
            for f in hs:
                f.off = min(v, f.on - 0.05)

        P += [Param("clutch_fade_s", lambda: cb.clutch.fade, lambda v: setattr(cb.clutch, "fade", max(v, 0.0)), 0.02, 0.0, 1.0),
              Param("brake_damping", lambda: cb.gamma_brake, lambda v: setattr(cb, "gamma_brake", max(v, 0.0)), 0.5, 0.0, 20.0),
              Param("fist_on", lambda: hs[0].on, set_on, 0.05, 0.2, 1.0),
              Param("fist_off", lambda: hs[0].off, set_off, 0.05, 0.0, 0.9)]
    if (cv := state.get("cvm")) is not None:
        P += [Param("canvas_deadband", lambda: cv.deadband, lambda v: setattr(cv, "deadband", max(v, 0.0)), 0.005, 0.0, 0.3),
              Param("canvas_gamma", lambda: float(cv.state.gamma), lambda v: (setattr(cv.state, "gamma", max(v, 0.2)), setattr(cv.state, "kappa", max(v, 0.2))), 0.5, 0.2, 20.0),
              Param("canvas_horizon_s", lambda: cv.horizon, lambda v: setattr(cv, "horizon", max(v, 0.1)), 0.1, 0.1, 3.0),
              Param("prints", lambda: cv.prints.on, lambda v: setattr(cv.prints, "on", bool(v))),
              Param("prints_interval_s", lambda: cv.prints.interval, lambda v: setattr(cv.prints, "interval", max(v, 0.05)), 0.05, 0.05, 2.0),
              Param("prints_fade_s", lambda: cv.prints.fade, lambda v: setattr(cv.prints, "fade", max(v, 0.5)), 0.5, 0.5, 20.0)]
    if (cm := state.get("cmap")) is not None and mapper is not None:
        live = lambda: cm.mode == "absolute"
        P += [Param("mapping", lambda: state["mapping"], lambda v: on_view("mapping", v), choices=("absolute", "relative")),
              Param("reach_scale", lambda: cm.scale, lambda v: setattr(cm, "scale", min(max(v, 0.3), 3.0)), 0.05, 0.3, 3.0, when=live),
              Param("reach_x", lambda: cm.x, lambda v: setattr(cm, "x", min(max(v, -1.0), 1.0)), 0.05, -1.0, 1.0, when=live),
              Param("reach_y", lambda: cm.y, lambda v: setattr(cm, "y", min(max(v, -1.0), 1.0)), 0.05, -1.0, 1.0, when=live)]
    if loop is not None:
        P += [Param("trials", lambda: loop.enabled, lambda v: on_view("trials", bool(v))),
              Param("hold_time", lambda: loop.hold, lambda v: setattr(loop, "hold", max(v, 0.05)), 0.1, 0.05, 3.0)]
    if (cells := state.get("cell_obj")) is not None:
        P += [Param("cells", lambda: state["cells"], lambda v: on_view("cells", v), choices=("off", "coast", "predict", "both")),
              Param("coarsen", lambda: state["coarsen"], lambda v: on_view("coarsen", v), choices=("off", "0", "1", "2", "3", "4", "5", "top"), when=lambda: mapper is not None),
              Param("depth", lambda: cells.depth, lambda v: setattr(cells, "depth", max(v, 0.0)), 0.1, 0.0, 3.0),
              Param("w", lambda: cells.w, lambda v: setattr(cells, "w", min(max(v, 0.02), 0.3)), 0.01, 0.02, 0.3)]
    P.append(Param("predict", lambda: state.get("predict", "off"), lambda v: on_view("predict", v), choices=("off", "on", "coast", "both"), when=lambda: mapper is not None))
    P.append(Param("learn", lambda: state.get("learn", "on"), lambda v: on_view("learn", v), choices=("on", "frozen", "off"), when=lambda: mapper is not None))
    P.append(Param("overlay", lambda: state["overlay"], lambda v: on_view("overlay", bool(v))))
    if mapper is not None:
        P.append(Param("graph", lambda: state["graph"], lambda v: on_view("graph", bool(v))))
        P.append(Param("fusion", lambda: state["fusion"], lambda v: on_view("fusion", bool(v))))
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

    def draw(self, pg, surf, font, x, y, w, h=10**6):
        """Parameter list from (x, y) down to `h`; scrolls to keep the selected row visible; hint for the selected row below."""
        head = "PARAMETERS" + ("" if self.focus else "   Tab to edit")
        surf.blit(font.render(head, True, ACCENT if self.focus else DIM), (x, y))
        lh = font.get_linesize() + 2
        y += lh + 2
        shown = self.shown
        hint_h = 5 * lh + 8 if self.focus else 0
        rows = max(3, min(len(shown), (h - y - hint_h) // lh))
        cur = min(self.sel, len(shown) - 1)
        first = min(max(cur - rows + 1, 0), len(shown) - rows)
        for i in range(first, first + rows):
            p = shown[i]
            on = self.focus and i == cur
            if on:
                pg.draw.rect(surf, T.RAISED, (x - 4, y - 1, w - 8, lh))
                pg.draw.rect(surf, ACCENT, (x - 4, y - 1, 3, lh))
            surf.blit(font.render(p.name, True, ACCENT if on else FG), (x + 6, y))
            surf.blit(font.render(p.text(), True, ACCENT if on else DIM), (x + 150, y))
            y += lh
        if first + rows < len(shown):
            surf.blit(font.render(f"+ {len(shown) - first - rows} more (j/k scrolls)", True, DIM), (x + 6, y))
        if self.focus and shown:  # hint for the selected row: what it is, its unit and range, what it does
            hint, line, y = shown[cur].doc, "", y + lh + 4
            for word in hint.split():
                if line and font.size(line + " " + word)[0] > w - 12:
                    surf.blit(font.render(line, True, T.DIM), (x, y))
                    line, y = word, y + lh
                else:
                    line = (line + " " + word).strip()
            surf.blit(font.render(line, True, T.DIM), (x, y))
            y += lh
        return y

    def draw_cmdline(self, pg, surf, font, x, y):
        if self.cmd is not None:
            surf.blit(font.render(":" + self.cmd + "_", True, ACCENT), (x, y))


def draw_help(pg, surf, fonts, rect, params=(), page=0):
    """Keys page or parameter page: bone names, dim descriptions on a measured grid, quiet section labels."""
    big, small = fonts
    box = pg.Surface(rect.size, pg.SRCALPHA)
    box.fill((*T.BG, 255))
    surf.blit(box, rect.topleft)
    pg.draw.rect(surf, T.BARK, rect, 1)
    surf.blit(big.render("Parameters" if page else "Keys", True, T.TEXT), (rect.x + 24, rect.y + 14))
    foot = "Tab or ?  " + ("keys" if page else "parameters") + "      any other key closes"
    surf.blit(small.render(foot, True, T.DIM), (rect.x + 24, rect.bottom - small.get_linesize() - 12))
    lh = small.get_linesize() + 1
    y = rect.y + 18 + big.get_linesize() + 8
    inner = rect.width - 48
    if page:
        for p in params:
            unit, effect = PARAM_DOC[p.name]
            surf.blit(small.render(p.name, True, T.TEXT), (rect.x + 24, y))
            surf.blit(small.render(T.fit(small, f"{unit};  {p.range_text}", inner - 150), True, T.ACCENT), (rect.x + 24 + 150, y))
            surf.blit(small.render(T.fit(small, effect, inner), True, T.DIM), (rect.x + 24, y + lh))
            y += 2 * lh + 4
        return
    half = (len(HELP) + 1) // 2
    colw = (inner - 24) // 2
    for c, sections in enumerate((HELP[:half], HELP[half:])):
        x, yy = rect.x + 24 + c * (colw + 24), y
        kw = max(small.size(k)[0] for _, rows in sections for k, _ in rows) + 20
        for title, rows in sections:
            surf.blit(small.render(title.upper(), True, T.DIM), (x, yy))
            pg.draw.line(surf, T.BARK, (x + small.size(title.upper())[0] + 12, yy + lh // 2), (x + colw, yy + lh // 2), 1)
            yy += lh + 2
            for k, d in rows:
                surf.blit(small.render(k, True, T.TEXT), (x + 10, yy))
                surf.blit(small.render(T.fit(small, d, colw - kw - 10), True, T.DIM), (x + 10 + kw, yy))
                yy += lh
            yy += 6
