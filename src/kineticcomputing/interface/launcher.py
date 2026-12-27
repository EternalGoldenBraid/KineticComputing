"""One short command for a sensible Kinetic session: presets, a start menu, and remembered panel values.

Presets set argparse defaults, so any explicit flag still wins. The last-used flux values (push_gain, smoothing, inertia, ...) and mirror
are stored in a gitignored JSON file and reloaded on the next run, unless the matching flag is given explicitly.
"""

import json
from pathlib import Path

import numpy as np

from . import cameras as cams_mod
from . import theme as T

SETTINGS = Path("data/kinetic_settings.json")
OLD_SETTINGS = Path("data/sandbox_settings.json")  # read once if the new file does not exist yet
SAVED = ("push_gain", "smoothing", "mirror", "selection", "rest_deadband", "rest_filter_hz", "filter_opening", "inertia", "damping", "restoring_pull", "wave_speed")

PRESETS = {
    "hand": ({"hand_live": True, "overlay": True, "graph": True},
             "one hand on the webcam, overlay + graph, flux"),
    "pose": ({"pose_live": True, "overlay": True, "graph": True},
             "upper body on the webcam, overlay + graph, flux"),
    "face": ({"face_live": True, "overlay": True, "graph": True},
             "your face on the webcam: head motion and expression drive the flux"),
    "avatar": ({"pose_avatar": True, "graph": True, "overlay": True},
               "virtual body, W/S lift both hands, flux"),
    "people": ({"people_demo": True, "graph": True, "overlay": True},
               "two virtual bodies, the second enters and leaves (multi-person)"),
    "replay": ({"pose_replay": "scripted"}, "the built-in scripted motion, flux"),
    "hands+feet": ({"pose_live": True, "overlay": True, "graph": True, "select": "hands+feet"},
                   "webcam body, only hands and feet count"),
    "face-min": ({"pose_live": True, "overlay": True, "graph": True, "select": "face-min"},
                 "webcam body, only the 5 coarse face nodes count (head motion)"),
    "foot": ({"pose_live": True, "overlay": True, "graph": True, "select": "foot"},
             "webcam body, only the left foot counts (needs the foot in view)"),
}

MODES = {"sphere": ([], "the flux pushes the sphere"),
         "plane": (["--coarsen", "top"], "the hand points at hex cells"),
         "canvas": (["--canvas"], "hand pans, rotates, zooms a canvas")}

GROUPS = ("Source (camera)", ("hand", "pose", "face")), ("No camera", ("avatar", "people", "replay")), ("Subgraphs (camera)", ("hands+feet", "face-min", "foot"))


def load(path: Path = SETTINGS) -> dict:
    if path == SETTINGS and not path.exists():
        path = OLD_SETTINGS
    try:
        d = json.loads(path.read_text())
    except (OSError, ValueError):
        return {}
    return {k: d[k] for k in SAVED if k in d}


def save(values: dict, path: Path = SETTINGS) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({k: values[k] for k in SAVED if k in values}, indent=1))


def apply_saved(saved: dict, mapper, flux, explicit=()) -> None:
    """Reload remembered values; names in `explicit` (flags the user typed) are left alone. Unknown or old keys are ignored."""
    if mapper is not None and "mirror" in saved and "mirror" not in explicit:
        mapper.mirror = bool(saved["mirror"])
    for k in ("push_gain", "smoothing"):
        if isinstance(saved.get(k), (int, float)):
            setattr(flux, k, float(saved[k]))
    for k, lo, hi in (("rest_deadband", 0.0, 0.3), ("rest_filter_hz", 0.2, 10.0), ("filter_opening", 0.0, 5.0)):
        v = saved.get(k)
        if isinstance(v, (int, float)) and lo <= v <= hi:
            if k == "rest_deadband":
                flux.rest_deadband = float(v)
            else:
                name = "min_cutoff" if k == "rest_filter_hz" else "beta"
                setattr(flux.vel_filter, name, float(v))
                setattr(flux.node_filter, name, float(v))
    for k, lo, hi in (("inertia", 0.05, 5.0), ("damping", 0.05, 10.0), ("restoring_pull", 0.0, 10.0), ("wave_speed", 0.0, 3.0)):
        v = saved.get(k)
        if isinstance(v, (int, float)) and lo <= v <= hi:
            setattr(flux, k, float(v))


def collect(mapper, flux) -> dict:
    d = {k: getattr(flux, k) for k in ("push_gain", "smoothing", "rest_deadband", "inertia", "damping", "restoring_pull", "wave_speed")}
    d.update(rest_filter_hz=flux.node_filter.min_cutoff, filter_opening=flux.node_filter.beta)
    if mapper is not None:
        d["mirror"] = mapper.mirror
    return d


class Menu:
    """Start menu state: j/k select, h/l change the camera, Enter starts. Pure, so tests need no window."""

    def __init__(self, cams=None, preview=None):
        self.names, self.sel, self.done, self.quit = list(PRESETS), 0, False, False
        self.mode, self.picked, self.tui = "sphere", [], False  # picked: device indices ticked with Space (at most two); empty = the highlighted one
        self.cams = cams_mod.list_devices() if cams is None else list(cams)
        self.pos = 0
        self.preview = preview or cams_mod.Preview()
        self.calibration, self.want_calib = None, False  # saved calibration file for the launch; C asks the loop to open the camera screen
        self._thumb, self._bar = None, None

    @property
    def camera(self) -> int:
        return self.cams[self.pos].index if self.cams else 0

    @property
    def camera_spec(self) -> str:
        return ",".join(str(i) for i in (self.picked or [self.camera]))

    def argv(self) -> list[str]:
        """The command line this menu stands for: preset, camera(s), view mode."""
        return ["--preset", self.choice, "--camera", self.camera_spec, *MODES[self.mode][0], *(["--tui"] if self.tui else []), *(["--calibration", self.calibration] if self.calibration else [])]

    def calibrate(self, select) -> None:
        """Runs `select(devices) -> chosen device indices` (the camera screen); the choice replaces the ticked cameras, and the newest saved calibration
        written during the visit (data/calibration/) becomes the one passed to the launch."""
        from .calibview import CAL_DIR

        before = {f: f.stat().st_mtime for f in Path(CAL_DIR).glob("*.json")}
        chosen = select(self.cams)
        if chosen:
            self.picked = [int(i) for i in chosen][:2]
        new = [f for f in Path(CAL_DIR).glob("*.json") if before.get(f) != f.stat().st_mtime]
        if new:
            self.calibration = str(max(new, key=lambda f: f.stat().st_mtime))
        self.want_calib = False

    @property
    def uses_camera(self) -> bool:
        return "live" in next(iter(PRESETS[self.choice][0]))

    def key(self, pg, e) -> None:
        if e.type != pg.KEYDOWN:
            return
        ch = getattr(e, "unicode", "")
        if e.key in (pg.K_j, pg.K_DOWN) or ch == "j":
            self.sel = (self.sel + 1) % len(self.names)
        elif e.key in (pg.K_k, pg.K_UP) or ch == "k":
            self.sel = (self.sel - 1) % len(self.names)
        elif e.key in (pg.K_l, pg.K_h, pg.K_RIGHT, pg.K_LEFT) or ch in ("h", "l"):
            if self.cams:
                step = 1 if e.key in (pg.K_l, pg.K_RIGHT) or ch == "l" else -1
                self.pos = (self.pos + step) % len(self.cams)
        elif e.key == pg.K_m or ch == "m":
            names = list(MODES)
            self.mode = names[(names.index(self.mode) + 1) % len(names)]
        elif e.key == pg.K_c or ch == "c":
            self.want_calib = bool(self.cams)
        elif e.key == pg.K_t or ch == "t":
            self.tui = not self.tui
        elif e.key == pg.K_SPACE and self.cams:
            i = self.camera
            self.picked = [x for x in self.picked if x != i] if i in self.picked else (self.picked + [i])[-2:]
        elif e.key in (pg.K_RETURN, pg.K_KP_ENTER):
            self.done = True
        elif e.key in (pg.K_ESCAPE, pg.K_q):
            self.quit = True

    @property
    def choice(self) -> str:
        return self.names[self.sel]

    def draw(self, pg, surf, fonts, dt: float = 1 / 30) -> None:
        big, font = fonts
        W, H = surf.get_size()
        x0, xn, xd = 48, 64, 200  # bar, name and description columns
        surf.fill(T.BG)
        surf.blit(big.render("KINETIC", True, T.TEXT), (x0, 30))
        surf.blit(font.render("movement as a force field", True, T.DIM), (x0 + 150, 44))
        y, row_y = 96, {}
        for title, names in GROUPS:
            surf.blit(font.render(title.upper(), True, T.DIM), (x0, y))
            pg.draw.line(surf, T.BARK, (x0 + font.size(title.upper())[0] + 14, y + 10), (W - x0, y + 10), 1)
            y += 28
            for n in names:
                row_y[n] = y
                y += 28
            y += 8
        if self._bar is None:
            self._bar = float(row_y[self.choice])
        self._bar += (row_y[self.choice] - self._bar) * (1 - np.exp(-16 * dt))  # the highlight glides, it does not jump
        pg.draw.rect(surf, T.RAISED, (x0 - 4, int(self._bar) - 3, W - 2 * x0 + 8, 26), border_radius=3)
        pg.draw.rect(surf, T.ACCENT, (x0 - 4, int(self._bar) - 3, 4, 26))
        for n, ry in row_y.items():
            on = n == self.choice
            surf.blit(font.render(n, True, T.ACCENT if on else T.TEXT), (xn, ry))
            surf.blit(font.render(T.fit(font, PRESETS[n][1], W - xd - x0), True, T.TEXT if on else T.DIM), (xd, ry))
        self.preview.show(self.cams[self.pos] if self.cams and self.uses_camera else None)
        surf.blit(font.render("MODE  (m)", True, T.DIM), (x0, y))
        mx = x0 + 120
        for name in MODES:
            on = name == self.mode
            surf.blit(font.render(name, True, T.ACCENT if on else T.DIM), (mx, y))
            if on:
                pg.draw.line(surf, T.ACCENT, (mx, y + 22), (mx + font.size(name)[0], y + 22), 2)
            mx += font.size(name)[0] + 28
        surf.blit(font.render(T.fit(font, MODES[self.mode][1], W - mx - x0), True, T.TEXT), (mx + 8, y))
        cy = y + 34
        head = "CAMERA" + ("  (h / l move, Space ticks up to two)" if self.uses_camera else "  (not used by this preset)")
        surf.blit(font.render(head, True, T.DIM), (x0, cy))
        pg.draw.line(surf, T.BARK, (x0 + font.size(head)[0] + 14, cy + 10), (W - x0, cy + 10), 1)
        box = pg.Rect(W - x0 - 292, cy + 26, 292, 136)
        rows = max(1, min(5, (box.bottom - cy - 26) // 26))
        first = min(max(self.pos - rows + 1, 0), max(len(self.cams) - rows, 0))
        for i, d in enumerate(self.cams[first:first + rows], first):
            on = i == self.pos
            ry = cy + 30 + 26 * (i - first)
            if on:
                pg.draw.rect(surf, T.ACCENT, (x0 - 4, ry - 2, 3, 22))
            tick = "[x] " if d.index in self.picked else "[ ] "
            surf.blit(font.render(T.fit(font, tick + d.label, box.x - xn - 24), True, T.TEXT if on else T.DIM), (xn, ry))
        if not self.cams:
            surf.blit(font.render("no capture device found", True, T.CLAY), (xn, cy + 30))
        self._draw_preview(pg, surf, font, box)
        surf.blit(font.render(T.fit(font, "j k  source   m  mode   t  panel " + ("on" if self.tui else "off") + "   h l  camera   Space  tick   c  calibrate   Enter  start   Esc  quit    flags still override", W - 2 * x0), True, T.DIM), (x0, H - 36))

    def _draw_preview(self, pg, surf, font, box) -> None:
        pg.draw.rect(surf, T.PANEL, box)
        pg.draw.rect(surf, T.BARK, box, 1)
        rgb = self.preview.frame()
        if rgb is not None:  # screen only, never saved
            small = pg.transform.smoothscale(pg.surfarray.make_surface(np.ascontiguousarray(rgb.swapaxes(0, 1))), box.size)
            self._thumb = small
        if self._thumb is not None and self.preview.index is not None:
            surf.blit(self._thumb, box)
        else:
            self._thumb = None
            msg = self.preview.error or ("preview: highlight a camera preset" if not self.uses_camera else "no frame")
            surf.blit(font.render(msg, True, T.DIM), (box.x + 10, box.y + 10))


def run_calibration(cams) -> list[int]:
    """The camera selection and calibration screen (calibview) over the detected cameras; returns the chosen indices."""
    from .calibview import CairnCalibrator, LiveFeed, run_camera_select

    from .sources import Cam

    cams = [Cam(d.index, d.name, d.grey) for d in cams]  # calibview works on objects with a .tag
    cal = CairnCalibrator(cams)
    feed = LiveFeed(cal)
    try:
        return run_camera_select(cams, cal, feed.on_toggle, feed.pump)
    finally:
        feed.close()


def start_menu():
    """Show the menu in a window; returns (preset name, camera) or None on quit."""
    import pygame as pg

    pg.init()
    from .display import Display

    disp = Display(pg, (960, 720), fixed=(960, 720))
    surf = disp.canvas
    fonts = (pg.font.SysFont("dejavusans", 30, bold=True), pg.font.SysFont("dejavusans", 18))
    menu, clock = Menu(), pg.time.Clock()
    while not (menu.done or menu.quit):
        for e in pg.event.get():
            if e.type == pg.QUIT:
                menu.quit = True
            disp.handle(e)
            menu.key(pg, e)
        if menu.want_calib:  # the camera screen owns the cameras and its own window: close ours, then come back
            menu.preview.close()
            pg.quit()
            menu.calibrate(run_calibration)
            menu.preview = cams_mod.Preview()
            pg.init()
            disp = Display(pg, (960, 720), fixed=(960, 720))
            surf = disp.canvas
            fonts = (pg.font.SysFont("dejavusans", 30, bold=True), pg.font.SysFont("dejavusans", 18))
            continue
        menu.draw(pg, surf, fonts)
        disp.present()
        clock.tick(30)
    menu.preview.close()
    pg.quit()
    return None if menu.quit else menu.argv()
