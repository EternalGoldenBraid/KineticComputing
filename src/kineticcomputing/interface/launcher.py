"""One short command for a sensible Kinetic session: presets, a start menu, and remembered panel values.

Presets set argparse defaults, so any explicit flag still wins. The last-used flux values (kappa, tau_s, sigma, diffuse, substrate) and mirror
are stored in a gitignored JSON file and reloaded on the next run, unless the matching flag is given explicitly.
"""

import json
from pathlib import Path

import numpy as np

from . import cameras as cams_mod
from . import theme as T

SETTINGS = Path("data/kinetic_settings.json")
OLD_SETTINGS = Path("data/sandbox_settings.json")  # read once if the new file does not exist yet
SAVED = ("kappa", "tau_s", "sigma", "diffuse", "substrate", "mirror", "selection", "v_dead", "min_cutoff", "beta", "dynamics", "rho", "gamma_s", "k_s", "c")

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

GROUPS = ("Camera", ("hand", "pose", "face")), ("No camera", ("avatar", "people", "replay")), ("Subgraphs (camera)", ("hands+feet", "face-min", "foot"))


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
    for k in ("kappa", "tau_s", "sigma", "diffuse"):
        if isinstance(saved.get(k), (int, float)):
            setattr(flux, k, float(saved[k]))
    for k, lo, hi in (("v_dead", 0.0, 0.3), ("min_cutoff", 0.2, 10.0), ("beta", 0.0, 5.0)):
        v = saved.get(k)
        if isinstance(v, (int, float)) and lo <= v <= hi:
            if k == "v_dead":
                flux.v_dead = float(v)
            else:
                setattr(flux.vel_filter, k, float(v))
                setattr(flux.node_filter, k, float(v))
    if saved.get("dynamics") in ("first", "second"):
        flux.dynamics = saved["dynamics"]
    for k, lo, hi in (("rho", 0.0, 5.0), ("gamma_s", 0.05, 10.0), ("k_s", 0.0, 10.0), ("c", 0.0, 3.0)):
        v = saved.get(k)
        if isinstance(v, (int, float)) and lo <= v <= hi:
            setattr(flux, k, float(v))
    if saved.get("substrate") in ("uniform", "spatial"):
        flux.substrate = saved["substrate"]


def collect(mapper, flux) -> dict:
    d = {k: getattr(flux, k) for k in ("kappa", "tau_s", "sigma", "diffuse", "substrate", "v_dead", "dynamics", "rho", "gamma_s", "k_s", "c")}
    d.update(min_cutoff=flux.node_filter.min_cutoff, beta=flux.node_filter.beta)
    if mapper is not None:
        d["mirror"] = mapper.mirror
    return d


class Menu:
    """Start menu state: j/k select, h/l change the camera, Enter starts. Pure, so tests need no window."""

    def __init__(self, cams=None, preview=None):
        self.names, self.sel, self.done, self.quit = list(PRESETS), 0, False, False
        self.cams = cams_mod.list_devices() if cams is None else list(cams)
        self.pos = 0
        self.preview = preview or cams_mod.Preview()
        self._thumb, self._bar = None, None

    @property
    def camera(self) -> int:
        return self.cams[self.pos].index if self.cams else 0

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
        cy = y + 12
        head = "CAMERA" + ("  (h / l)" if self.uses_camera else "  (not used by this preset)")
        surf.blit(font.render(head, True, T.DIM), (x0, cy))
        pg.draw.line(surf, T.BARK, (x0 + font.size(head)[0] + 14, cy + 10), (W - x0, cy + 10), 1)
        box = pg.Rect(W - x0 - 292, cy + 26, 292, 164)
        rows = max(1, min(5, (box.bottom - cy - 26) // 26))
        first = min(max(self.pos - rows + 1, 0), max(len(self.cams) - rows, 0))
        for i, d in enumerate(self.cams[first:first + rows], first):
            on = i == self.pos
            ry = cy + 30 + 26 * (i - first)
            if on:
                pg.draw.rect(surf, T.ACCENT, (x0 - 4, ry - 2, 3, 22))
            surf.blit(font.render(T.fit(font, d.label, box.x - xn - 24), True, T.TEXT if on else T.DIM), (xn, ry))
        if not self.cams:
            surf.blit(font.render("no capture device found", True, T.CLAY), (xn, cy + 30))
        self._draw_preview(pg, surf, font, box)
        surf.blit(font.render(T.fit(font, "j k  move     Enter  start     h l  camera     Esc  quit      flags still override a preset", W - 2 * x0), True, T.DIM), (x0, H - 36))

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
        menu.draw(pg, surf, fonts)
        disp.present()
        clock.tick(30)
    menu.preview.close()
    pg.quit()
    return None if menu.quit else (menu.choice, menu.camera)
