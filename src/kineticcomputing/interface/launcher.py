"""One short command for a sensible Kinetic session: presets, a start menu, and remembered panel values.

Presets set argparse defaults, so any explicit flag still wins. The last-used flux values (kappa, tau_s, sigma, diffuse, substrate) and mirror
are stored in a gitignored JSON file and reloaded on the next run, unless the matching flag is given explicitly.
"""

import json
from pathlib import Path

import numpy as np

from . import cameras as cams_mod

SETTINGS = Path("data/kinetic_settings.json")
OLD_SETTINGS = Path("data/sandbox_settings.json")  # read once if the new file does not exist yet
SAVED = ("kappa", "tau_s", "sigma", "diffuse", "substrate", "mirror", "selection", "v_dead", "min_cutoff", "beta")

PRESETS = {
    "hand": ({"hand_live": True, "overlay": True, "graph": True},
             "one hand on the webcam, overlay + graph, flux"),
    "pose": ({"pose_live": True, "overlay": True, "graph": True},
             "upper body on the webcam, overlay + graph, flux"),
    "face": ({"face_live": True, "overlay": True, "graph": True},
             "your face on the webcam: head motion and expression drive the flux"),
    "avatar": ({"pose_avatar": True, "graph": True, "overlay": True},
               "no camera: virtual body, W/S lift both hands, flux"),
    "people": ({"people_demo": True, "graph": True, "overlay": True},
               "no camera: two virtual bodies, the second enters and leaves (multi-person)"),
    "hands+feet": ({"pose_live": True, "overlay": True, "graph": True, "select": "hands+feet"},
                   "body on the webcam, only hands and feet count (WP7.16)"),
    "face-min": ({"pose_live": True, "overlay": True, "graph": True, "select": "face-min"},
                 "body on the webcam, only the 5 coarse face nodes count (head motion)"),
    "foot": ({"pose_live": True, "overlay": True, "graph": True, "select": "foot"},
             "body on the webcam, only the left foot counts (needs the foot in view)"),
    "replay": ({"pose_replay": "scripted"}, "no camera: the built-in scripted motion, flux"),
}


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
    if saved.get("substrate") in ("uniform", "spatial"):
        flux.substrate = saved["substrate"]


def collect(mapper, flux) -> dict:
    d = {k: getattr(flux, k) for k in ("kappa", "tau_s", "sigma", "diffuse", "substrate", "v_dead")}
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
        self._thumb = None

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

    def draw(self, pg, surf, fonts) -> None:
        big, font = fonts
        surf.fill((14, 16, 22))
        surf.blit(big.render("KINETIC", True, (255, 210, 70)), (40, 30))
        surf.blit(font.render("j / k select    Enter start    h / l camera    Esc quit", True, (140, 150, 165)), (40, 78))
        for i, n in enumerate(self.names):
            y, on = 116 + i * 34, i == self.sel
            if on:
                pg.draw.rect(surf, (36, 44, 60), (30, y - 4, 900, 32), border_radius=6)
            surf.blit(font.render(("> " if on else "  ") + n, True, (255, 210, 70) if on else (200, 205, 215)), (40, y))
            surf.blit(font.render(PRESETS[n][1], True, (160, 170, 185)), (200, y))
        self.preview.show(self.cams[self.pos] if self.cams and self.uses_camera else None)
        title = "camera (h / l)" if self.uses_camera else "camera (not used by this preset)"
        surf.blit(font.render(title, True, (140, 150, 165)), (40, 440))
        for i, d in enumerate(self.cams):
            on = i == self.pos
            surf.blit(font.render(("> " if on else "  ") + d.label, True, (110, 210, 150) if on else (150, 160, 175)), (40, 468 + 28 * i))
        if not self.cams:
            surf.blit(font.render("no capture device found", True, (230, 120, 100)), (40, 468))
        self._draw_preview(pg, surf, font)
        surf.blit(font.render("Any flag you type still overrides a preset; panel values are remembered between runs.", True, (120, 130, 145)), (40, 660))


    def _draw_preview(self, pg, surf, font) -> None:
        box = pg.Rect(620, 440, 300, 225)
        pg.draw.rect(surf, (24, 28, 36), box)
        pg.draw.rect(surf, (60, 68, 84), box, 1)
        rgb = self.preview.frame()
        if rgb is not None:  # screen only, never saved
            small = pg.transform.smoothscale(pg.surfarray.make_surface(np.ascontiguousarray(rgb.swapaxes(0, 1))), box.size)
            self._thumb = small
        if self._thumb is not None and self.preview.index is not None:
            surf.blit(self._thumb, box)
        else:
            self._thumb = None
            msg = self.preview.error or ("preview: highlight a camera preset" if not self.uses_camera else "no frame")
            surf.blit(font.render(msg, True, (120, 130, 145)), (box.x + 10, box.y + 10))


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
