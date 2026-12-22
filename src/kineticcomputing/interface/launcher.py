"""One short command for a sensible sandbox session: presets, a start menu, and remembered panel values.

Presets set argparse defaults, so any explicit flag still wins. The last-used gain, dead, full, mode, k and mirror
are stored in a gitignored JSON file and reloaded on the next run, unless the matching flag is given explicitly.
"""

import glob
import json
from pathlib import Path

SETTINGS = Path("data/sandbox_settings.json")
SAVED = ("gain", "dead", "full", "mode", "k", "mirror")

PRESETS = {
    "hand": ({"hand_live": True, "overlay": True, "graph": True, "control": "attract"},
             "one hand on the webcam, overlay + graph, attract (hand places a target)"),
    "pose": ({"pose_live": True, "overlay": True, "graph": True},
             "upper body on the webcam, overlay + graph, push"),
    "avatar": ({"pose_avatar": True, "control": "attract"},
               "no camera: arrow keys move a virtual wrist through the real mapper, attract"),
    "replay": ({"pose_replay": "scripted"}, "no camera: the built-in scripted motion, push"),
}


def cameras() -> list[int]:
    return sorted(int(p[len("/dev/video"):]) for p in glob.glob("/dev/video*") if p[len("/dev/video"):].isdigit())


def load(path: Path = SETTINGS) -> dict:
    try:
        d = json.loads(path.read_text())
    except (OSError, ValueError):
        return {}
    return {k: d[k] for k in SAVED if k in d}


def save(values: dict, path: Path = SETTINGS) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({k: values[k] for k in SAVED if k in values}, indent=1))


def apply_saved(saved: dict, mapper, ctrl, explicit=()) -> None:
    """Reload remembered values; names in `explicit` (flags the user typed) are left alone."""
    if mapper is not None:
        for k in ("gain", "dead", "full", "mirror"):
            if k in saved and k not in explicit:
                setattr(mapper, k, saved[k])
    for k in ("mode", "k"):
        if k in saved and k not in explicit and (k != "mode" or saved[k] in ("push", "attract", "repel")):
            setattr(ctrl, k, saved[k])


def collect(mapper, ctrl) -> dict:
    d = {"mode": ctrl.mode, "k": ctrl.k}
    if mapper is not None:
        d.update({k: getattr(mapper, k) for k in ("gain", "dead", "full", "mirror")})
    return d


class Menu:
    """Start menu state: j/k select, h/l change the camera, Enter starts. Pure, so tests need no window."""

    def __init__(self, cams=None):
        self.names, self.sel, self.done, self.quit = list(PRESETS), 0, False, False
        self.cams = cameras() if cams is None else list(cams)
        self.camera = self.cams[0] if self.cams else 0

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
                self.camera = self.cams[(self.cams.index(self.camera) + step) % len(self.cams)]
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
        surf.blit(big.render("KINETIC SANDBOX", True, (255, 210, 70)), (40, 30))
        surf.blit(font.render("j / k select    Enter start    h / l camera    Esc quit", True, (140, 150, 165)), (40, 78))
        for i, n in enumerate(self.names):
            y, on = 130 + i * 62, i == self.sel
            if on:
                pg.draw.rect(surf, (36, 44, 60), (30, y - 6, 900, 54), border_radius=6)
            surf.blit(big.render(("> " if on else "  ") + n, True, (255, 210, 70) if on else (200, 205, 215)), (40, y))
            surf.blit(font.render(PRESETS[n][1], True, (160, 170, 185)), (230, y + 8))
        cam = f"camera device {self.camera}" if self.cams else "no camera device found (/dev/video*)"
        surf.blit(font.render(cam + "   (used by hand and pose)", True, (110, 210, 150) if self.cams else (230, 120, 100)), (40, 420))
        surf.blit(font.render("Any flag you type still overrides a preset; panel values are remembered between runs.", True, (120, 130, 145)), (40, 660))


def start_menu():
    """Show the menu in a window; returns (preset name, camera) or None on quit."""
    import pygame as pg

    pg.init()
    surf = pg.display.set_mode((960, 720))
    pg.display.set_caption("kinetic sandbox")
    fonts = (pg.font.SysFont("dejavusans", 30, bold=True), pg.font.SysFont("dejavusans", 18))
    menu, clock = Menu(), pg.time.Clock()
    while not (menu.done or menu.quit):
        for e in pg.event.get():
            if e.type == pg.QUIT:
                menu.quit = True
            menu.key(pg, e)
        menu.draw(pg, surf, fonts)
        pg.display.flip()
        clock.tick(30)
    pg.quit()
    return None if menu.quit else (menu.choice, menu.camera)
