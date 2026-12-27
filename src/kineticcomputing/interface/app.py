"""Kinetic: a massive sphere in a cube, steered by your body through the flux field.

Run (window):    uv run kinetic   (or: python -m kineticcomputing.interface.app)
Run (headless):  uv run python -m kineticcomputing.interface.app --headless --out data/kinetic
Keys: arrows = x/y force, Space = reset sphere to the centre and restart the trial,
R = new target, P = pause, C = recalibrate, D = dev panel, V = camera backdrop, G = graph view, Tab = panel focus (j/k h/l),
: = command line, ? = help, Esc = quit.
Inputs: synthetic, keyboard, pose replay, avatar (--pose-avatar, optional --avatar-script), live webcam (--pose-live, --hand-live, --face-live).
"""

import argparse
import json
import math
import os
import re
import time
from pathlib import Path

import numpy as np

from .fluxview import draw_slice
from . import gust as GU
from .planeview import PlaneCamera, draw_cells, draw_pointer, legend as cell_legend
from .physics import Field, Sphere, Trial, UniformField, WellField

from . import theme as T
from .profile import Profiler
from .fist import ClutchBrake, FistState, FistTracker
from . import gesturepanel
from .handdiag import HandDiag
from .canvasview import draw_canvas, reset_fonts
from .viewmap import MODES, CameraMap, ReachCal, backdrop as map_backdrop, synthetic_frame
from .theme import BG, DIM, TEXT as FG

C_SPHERE, C_TARGET, C_FORCE, C_TRAIL, C_FIELD = T.MIST, T.BERRY, T.GOLD, T.SAGE, T.LILAC
GAIN = 6.0  # force magnitude for full key deflection


GESTURE_KEYS = {120: "rec", 122: "play", 109: "match", 108: "next"}  # x z m l, canvas mode
CANVAS_KEYS = {44: "rot+", 46: "rot-", 45: "zoom-", 61: "zoom+"}  # , . - = (pygame keycodes are the ASCII codes)

def backdrop_surface(pg, img_bgr, size, mirror=False, dim=0.55):
    """Camera image as a dimmed pygame surface scaled to the window."""
    import cv2
    cv2.setNumThreads(1)  # OpenCV's pool spin-waits across cores for ~1 ms of work

    img = cv2.resize(img_bgr, size)
    if mirror:
        img = img[:, ::-1]
    rgb = (img[:, :, ::-1] * dim).astype(np.uint8)
    return pg.image.frombuffer(np.ascontiguousarray(rgb).tobytes(), size, "RGB")


class KeyboardInput:
    def __init__(self, pygame):
        self.pg = pygame

    def sample(self, sphere, trial, t):
        k = self.pg.key.get_pressed()
        pg = self.pg
        return GAIN * np.array([k[pg.K_RIGHT] - k[pg.K_LEFT], k[pg.K_UP] - k[pg.K_DOWN], 0.0], float)


class SyntheticInput:
    """Autopilot for tests and headless demos: PD control toward the target. Not a human."""

    def __init__(self, kp=8.0, kd=4.0):
        self.kp, self.kd = kp, kd

    def sample(self, sphere, trial, t):
        f = self.kp * (trial.target - sphere.r) - self.kd * sphere.v
        n = np.linalg.norm(f)
        return f if n <= GAIN else f * GAIN / n


def new_trial(rng, sphere, cells):
    """A free-running cue: the centre of a random cell away from the sphere; reached when the sphere is inside that cell."""
    while True:
        tgt = cells.lat.centres[int(rng.integers(len(cells.lat.centres)))]
        tgt = np.array([tgt[0], tgt[1], 0.0])
        if np.linalg.norm(tgt - sphere.r) > 0.7:
            return Trial(target=tgt, cell_of=cells.cell_of)


HUD_H, LEGEND_H = 148, 28  # text strip above and one quiet key line below the scene, so neither overlaps the cube
LEGEND = "? keys   Space reset   R cue   P pause   C recal   B reach   Tab panel   : cmd"


def scene_rect(pg, size, dev):
    """Area for the cube: left of the dev panel, between the HUD and the legend."""
    from .devpanel import W

    return pg.Rect(0, HUD_H, size[0] - (W if dev else 0), size[1] - HUD_H - LEGEND_H)


def synthetic_backdrop(pg, size):
    """Stand-in for the camera image (no camera, no privacy issue): a dim gradient with a grid."""
    y = np.linspace(0, 1, size[1])[None, :, None]
    x = np.linspace(0, 1, size[0])[:, None, None]
    rgb = (np.array([40, 52, 66]) * (1 - x) * 0.6 + np.array([70, 58, 80]) * x * 0.6 + 30 * (1 - y)).astype(np.uint8)
    surf = pg.surfarray.make_surface(rgb)
    for gx in range(0, size[0], 80):
        pg.draw.line(surf, T.FAINT, (gx, 0), (gx, size[1]), 1)
    for gy in range(0, size[1], 80):
        pg.draw.line(surf, T.FAINT, (0, gy), (size[0], gy), 1)
    return surf


def mode_info(args, inp, fps=0.0):
    """(title, colour, detail line) of the active input: what is driving the sphere, which model and camera, mirror, fps."""
    if args.replay_trials:
        title, model, cam = "TRIAL REPLAY", f"log {Path(args.replay_trials).name}", False
    elif args.face_live:
        title, model, cam = "FACE-LIVE", "MediaPipe face_landmarker", True
    elif args.hand_live:
        title, model, cam = "HAND-LIVE", "MediaPipe hand_landmarker", True
    elif args.pose_live:
        title, model, cam = "POSE-LIVE", "MediaPipe pose_landmarker_lite", True
    elif args.people_demo:
        title, model, cam = "AVATAR-PEOPLE", "two virtual bodies, no camera", False
    elif args.pose_avatar or args.avatar_script:
        title, model, cam = "AVATAR", "virtual body, no camera", False
    elif args.pose_replay:
        title, model, cam = "REPLAY", f"pose log {args.pose_replay}", False
    elif args.headless:
        title, model, cam = "SYNTHETIC", "autopilot, no camera", False
    else:
        title, model, cam = "KEYBOARD", "arrow keys as force", False
    m = getattr(inp, "map", None)
    parts = [model] + ([f"camera {args.camera}"] if cam else []) + ([f"mirror {'ON' if m.mirror else 'off'}"] if m else [])
    parts += ["flux"] if m else []
    parts += [f"{fps:.0f} fps"] + ([f"field {args.field}"] if args.field != "uniform" else [])
    return title, T.SAGE if cam else T.ACCENT, "  |  ".join(parts)


def draw_pill(pg, surf, font, x, y, title, colour):
    img = font.render(f"INPUT: {title}", True, BG)
    r = pg.Rect(x, y, img.get_width() + 20, img.get_height() + 6)
    pg.draw.rect(surf, colour, r, border_radius=6)
    surf.blit(img, (x + 10, y + 3))
    return r


def wrap2(font, text: str, width: int) -> list[str]:
    """The text on at most two lines, broken at a separator ('   ' or ' · '); the second line is cut with an ellipsis when it is still too long."""
    if font.size(text)[0] <= width:
        return [text]
    parts = re.split(r"(?<=\S)(?:   | · )(?=\S)", text)
    first = ""
    for k, part in enumerate(parts):
        trial = part if not first else first + "   " + part
        if font.size(trial)[0] > width:
            break
        first = trial
    else:
        return [first]
    rest = "   ".join(parts[k:]) if first else text
    return [T.fit(font, first, width), T.fit(font, rest, width)] if first else [T.fit(font, text[: len(text) // 2], width), T.fit(font, text[len(text) // 2:], width)]


def draw(pg, surf, font, cam, sphere, trial, field: Field, force, trail, log, mode, status="", backdrop=None,
         rect=None, title_font=None, extra=None, viz=None, loop=None, plane=None, inp=None, clean=False, notext=False):
    """Scene into `rect` (cam must be sized to it), HUD text above, key legend below. `extra(scene)` draws on top of the scene."""
    rect = rect or surf.get_rect()
    surf.fill(BG)
    scene = surf.subsurface(rect)
    if backdrop is not None:  # a surface fills the scene; (surface, top-left) is the camera image placed by the plane mapping
        scene.blit(*backdrop) if isinstance(backdrop, tuple) else scene.blit(backdrop, (0, 0))
    _plane_scene(pg, scene, cam, sphere, trial, force, trail, viz, loop, plane, inp, clean, notext)
    if extra is not None:
        extra(scene)
    if clean:  # nothing but the canvas
        return
    draw_pill(pg, surf, title_font or font, 12, 6, mode[0], mode[1])
    surf.blit(font.render(mode[2], True, FG), (12, 40))
    on = loop is not None and loop.used
    d = np.linalg.norm(sphere.r - (loop.cue if on else trial.target))
    left = loop.left(sphere.t) if on else max(trial.timeout - (sphere.t - trial.t0), 0)
    fx_ = np.asarray(force, float)
    # fixed grid: dim label, bone value, dim unit; columns never move as the numbers change
    cells = (("t", f"{sphere.t:5.1f}", "s"), ("trial", f"{max(loop.index, 1) if on else len(log) + 1}", ""), ("to cue", f"{d:4.2f}", ""), ("left", f"{left:3.1f}", "s"),
             ("force", f"{fx_[0]:+5.1f} {fx_[1]:+5.1f} {fx_[2]:+5.1f}", ""), ("speed", f"{np.linalg.norm(sphere.v):4.2f}", ""))
    cw = font.size("to cue 0.00 s  ")[0] + 28  # column pitch from the font, so labels never collide at any scale
    lw = font.size("to cue ")[0] + 6
    for k, (label, value, unit) in enumerate(cells):
        x, y = 12 + (k % 4) * cw if k < 4 else 12 + (k - 4) * cw * 2, 64 + 20 * (k // 4)
        surf.blit(font.render(label, True, DIM), (x, y))
        surf.blit(font.render(value, True, FG), (x + lw, y))
        if unit:
            surf.blit(font.render(unit, True, DIM), (x + lw + font.size(value)[0] + 4, y))
    last = loop.hud() if on else ""
    if log and not on:
        r = log[-1]
        last = f"last: {'reached' if r['success'] else 'timeout'} in {r['time_to_acquire']:.1f} s"
    tail = "   ".join(x for x in (last, status) if x)
    for k, line in enumerate(wrap2(font, tail, rect.width - 24)):
        surf.blit(font.render(line, True, DIM), (12, 64 + 40 + 20 * k))
    surf.blit(font.render(T.fit(font, LEGEND, rect.width - 24), True, DIM), (12, surf.get_height() - LEGEND_H + 6))


def _plane_scene(pg, surf, cam, sphere, trial, force, trail, viz, loop, plane, inp=None, clean=False, notext=False):
    """The scene: the square plane z = 0, the field slice, the hexagonal cells, trail, sphere, force. No depth cues."""
    sq = [cam.project([x, y, 0])[0] for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    pg.draw.polygon(surf, DIM, sq, 1)
    if viz is not None:
        fn, spatial = viz
        if spatial is None:
            for gx in np.linspace(-0.8, 0.8, 5):
                for gy in np.linspace(-0.8, 0.8, 5):
                    p = np.array([gx, gy, 0.0])
                    F = fn(p)
                    n = np.linalg.norm(F)
                    if n > 1e-6:
                        a, _, _ = cam.project(p)
                        b, _, _ = cam.project(p + F * min(0.1, 0.3 / n))
                        pg.draw.line(surf, C_FIELD, a, b, 2)
                        pg.draw.circle(surf, C_FIELD, b, 2)
        else:
            draw_slice(pg, surf, cam, fn, 2, 0.0, spatial["f_ref"], spatial["n"], spatial["font"], legend=not (clean or notext),
                       **{k: spatial[k] for k in ("efn", "e_ref", "kind") if k in spatial})
    cells, mode, p_coast, p_pred, font, gust = plane
    on = loop is not None and loop.used
    cue_cell = loop.cue_cell if on and loop.cue_visible else None
    if not on and trial is not None:  # the free-running cue is a cell too, drawn as the same berry hexagon
        cue_cell = cells.cell_of(trial.target)
    draw_cells(pg, surf, cam, cells, font, mode, p_coast, p_pred, cue_cell, cells.cell_of(sphere.r))
    pts = [cam.project(p)[0] for p in trail]
    if len(pts) > 1:
        pg.draw.lines(surf, T.SAGE, False, pts, 2)
    if gust is not None:
        draw_pointer(pg, surf, cam, gust[0], gust[1], sphere.r, font, gust[2] if len(gust) > 2 else None, label=not (clean or notext))
    sp, ssz, _ = cam.project(sphere.r)
    pg.draw.circle(surf, C_SPHERE, sp, max(3, int(sphere.radius * ssz)))
    if np.linalg.norm(force[:2]) > 1e-6:
        tip, _, _ = cam.project(sphere.r + 0.15 * np.append(force[:2], 0.0))
        pg.draw.line(surf, C_FORCE, sp, tip, 3)
        pg.draw.circle(surf, C_FORCE, tip, 4)
    slots = getattr(inp, "slots", None)
    people = list(np.flatnonzero(slots.occupied)) if slots is not None else []
    if clean:  # only the cue label stays
        cell_legend(pg, surf, font, "off", None, None, cells, None if cue_cell is None else cells.lat.label(cue_cell), [])
    else:
        cell_legend(pg, surf, font, mode, p_coast, p_pred, cells, None if cue_cell is None else cells.lat.label(cue_cell), people)


PREDICT_EVERY = 6  # frames between predictor rollouts (display and p(cell) refresh, 10 Hz at 60 fps); a rollout pair costs ~30 ms
POINTER_ELL = 0.4  # dev constant: the size of the gust around each pointer (cube half-sides)
COARSEN_CHOICES = ("off", "0", "1", "2", "3", "4", "5", "top")
LEVEL_NAMES = {"mp_pose33": ("nodes", "parts", "hands/feet", "limbs", "sides", "one"), "hand21": ("nodes", "finger halves", "fingers", "thumb|rest", "one")}


def draw_fist_flags(pg, surf, font, rect, clutch: bool, brake: bool, tiny: bool) -> None:
    """Two quiet indicators at the canvas's top-right: lit while the clutch (left fist, `[`) or brake (right fist, `]`) is active.
    The normal view shows both, dim when idle; the clean view only the lit ones, small."""
    x = rect.right - 8
    for name, on, col in (("brake", brake, T.ACCENT), ("clutch", clutch, T.CLAY)):
        if tiny and not on:
            continue
        img = font.render(name, True, T.BG if on else T.FAINT)
        r = img.get_rect(topright=(x, rect.y + 6)).inflate(12, 2)
        if on:
            pg.draw.rect(surf, col, r, border_radius=6)
        else:
            pg.draw.rect(surf, T.FAINT, r, 1, border_radius=6)
        surf.blit(img, img.get_rect(center=r.center))
        x = r.left - 12


def hand_xy(st):
    """Mean image position of the nodes in view in the first occupied slot, or None (what reach calibration records)."""
    s = st.first
    if s is None or not st.img.any():
        return None
    ok = st.m[s] >= 0.5
    return st.img[s][ok].mean(axis=0) if ok.any() else None


def parse_coarsen(v: str):
    """(method, level) of a setting, or None for the global flux. `N` and `top` use the anatomical levels when the skeleton has them
    (`anat:N` forces them) and heavy-edge matching otherwise (`edge:N` forces it); the level 99 is the top."""
    if v == "off":
        return None
    v = v.strip().replace(" ", ":")
    if v in ("anat", "edge"):  # a method alone: level 2 (hand: the fingers; pose: hands and feet)
        return v, 2
    method, _, lv = v.rpartition(":")
    return method or "auto", 99 if lv == "top" else int(lv)


def coarsen_label(v: str, sk=None) -> str:
    """The setting with its level name, for the panel hint and the HUD."""
    p = parse_coarsen(v)
    if p is None:
        return "off"
    method, lv = p
    names = LEVEL_NAMES.get(getattr(sk, "name", ""), ())
    return f"{method if method != 'auto' else ''}{':' if method != 'auto' else ''}{'top' if lv == 99 else lv}" + (f" {names[min(lv, len(names) - 1)]}" if names and method != "edge" else "")


def pointer_labels(setting: str, n: int, slots: int, sel):
    """(labels, n_clusters, method) over the slot-stacked graph of `slots` skeletons with `n` nodes, restricted to the selection; None
    when no known skeleton has n nodes (the face mesh), which keeps the global flux."""
    from .graph import SKELETONS, block_adjacency

    sk = next((s for s in SKELETONS.values() if s.n == n), None)
    if sk is None:
        return None
    method, level = parse_coarsen(setting)
    method = ("anat" if sk.name in GU.ANATOMICAL else "edge") if method == "auto" else method
    keep = np.flatnonzero(sel.mask() > 0) if sel is not None and len(sel.mask()) == n else np.arange(n)
    if method == "anat":
        labels, k = np.full(slots * n, -1, int), 0
        for s in range(slots):  # one skeleton per slot, clusters numbered across slots
            lab, c = GU.coarsen_anatomical(sk, level, keep)
            labels[s * n:(s + 1) * n] = np.where(lab >= 0, lab + k, -1)
            k += c
        return labels, k, "anat"
    nodes = [s * n + int(i) for s in range(slots) for i in keep]
    labels, k = GU.coarsen(sk if slots == 1 else block_adjacency(sk, slots), level, nodes if len(nodes) < slots * n else None)
    return labels, k, "edge"


def cell_fields(cells, cellp, loop, sphere, model=None, reach=None, pointer=None) -> dict:
    """Log fields of the planar mode (WP7.19): the cue and sphere cells, the top-3 stop cells, and the predictor's model block."""
    out = {"sphere_cell": cells.cell_of(sphere.r), "cue_cell": loop.cue_cell if loop.used else None}
    if cellp is not None:
        out["p_top3"] = {"coast": cells.top(cellp[0]), "predicted": None if cellp[1] is None else cells.top(cellp[1])}
    out["reach"] = reach  # gust reach ℓ (None: the global flux)
    if reach is not None and pointer is not None and pointer[0] is not None:
        out["pointer"] = {"p": np.asarray(pointer[0], float).tolist(), "u": np.asarray(pointer[1], float).tolist(), "level": pointer[2], "method": pointer[3]}
    if model is not None:
        out["model"] = model
    return out


def _devices(args):
    from . import cameras
    from .sources import Cam

    if args.headless:
        return [Cam(0, "synthetic", False), Cam(1, "synthetic", True)]
    devs = [Cam(d.index, d.name, d.grey) for d in cameras.list_devices()]
    for i in getattr(args, "cameras", None) or [args.camera]:
        if all(d.index != i for d in devs):
            devs.append(Cam(i))
    return devs


def _build_live(args, pg, fist_tracker):
    """`build(source, cams, w) -> (input, title)` for SwitchInput: hand, pose or face, from the chosen cameras (synthetic when headless)."""
    from .pose_control import AvatarInput, LivePoseInput, PoseToForce

    mirror = not args.no_mirror

    def calibrated(inp):
        if args.calibration:
            print(inp.use_calibration(args.calibration))
        return inp

    def build(source, cams, w):
        if args.headless:
            if source == "hand":
                from .sources import DemoWorker, MultiCamHandInput

                return calibrated(MultiCamHandInput([DemoWorker(c) for c in cams], mirror, 4 / 3, fist_tracker, w)), "HAND (synthetic cameras, headless)"
            if source == "face":
                from .face_input import FaceDemoInput

                return FaceDemoInput(mirror=mirror), "FACE (synthetic, headless)"
            from .devpanel import Script

            return AvatarInput(pg, PoseToForce(mirror=mirror), script=Script(args.avatar_script) if args.avatar_script else None), "POSE (synthetic avatar, headless)"
        if source == "hand":
            from .sources import CameraWorker, MultiCamHandInput

            t0, workers = time.perf_counter(), []
            try:
                for c in cams:
                    workers.append(CameraWorker(c, t0))
            except BaseException:
                for wk in workers:
                    wk.close()
                raise
            return calibrated(MultiCamHandInput(workers, mirror, workers[0].aspect, fist_tracker, w)), f"HAND ({'+'.join(c.tag for c in cams)}, MediaPipe hand)"
        if source == "face":
            from .face_input import FaceLiveInput

            return FaceLiveInput(mirror=mirror, camera=cams[0].index), "FACE (webcam, MediaPipe face)"
        return LivePoseInput(PoseToForce(mirror=mirror), camera=cams[0].index), "POSE (webcam)"

    return build


def _make_input(args, pg, reach=None, fist_tracker=None):
    from .pose_control import AvatarInput, LivePoseInput, PoseToForce, ReplayPoseInput, scripted_motion
    from .pose import read_log

    # several hands on one camera is the MultiLive path; two cameras or the telemetry link need the switchable single-hand input
    multi_slots = (args.hand_live or args.pose_live) and args.slots > 1 and not args.headless and len(getattr(args, "cameras", None) or [0]) < 2 and not args.telemetry
    if (args.hand_live or args.pose_live or args.face_live) and not args.people_demo and not multi_slots:
        from .sources import SwitchInput

        devs = _devices(args)
        want = getattr(args, "cameras", None) or [args.camera]
        cams = [next(d for d in devs if d.index == i) for i in want][:2]
        source = "hand" if args.hand_live else "face" if args.face_live else "pose"
        return SwitchInput(_build_live(args, pg, fist_tracker), devs, source, cams, args.blend), "live"

    mapper = PoseToForce(mirror=not args.no_mirror)
    if args.people_demo:
        from .multi_input import MultiAvatarInput

        return MultiAvatarInput(pg, args.avatar_script or "lift:1.0-2.0,lower:3.0-4.0", args.slots, not args.no_mirror, args.jitter), "AVATAR PEOPLE (two virtual bodies, no camera)"
    if (args.hand_live or args.pose_live) and args.slots > 1 and not args.headless:
        from .multi_input import MultiLiveInput

        kind = "hand" if args.hand_live else "pose"
        return MultiLiveInput(kind, args.slots, not args.no_mirror, args.camera), f"{kind.upper()} x{args.slots} (webcam, MediaPipe)"
    if args.face_live:
        from .face_input import FaceDemoInput, FaceLiveInput

        if args.headless:
            return FaceDemoInput(mirror=not args.no_mirror), "FACE (synthetic, headless)"
        return FaceLiveInput(mirror=not args.no_mirror, camera=args.camera), "FACE (webcam, MediaPipe face)"
    if args.hand_live:
        from .hand_input import HandLiveInput

        return HandLiveInput(mirror=not args.no_mirror, camera=args.camera, fist=fist_tracker), "HAND (webcam, MediaPipe hand)"
    if args.pose_live:
        return LivePoseInput(mapper, camera=args.camera), "POSE (webcam)"
    if args.pose_replay:
        frames = scripted_motion()[0] if args.pose_replay == "scripted" else read_log(args.pose_replay)[1]
        return ReplayPoseInput(frames, mapper), f"POSE replay ({args.pose_replay})"
    if args.pose_avatar or args.avatar_script:
        from .devpanel import Script

        return AvatarInput(pg, mapper, script=reach or (Script(args.avatar_script) if args.avatar_script else None)), "AVATAR (virtual body)"
    if args.headless:
        return SyntheticInput(), "SYNTHETIC autopilot input"
    return KeyboardInput(pg), "KEYBOARD input"


def run(args):
    if args.headless:
        os.environ["SDL_VIDEODRIVER"] = "dummy"
    import pygame as pg

    from . import launcher
    from .controlmode import Flux
    from .controls import ControlPanel, build_params, draw_help
    from .devpanel import C_BAD, C_NEUTRAL, C_OK, Feedback, TrackingGate, draw_banner, draw_dev, input_state
    from .fusionview import draw_fusion
    from .graphview import draw_flux, draw_graph
    from .selectstate import SelectState
    from .slotstate import slots_of

    pg.init()
    from .display import Display

    disp = Display(pg, tuple(args.size))
    screen = disp.canvas
    font = pg.font.SysFont("dejavusans", 16)
    fonts = (pg.font.SysFont("dejavusans", 30, bold=True), pg.font.SysFont("dejavusans", 18))
    fist_tracker = FistTracker(mirrored=False)  # the hand detector sees the unflipped camera image; the panel edits its thresholds
    view = {"overlay": args.overlay or args.pose_live or args.hand_live or args.face_live, "graph": bool(getattr(args, "graph", False)),
            "predict": args.predict, "learn": "on", "cells": args.cells,
            "coarsen": args.coarsen, "reach": POINTER_ELL if args.coarsen != "off" else 0.0, "pointer": args.coarsen != "off",
            "clean": args.clean, "fusion": False, "calib": False, "cb": None, "fist": None,
            "mapping": args.mapping or ("absolute" if args.hand_live or args.pose_live or args.face_live else "relative")}
    cb = ClutchBrake()
    view["cb"], view["fist"] = cb, fist_tracker
    held = {"clutch": False, "brake": False, "rot+": False, "rot-": False, "zoom+": False, "zoom-": False}  # keyboard stand-ins: hold [ = left fist (clutch), ] = right fist (brake)
    cmap = CameraMap(mirror=not args.no_mirror, mode=view["mapping"])
    cvm, cvm_seen = None, [-1]
    if args.canvas:
        from .canvasview import CanvasMode

        cvm = CanvasMode(args.seed)
        view["cvm"] = cvm
    view["cmap"] = cmap
    rcal = ReachCal()
    tele, tele_reply, tele_next = None, "", 0.0
    if args.telemetry:
        from .telemetry import TelemetryServer

        tele = TelemetryServer(args.telemetry, fallback=True)
        if tele.port != args.telemetry:
            print(f"port {args.telemetry} is taken (another Kinetic app?), using {tele.port}")
        print(f"telemetry on 127.0.0.1:{tele.port}  (kinetic-tui --port {tele.port})")
        if args.tui and not args.headless:
            from .telemetry import spawn_panel

            print(spawn_panel(tele.port))
    cmds_at = sorted((float(t_), c_.strip()) for t_, _, c_ in (x.partition("=") for x in args.cmd_at.split(";") if x.strip()))
    from . import hexgrid

    cells = hexgrid.Cells(args.cell_labels, depth=args.well_depth)
    view["cell_obj"] = cells
    rng = np.random.default_rng(args.seed)
    gate = TrackingGate()
    gstate = {"p": None, "u": np.zeros(2), "key": None, "labels": None, "tracker": None, "sk": None}
    sphere = Sphere()
    field: Field = WellField(np.zeros(3)) if args.field == "well" else UniformField()
    from .trials import ReachScript, TrialLoop

    loop = TrialLoop(n=args.trials, hold=args.hold_time, seed=args.seed)
    loop.cells = cells
    reach = None
    if args.trials and args.pose_avatar and not args.avatar_script and args.headless:
        from .pose import R_WRIST

        def hand():
            return None if fx.nodes is None or not bool(fx.nodes_ok.reshape(len(fx.nodes), -1)[0, R_WRIST]) else fx.nodes[0, R_WRIST, :2].copy()

        reach = ReachScript(loop, sphere, hand)  # the synthetic user reaches for each cue, so the loop runs without a camera
    inp, name = _make_input(args, pg, reach, fist_tracker)
    view.update(mouth=False, has_mouth=hasattr(inp, "mouth_open"), has_slots=hasattr(inp, "set_capacity"), slots=args.slots)
    fx = Flux()
    from .calibrate import Calibration

    calib = Calibration()
    explicit = getattr(args, "explicit", ())
    saved = {} if args.headless else launcher.load()
    launcher.apply_saved(saved, getattr(inp, "map", None), fx, explicit)
    sel = SelectState()
    if (d := saved.get("selection")) and not args.select:
        sel.load(d)
    if args.select:
        try:
            sel.choose(args.select)
        except KeyError as e:
            raise SystemExit(e.args[0])
    view.update(select=sel, has_select=not (args.hand_live or args.face_live))
    script = getattr(inp, "script", None)
    hdiag = HandDiag()
    dev = hasattr(inp, "map")  # developer panel is on by default for pose inputs
    title_font = pg.font.SysFont("dejavusans", 20, bold=True)
    trial = new_trial(rng, sphere, cells)
    trial.begin(sphere)
    trail, log, shots = [], [], []
    from .trials import THETA as TRIAL_THETA, TrialLoop, TrialLog, frame_record, log_path

    tlog = None
    clock, acc, t_wall, running, paused = pg.time.Clock(), 0.0, time.perf_counter(), True, False
    fb = Feedback()
    from . import rollview, windpred

    predictor = windpred.make_predictor(args.predictor, fx)
    wlog = windpred.PredictionLog(Path("data/wind") / f"{args.wind_log}.jsonl") if args.wind_log else None

    pred, frame_no, nodes, cellp = None, 0, None, None
    rep = None
    if args.replay_trials:
        from .trials import frames as trial_frames

        rep = trial_frames(args.replay_trials)
        loop.enabled, loop.state = True, "rest"
    backdrop_cache = {}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    f = np.zeros(3)

    def trials_on(on, n=None):
        nonlocal tlog
        if on and not loop.enabled:
            loop.start(sphere.t, n)
            if tlog is None:
                tlog = TrialLog(log_path(args.trial_name or args.preset or "session"))
            fb.say("toast", f"trials on, logging to {tlog.path}", sphere.t, C_OK, dur=4.0)
        elif not on and loop.used:
            loop.stop()
            fb.say("toast", "trials off", sphere.t)

    def set_view(key, value):
        view[key] = value
        if key == "coarsen":
            view["pointer"] = value != "off"
            view["reach"] = POINTER_ELL if view["pointer"] else 0.0
            gstate["key"] = None
        if key == "clean":
            view["clean"] = bool(value)
            return
        if key == "mapping":
            cmap.mode = value
            fb.say("toast", f"mapping {value}: " + ("position in the image decides where the pointer is" if value == "absolute" else "relative to the wrist at calibration (rest origin)"), sphere.t, C_NEUTRAL, dur=3.0)
        if key == "trials":
            trials_on(value)
        if key == "slots":
            inp.set_capacity(value)
            fb.say("toast", f"tracking {value} slot(s), restarted", sphere.t, C_NEUTRAL)
        if key == "fusion" and value:
            view["overlay"] = True
        if key == "calib":
            if value and hasattr(inp, "ensure_pane"):
                inp.ensure_pane()
            elif not value and hasattr(inp, "drop_pane"):
                inp.drop_pane()
        if key == "graph" and value and hasattr(inp, "map"):
            view["overlay"] = True  # the graph lives in image space
        if key == "overlay" and not value:
            view["graph"] = False

    def act(name):
        nonlocal trial, trail, paused, running
        if name == "quit":
            running = False
        elif name == "fusion":
            set_view("fusion", not view["fusion"])
        elif name == "calib":
            set_view("calib", not view["calib"] and hasattr(inp, "ensure_pane"))
        elif name in ("proof", "proofview"):
            mc = getattr(inp, "inner", inp)
            if view["calib"] and hasattr(mc, "toggle_proof"):
                fb.say("toast", mc.toggle_proof() if name == "proof" else mc.cycle_proof_view(), sphere.t, dur=2.0)
            else:
                fb.say("toast", "proof panel: open the calibration pane first (Y)", sphere.t, C_BAD, dur=2.0)
        elif name == "graph" and hasattr(inp, "map"):
            set_view("graph", not view["graph"])
            fb.say("toast", f"graph view {'on' if view['graph'] else 'off'}", sphere.t, dur=1.5)
        elif name in ("help", "focus", "j", "k", "h", "l", "H", "L"):
            if name == "help":
                panel.help = True
            elif name == "focus":
                panel.focus = not panel.focus
            else:
                panel.focus = True
                pg.event.post(pg.event.Event(pg.KEYDOWN, key=ord(name.lower()), unicode=name, mod=0))
        elif name == "calibrate":
            calib.start(sphere.t)
            fb.say("toast", "calibrating: stay still", sphere.t, C_NEUTRAL, dur=3.0)
        elif name == "reachcal":
            if not hasattr(inp, "map"):
                fb.say("toast", "reach calibration needs a body or hand input", sphere.t, C_BAD)
            elif not rcal.active:
                set_view("mapping", "absolute")
                rcal.start()
            else:
                xy = hand_xy(slots_of(inp, sel.sel))
                if xy is None:
                    fb.say("toast", "no hand in view: hold it in view, then press B", sphere.t, C_BAD)
                elif rcal.record(xy, cmap):
                    fb.say("toast", f"reach box set: scale {cmap.scale:.2f}, centre {cmap.x:+.2f} {cmap.y:+.2f}", sphere.t, C_OK, dur=4.0)
        elif name == "pause":
            paused = not paused
            fb.say("toast", "paused" if paused else "resumed", sphere.t, dur=1.5)
        elif name == "recal" and hasattr(inp, "recalibrate"):
            inp.recalibrate()
            fb.say("toast", "reset: pose normalisation re-anchored", sphere.t, C_NEUTRAL)
        elif name == "predict":
            view["predict"] = {"off": "on", "on": "coast", "coast": "both", "both": "off"}[view["predict"]]
            fb.say("toast", f"predict {view['predict']}", sphere.t, dur=1.5)
        elif name == "trial":
            trials_on(not loop.enabled)
        elif name == "reset":  # sphere to the centre, same cue, fresh trial clock; physics itself is untouched
            sphere.r, sphere.v, trail = np.zeros(3), np.zeros(3), []
            loop.restart_cue(sphere.t)
            trial = Trial(target=trial.target, cell_of=cells.cell_of)
            trial.begin(sphere)
            fb.say("toast", "sphere reset to the centre, trial restarted", sphere.t, C_OK)
        elif name == "cue" and loop.used:
            loop.skip(sphere.t)
            fb.say("toast", "trial skipped", sphere.t)
        elif name == "cue":
            trial = new_trial(rng, sphere, cells)
            trial.begin(sphere)
            fb.say("toast", "new cue", sphere.t)
        return True

    def view_mode() -> str:
        return "canvas" if cvm is not None else "plane" if view["pointer"] else "sphere"

    def mode_text(a):
        if a:
            return cmd_mode(a)
        t, _, d = mode_info(args, inp, clock.get_fps())
        return f"view {view_mode()} (:mode sphere|plane|canvas)  input {t}: {d}"

    def cmd_mode(a):
        """:mode sphere|plane|canvas switches the view live: global flux, pointer mode on the cells, or the viewport onto the canvas."""
        nonlocal cvm
        if a[0] not in ("sphere", "plane", "canvas"):
            return f"usage: mode sphere|plane|canvas   (now {view_mode()})"
        if a[0] == "canvas" and cvm is None:
            from .canvasview import CanvasMode

            cvm, cvm_seen[0] = CanvasMode(args.seed), -1
            view["cvm"] = cvm
        elif a[0] != "canvas" and cvm is not None:
            cvm = None
            view.pop("cvm", None)
        if a[0] != "canvas":
            set_view("coarsen", "top" if a[0] == "plane" else "off")
        panel.params = build_params(getattr(inp, "map", None), view, lambda: act("recal"), set_view, fx, loop)
        panel.sel = 0
        return f"view {a[0]}"

    actions = {n: (lambda a, n=n: act(n) or "") for n in ("recal", "reset", "cue", "pause", "quit", "graph", "calibrate")}
    actions["mode"] = mode_text

    def cmd_select(a):
        if not a:
            return f"selection: {sel.name}; choices: {', '.join(sel.names)}"
        sel.choose(a[0])
        return f"selection: {sel.name}"

    def cmd_group(a):
        if not a:
            return f"groups: {', '.join(sel.groups)}"
        sel.toggle(a[0])
        return f"group {a[0]}: {'in' if sel.has(a[0]) else 'out'} ({sel.name})"

    def cmd_predict(a):
        if not a or a[0] not in ("on", "off", "coast", "both"):
            return f"usage: predict on|off|coast|both   (now {view['predict']})"
        view["predict"] = a[0]
        return f"predict {a[0]}"

    def cmd_cells(a):
        if not a or a[0] not in ("on", "off", "coast", "predict", "both"):
            return f"usage: cells on|off|coast|predict|both   (now {view['cells']})"
        view["cells"] = "both" if a[0] == "on" else a[0]
        return f"cells {view['cells']}"

    def cmd_ui(a):
        if not a or a[0] not in ("on", "off"):
            return f"usage: ui on|off   (now {'off' if view['clean'] else 'on'}; H toggles, F or F11 = fullscreen with the clean view)"
        set_view("clean", a[0] == "off")
        return f"ui {a[0]}"

    def cmd_calib(a):
        if not hasattr(inp, "ensure_pane"):
            return "calib needs the hand input with cameras (:source hand)"
        if a and a[0] in ("on", "off"):
            set_view("calib", a[0] == "on")
        elif a and a[0] in ("proof", "view", "feed") and view["calib"]:
            mc = getattr(inp, "inner", inp)
            return {"proof": mc.toggle_proof, "view": mc.cycle_proof_view, "feed": mc.toggle_feed}[a[0]]()
        elif a:
            return "usage: calib on|off|proof|view|feed   (Y toggles the pane; [ proof panel, ] its view; camera poses in 3D, per-camera health and reprojection)"
        return f"calibration pane {'on' if view['calib'] else 'off'}; fusion {getattr(inp, 'fusion_mode', 'n/a')}"

    def cmd_fusion(a):
        if a and a[0] in ("on", "off"):
            set_view("fusion", a[0] == "on")
        elif a:
            return "usage: fusion on|off   (U toggles; the joint posterior, covariance ellipses and each camera's points)"
        return f"fusion view {'on' if view['fusion'] else 'off'}"

    def cmd_prints(a):
        if cvm is None:
            return "handprints need canvas mode (:mode canvas)"
        p = cvm.prints
        if a and a[0] in ("on", "off"):
            p.on = a[0] == "on"
            if not p.on:
                p.clear()
        elif a:
            return "usage: prints on|off   (panel rows prints_interval_s, prints_fade_s)"
        return f"handprints {'on' if p.on else 'off'}: a faint stamp of the hand skeleton every {p.interval:.2f} s, fading over {p.fade:.1f} s"

    def cmd_mapping(a):
        if not a or a[0] not in MODES:
            return f"usage: mapping absolute|relative   (now {view['mapping']})"
        set_view("mapping", a[0])
        return f"mapping {a[0]}"

    def cmd_reach_box(a):
        try:
            if a and a[0] == "reset":
                cmap.scale, cmap.x, cmap.y = 1.0, 0.0, 0.0
            elif len(a) == 3:
                cmap.x, cmap.y, cmap.scale = float(a[0]), float(a[1]), min(max(float(a[2]), 0.3), 3.0)
            elif a:
                raise ValueError
        except ValueError:
            return "usage: reach_box X Y SCALE | reset   (plane offset of the image centre, zoom; B = calibrate by holding the hand at the extremes)"
        return f"reach box: centre {cmap.x:+.2f} {cmap.y:+.2f}, scale {cmap.scale:.2f}, mapping {view['mapping']}"

    def cmd_coarsen(a):
        v = "".join(a).replace("anat", "anat:").replace("edge", "edge:").replace("::", ":").rstrip(":")
        try:
            ok = bool(a) and parse_coarsen(v) is not None or v == "off"
        except ValueError:
            ok = False
        if not ok:
            return f"usage: coarsen off|N|top|anat [N]|edge [N]   (now {view['coarsen']}; off = global flux, top = one pointer)"
        set_view("coarsen", v)
        return f"coarsen {view['coarsen']}: " + ("global flux" if not view["pointer"] else f"{0 if gstate['p'] is None else len(gstate['p'])} pointer(s)")

    def cmd_wells(a):
        try:
            if a:
                cells.depth = max(float(a[0]), 0.0)
            if len(a) > 1:
                cells.w = min(max(float(a[1]), 0.02), 0.3)
        except ValueError:
            return "usage: wells DEPTH [W]   (depth 0 = readout only)"
        return f"wells depth {cells.depth:g}, w {cells.w:g}" + ("  (readout only)" if cells.depth == 0 else "")

    def cmd_learn(a):
        what = a[0] if a else ""
        if what == "reset":
            predictor.reset()
        elif what in ("on", "off", "freeze"):
            view["learn"] = {"on": "on", "off": "off", "freeze": "frozen"}[what]
            predictor.set_mode("frozen" if what == "freeze" else "learn")
        else:
            return f"usage: learn on|off|freeze|reset   ({view['learn']}, a = {predictor.a:.3f})"
        return f"learn {view['learn']}, a = {predictor.a:.3f}"

    def cmd_trial(a):
        what = a[0] if a else ""
        if what == "start":
            trials_on(True, int(a[1]) if len(a) > 1 else None)
        elif what == "stop":
            trials_on(False)
        elif what == "skip":
            loop.skip(sphere.t)
        else:
            return f"usage: trial start [N] | stop | skip   ({loop.hud() or 'off'})"
        return loop.hud() or "trials off"

    def cmd_gesture(a):
        if cvm is None:
            return "gestures need --canvas"
        return cvm.command(a, sphere.t)

    actions.update(prints=cmd_prints, fusion=cmd_fusion, calib=cmd_calib, gesture=cmd_gesture, select=cmd_select, group=cmd_group, trial=cmd_trial, predict=cmd_predict, learn=cmd_learn, cells=cmd_cells, wells=cmd_wells, coarsen=cmd_coarsen, ui=cmd_ui, mapping=cmd_mapping, reach_box=cmd_reach_box)
    from .sources import SOURCES, SwitchInput, label as cams_label, subsets

    def rebuild_panel():
        panel.params = build_params(getattr(inp, "map", None), view, lambda: act("recal"), set_view, fx, loop)
        panel.sel = 0

    def do_switch(source=None, cams=None):
        """Change source and/or cameras live: swap the input, drop the per-input state, rebuild the panel."""
        nonlocal script
        err = inp.switch(source, cams)
        args.hand_live, args.pose_live, args.face_live = (inp.source == "hand", inp.source == "pose", inp.source == "face")
        fx.nodes = fx.nodes_ok = fx._prev = fx._ok = fx._t = None
        fx._seen, fx._t_ok = -1, -1e9
        fx.v_mean, fx.felt = np.zeros(3), np.zeros(3)
        gstate.update(p=None, u=np.zeros(2), key=None, labels=None, tracker=None, sk=None)
        view.update(mouth=False, has_mouth=hasattr(inp, "mouth_open"), has_slots=hasattr(inp, "set_capacity"), has_select=inp.source == "pose")
        script = getattr(inp, "script", None)
        rebuild_panel()
        fb.say("toast", err or f"{inp.source} from {cams_label(inp.cams)}", sphere.t, C_BAD if err else C_OK, dur=3.0)
        return err or f"{inp.source} from {cams_label(inp.cams)}"

    def cmd_source(a):
        if not isinstance(inp, SwitchInput):
            return "source switching needs a live input (--hand-live, --pose-live or --face-live)"
        if not a or a[0] not in SOURCES:
            return f"usage: source {'|'.join(SOURCES)}   (now {inp.source})"
        return do_switch(source=a[0])

    def cmd_cameras(a):
        if not isinstance(inp, SwitchInput):
            return "camera switching needs a live input"
        known = {d.index: d for d in inp.devices}
        try:
            picks = [known[int(x)] for x in " ".join(a).replace(",", " ").split()][:2]
        except (ValueError, KeyError):
            return "usage: cameras INDEX[,INDEX]   (known: " + ", ".join(d.tag for d in inp.devices) + f"; now {cams_label(inp.cams)})"
        return do_switch(cams=picks) if picks else "usage: cameras INDEX[,INDEX]"

    sync_next = 0.0

    def cmd_sync(a):
        """:sync starts a clap sync (clap three times); :sync cancel stops it. The result is kept on the input (sync_report)."""
        nonlocal sync_next
        mc = getattr(inp, "inner", inp)
        if not hasattr(mc, "syncrun"):
            return "sync needs the hand source with cameras"
        if a and a[0] == "cancel":
            if mc.syncrun is not None:
                mc.syncrun.close()
                mc.syncrun = None
            return "sync cancelled"
        if mc.syncrun is not None:
            return mc.syncrun.status()
        from .syncrun import SyncRun

        mics = []
        if not args.headless:
            import sounddevice as sd

            mics = [d["name"] for d in sd.query_devices() if d["max_input_channels"] > 0]
        mc.syncrun, sync_next = SyncRun([w.cam for w in mc.workers], getattr(mc.workers[0], "t0", 0.0), mics, tap=not args.headless), 0.0
        return mc.syncrun.status()

    def sync_tick():
        """Twice a second while syncing: show the claps seen; at three claps per stream fit and show the offsets."""
        nonlocal sync_next
        mc = getattr(inp, "inner", inp)
        run = getattr(mc, "syncrun", None)
        if run is None or time.perf_counter() < sync_next:
            return
        sync_next = time.perf_counter() + 0.5
        if run.ready():
            text = run.finish()
            mc.syncrun = None
            mc.apply_sync(run.report)
            fb.say("toast", text, sphere.t, C_OK, dur=12.0)
        else:
            fb.say("toast", run.status(), sphere.t, C_NEUTRAL, dur=0.8)

    def cmd_blend(a):
        if not isinstance(inp, SwitchInput) or not inp.two_cameras:
            return "blend needs two cameras on the hand source"
        try:
            inp.set_blend(float(a[0]))
        except (ValueError, IndexError):
            return f"usage: blend W   (0 = first camera, 1 = second; now {inp.w:.2f})"
        return f"camera trust {inp.w:.2f} (0 = RGB, 1 = IR)"

    actions.update(sync=cmd_sync, source=cmd_source, cameras=cmd_cameras, blend=cmd_blend)
    if isinstance(inp, SwitchInput):
        opts = {label_: c for c in subsets(inp.devices) for label_ in [cams_label(c)]}
        view["switch"] = {"source": lambda: inp.source, "sources": SOURCES, "cams": lambda: cams_label(inp.cams), "cam_choices": tuple(opts), "go": do_switch, "opts": opts,
                          "blend": lambda: inp.w, "set_blend": lambda v: inp.set_blend(v), "two": lambda: inp.two_cameras}
    panel = ControlPanel(build_params(getattr(inp, "map", None), view, lambda: act("recal"), set_view, fx, loop), actions)
    keymap = {pg.K_SPACE: "reset", pg.K_r: "cue", pg.K_p: "pause", pg.K_c: "recal", pg.K_g: "graph", pg.K_k: "calibrate", pg.K_t: "trial", pg.K_n: "cue", pg.K_o: "predict", pg.K_b: "reachcal", pg.K_u: "fusion", pg.K_y: "calib", pg.K_LEFTBRACKET: "proof", pg.K_RIGHTBRACKET: "proofview"}
    if args.trials:
        trials_on(True)
    prof = Profiler(keep_all=args.profile)
    rect = pg.Rect(0, 0, 0, 0)  # the canvas rect of the previous frame, for mouse hits
    while running:
        t_ev = time.perf_counter()
        for e in pg.event.get():
            if disp.handle(e):
                screen = disp.canvas
                if e.type == pg.KEYDOWN:  # F11
                    set_view("clean", disp.fullscreen)
                continue
            if panel.handle(pg, e):
                continue
            if e.type == pg.KEYDOWN and e.key == pg.K_ESCAPE and disp.fullscreen:  # first Esc leaves fullscreen and the clean view
                disp.toggle_fullscreen(False)
                screen = disp.canvas
                set_view("clean", False)
                continue
            if e.type == pg.QUIT or (e.type == pg.KEYDOWN and e.key == pg.K_ESCAPE):
                running = False
            if e.type == pg.KEYDOWN and e.key == pg.K_f:  # fullscreen shows only the canvas; the same key returns the full UI
                disp.toggle_fullscreen()
                screen = disp.canvas
                set_view("clean", disp.fullscreen)
            if e.type in (pg.KEYDOWN, pg.KEYUP) and e.key in (pg.K_LEFTBRACKET, pg.K_RIGHTBRACKET):
                held["clutch" if e.key == pg.K_LEFTBRACKET else "brake"] = e.type == pg.KEYDOWN
            if e.type in (pg.KEYDOWN, pg.KEYUP) and e.key in CANVAS_KEYS:  # canvas mode stand-ins: , . rotate, - = zoom
                held[CANVAS_KEYS[e.key]] = e.type == pg.KEYDOWN
            if cvm is not None and e.type == pg.KEYDOWN and e.key in GESTURE_KEYS:
                fb.say("toast", gesturepanel.press(cvm, GESTURE_KEYS[e.key], sphere.t), sphere.t, dur=2.0)
            if cvm is not None and not view["clean"] and e.type == pg.MOUSEBUTTONDOWN and e.button == 1:
                h_ = gesturepanel.hit(rect, cvm, e.pos)
                if h_ and h_[0] == "button":
                    fb.say("toast", gesturepanel.press(cvm, h_[1], sphere.t), sphere.t, dur=2.0)
                elif h_:
                    cvm.selected = h_[1]
            if e.type == pg.KEYDOWN and e.key == pg.K_h:
                set_view("clean", not view["clean"])
            if e.type == pg.KEYDOWN and e.key == pg.K_d and hasattr(inp, "map"):
                dev = not dev
            if e.type == pg.KEYDOWN and e.key == pg.K_v:
                set_view("overlay", not view["overlay"])
            if e.type == pg.KEYDOWN and e.key in keymap:
                act(keymap[e.key])
        for part in filter(None, args.hold.split(",")):
            who, _, span = part.partition(":")
            lo, _, hi = span.partition("-")
            held[who] = float(lo) <= sphere.t < float(hi)
        sync_tick()
        if tele is not None:  # sensing panel: commands in through the `:` table, numbers out at 10 Hz
            for text in tele.commands():
                name_, *a_ = text.split()
                tele_reply = str(actions[name_](a_)) if name_ in actions else f"unknown command: {name_}"
                fb.say("toast", tele_reply, sphere.t, dur=2.0)
            if time.perf_counter() >= tele_next:
                tele_next = time.perf_counter() + 0.1
                tele.publish({"telemetry": {**(inp.telemetry() if hasattr(inp, "telemetry") else {}), "fps": round(clock.get_fps(), 1), "fusion": view["fusion"], "mode": view_mode()}, "reply": tele_reply})
        while cmds_at and sphere.t >= cmds_at[0][0]:  # --cmd-at: panel commands at sim times, for headless runs
            _, text = cmds_at.pop(0)
            name_, *a_ = text.split()
            fb.say("toast", str(actions[name_](a_)), sphere.t, dur=2.0)
        for tap in script.due(sphere.t) if script else ():
            act(tap)
        if args.headless:
            n_steps = round(1 / 60 / sphere.dt)
        else:
            with prof("wait"):
                acc += clock.tick(60) / 1000.0
            n_steps, acc = int(acc / sphere.dt), acc % sphere.dt
        prof.add("input", time.perf_counter() - t_ev - prof.cur.get("wait", 0.0))
        has_map = hasattr(inp, "map")
        if cvm is not None and has_map and not paused:
            st_c = slots_of(inp, sel.sel)
            if st_c.n_seen != cvm_seen[0]:  # one transform update per new pose sample
                cvm_seen[0] = st_c.n_seen
                cmap.mirror = st_c.mirror
                xy = cmap.plane(st_c.img)[0] if cmap.mode == "absolute" and st_c.img.any() else st_c.X[0][:, :2] if len(st_c.X) else np.zeros((0, 2))
                ok_c = st_c.m[0] >= 0.5 if len(st_c.m) else np.zeros(0, bool)
                if args.pose_avatar or args.pose_live:  # the wrists are the points: both for the body, the moving one for the avatar
                    from .pose import L_WRIST, R_WRIST

                    keep = [R_WRIST] if args.pose_avatar else [L_WRIST, R_WRIST]
                    xy, ok_c = (xy[keep], ok_c[keep]) if len(xy) > max(keep) else (xy[:0], ok_c[:0])
                xy = xy * np.array([cmap.aspect, 1.0])  # isotropic units, so rotation does not shear
                keys_c = [k for k in ("rot+", "rot-", "zoom+", "zoom-") if held[k]]
                q_c = cvm.update(st_c.t, xy if len(xy) and ok_c.any() else None, ok_c, cb.clutch.gain, cb.brake.gain, keys_c)
                if cvm.prints.on and st_c.img.ndim == 3 and st_c.img.shape[1] == 21:  # hand skeleton stamps, from tracked nodes only
                    P_c = cmap.plane(st_c.img) * np.array([cmap.aspect, 1.0])
                    cvm.prints.add(st_c.t, q_c, [(s_, P_c[s_] if st_c.m[s_].mean() >= 0.5 else None) for s_ in range(len(P_c))], dim=cb.clutch.gain < 1.0)
        if rep is not None and not paused:  # play a trial log back: the logged sphere, cue and nodes replace the simulation
            rec = next(rep, None)
            if rec is None:
                running = False
            else:
                sphere.t, sphere.r, sphere.v = rec["t"], np.array(rec["r"]), np.array(rec["v"])
                loop.cue, loop.index = np.array(rec["cue"]), rec["trial"]
                loop.cue_cell = rec.get("cue_cell", cells.cell_of(loop.cue))
                ev = rec["event"]
                if ev in ("start", "cue_on"):
                    loop.state, loop._t_state = "cue_on", loop._t_state if ev == "cue_on" else rec["t"]
                elif ev in ("acquired", "timeout", "lost"):
                    loop.results.append({"trial": rec["trial"], "outcome": ev, "time": 0.0, "final_distance": 0.0})
                    loop.state = "rest"
                    fb.say("result", {"acquired": "REACHED", "timeout": "TIMEOUT", "lost": "TRACKING LOST, trial void"}[ev], sphere.t,
                           C_OK if ev == "acquired" else C_BAD, dur=1.5)
                elif ev == "rest":
                    loop.state = "rest"
                X, m = np.array(rec["X"]), np.array(rec["m"])
                nodes = X[m >= 0.5] * np.array([-1.0, 1.0, 1.0]) * 0.9 if X.size else None  # mirrored default
        for _ in range(0 if paused or rep is not None else n_steps):
            u = inp.sample(sphere, trial, sphere.t)
            if has_map:
                fx.gain_mod = 1.0 + 2.0 * inp.mouth_open if view["mouth"] else 1.0
                st_now = slots_of(inp, sel.sel)
                cmap.mirror = st_now.mirror
                if st_now.n_seen != hdiag.seen:
                    hdiag.seen = st_now.n_seen
                    hdiag.observe(st_now)
                pos = cmap.plane(st_now.img) if cmap.mode == "absolute" and st_now.img.any() else None
                if view["pointer"]:  # local gust: one pointer per cluster of the coarsened graph drives the carrier instead of the node injection
                    if st_now.n_seen != fx._seen:
                        fx._seen = st_now.n_seen
                        with prof("flux"):
                            fx.observe(st_now.X, st_now.m, st_now.t, st_now.mirror, full=st_now.full, started=st_now.take_started(), pos=pos)
                        t_g = time.perf_counter()
                        if fx.nodes is not None:
                            S, N = fx.nodes.shape[:2]
                            key = (view["coarsen"], S, N, None if not view["has_select"] or sel.sel is None else tuple(sel.sel.mask()))
                            if key != gstate["key"]:
                                gstate["key"], gstate["labels"] = key, pointer_labels(view["coarsen"], N, S, sel.sel if view["has_select"] else None)
                                gstate["tracker"] = None if gstate["labels"] is None else GU.MultiPointerTracker(gstate["labels"][0])
                                gstate["sk"] = next((k for k in __import__("kineticcomputing.interface.graph", fromlist=["SKELETONS"]).SKELETONS.values() if k.n == N), None)
                            if gstate["tracker"] is not None:
                                gstate["p"], gstate["u"] = gstate["tracker"](fx.nodes.reshape(-1, 3), None, fx.nodes_ok.reshape(-1), st_now.t)
                                GU.set_flux_drive(fx, gstate["p"] if len(gstate["p"]) else None, gstate["u"], POINTER_ELL)
                                hdiag.set_forces(sphere.r, gstate["tracker"], gstate["p"], gstate["u"], POINTER_ELL, N)
                        else:
                            gstate["p"] = None
                            GU.set_flux_drive(fx, None, gstate["u"], POINTER_ELL)
                        prof.add("gust", time.perf_counter() - t_g)
                    with prof("flux"):
                        fx.step(sphere.dt)
                else:
                    gstate["p"] = None
                    with prof("flux"):
                        fx.tick(st_now, sphere.dt, pos=pos)
                if calib.active and (done := calib.feed(sphere.t, slots_of(inp, sel.sel), fx)) is not None:
                    fb.say("toast", done.summary(), sphere.t, C_OK, dur=10.0)
                    if not args.headless:
                        launcher.save({**saved, **launcher.collect(getattr(inp, "map", None), fx), "selection": sel.save()})
                elif calib.phase == "failed" and calib.error:
                    fb.say("toast", "calibration failed: " + calib.error, sphere.t, C_BAD, dur=6.0)
                    calib.error = ""
                with prof("flux"):
                    fx.felt = fx.force(sphere.r)
                u = fx.felt.copy()  # the wrist mapper's own force is not used: flux is the force model
                src = getattr(inp, "fist_state", None) or FistState()
                fist_now = FistState(src.left or held["clutch"], src.right or held["brake"])
                pg_, bg_ = cb.step(sphere.dt, fist_now)
                if pg_ != 1.0 or bg_ != 0.0:  # clutch fades the pointer force to 0, brake adds damping; (1, 0) leaves u untouched
                    u = cb.force(np.zeros(3), sphere.v, u, pg_, bg_)
            f = u + field.force(sphere.r, sphere.t)
            f = f + cells.force(sphere.r)  # the sphere lives on the plane z = 0: no z force, cell wells in x, y (zero at depth 0)
            f[2] = 0.0
            sphere.step(f)
            sphere.r[2], sphere.v[2] = 0.0, 0.0
            if not loop.used:
                trial.update(sphere)
        raw = input_state(inp)
        state = "lost" if gate.update(sphere.t, raw != "lost", fx.lost_after) else raw if raw != "lost" else "ok"
        if loop.used and not paused and rep is None:
            ev = loop.step(sphere.t, sphere.r, state != "lost")
            if ev in ("acquired", "timeout", "lost"):
                fb.say("result", {"acquired": "REACHED", "timeout": "TIMEOUT", "lost": "TRACKING LOST, trial void"}[ev], sphere.t,
                       C_OK if ev == "acquired" else C_BAD, dur=1.5)
            if loop.done:
                fb.say("toast", f"trials done: {loop.hud()}", sphere.t, C_OK, dur=6.0)
            t_l = time.perf_counter()
            if tlog is not None and (loop.enabled or ev):
                X = m = None
                if has_map:
                    st = slots_of(inp, sel.sel)
                    k = st.first or 0
                    X, m = (st.X[k], st.m[k]) if st.X.size else (None, None)
                theta = {k: getattr(fx, k) for k in TRIAL_THETA}
                tlog.write(frame_record(loop, sphere.t, sphere.r, sphere.v, X, m, theta, ev,
                                        {"select": sel.name, "tracking": "lost" if state == "lost" else "ok", "detected": raw != "lost", "clutch": round(1.0 - cb.clutch.gain, 3), "brake": round(cb.brake.gain, 3), "curl": [round(c, 3) for c in getattr(inp, "curls", (0.0, 0.0))], "hands": hdiag.snapshot(), "slots": getattr(inp, "capacity", 1) if hasattr(inp, "set_capacity") else 1},
                                        cell_fields(cells, cellp, loop, sphere, predictor.status() if has_map else None, view["reach"] or None, (gstate["p"], gstate["u"], view["coarsen"], None if gstate["labels"] is None else gstate["labels"][2]))))
            prof.add("log", time.perf_counter() - t_l)
        if not paused:
            trail.append(sphere.r.copy())
            trail = trail[-180:]
        if trial.done and not loop.used:
            log.append({**trial.result, "target": trial.target.tolist(), "input": name})
            r = trial.result
            fb.say("result", f"REACHED in {r['time_to_acquire']:.1f} s" if r["success"] else f"TIMEOUT, {r['final_distance']:.2f} from the cue",
                   sphere.t, C_OK if r["success"] else C_BAD, dur=2.0)
            trial = new_trial(rng, sphere, cells)
            trial.begin(sphere)
            trail = []
        frame = getattr(inp, "frame", None)
        use_ov = view["overlay"]
        size = screen.get_size()
        clean = view["clean"]
        area = pg.Rect(0, 0, *size) if clean else scene_rect(pg, size, dev)
        rect = area
        absolute = cmap.mode == "absolute" and has_map
        if absolute:  # the canvas takes the image's aspect; the window is letterboxed instead
            cmap.aspect = float(getattr(inp, "aspect", None) or getattr(getattr(inp, "map", None), "aspect", None) or 4 / 3)
            cw, ch = (rect.w, round(rect.w / cmap.aspect)) if rect.w / rect.h < cmap.aspect else (round(rect.h * cmap.aspect), rect.h)
            rect = pg.Rect(rect.x + (rect.w - cw) // 2, rect.y + (rect.h - ch) // 2, cw, ch)
        cam = PlaneCamera(rect.size, canvas=absolute)
        mir = inp.map.mirror if hasattr(inp, "map") else not args.no_mirror
        backdrop = None
        if use_ov and absolute:
            if frame is None:  # no camera: a synthetic image with a ring where the first node in view is
                xy = hand_xy(slots_of(inp, sel.sel))
                frame = synthetic_frame((320, 240), None if xy is None else xy)
            backdrop = map_backdrop(pg, cmap, cam, frame)
        elif use_ov:
            backdrop = backdrop_surface(pg, frame, rect.size, mir) if frame is not None else (backdrop_cache.get(rect.size) or backdrop_cache.setdefault(
                rect.size, synthetic_backdrop(pg, rect.size)))
        # the text that used to sit on the canvas goes into the letterbox bars above and below it when they are tall enough
        lh_bar = font.get_linesize() + 4
        bar_t, bar_b = pg.Rect(area.x, area.y, area.w, rect.y - area.y), pg.Rect(area.x, rect.bottom, area.w, area.bottom - rect.bottom)
        in_bars = absolute and not clean and bar_t.h >= lh_bar and bar_b.h >= lh_bar
        quiet = clean or in_bars
        info = {}
        gm = (cmap, cam) if absolute else (None, None)
        org = None
        if absolute and fx.nodes is not None and fx.nodes_ok is not None and fx.nodes_ok.any():
            org = cam.project([*fx.nodes[fx.nodes_ok][:, :2].mean(axis=0), 0.0])[0]
        def graph_layers(scene):
            info["graph"] = draw_graph(pg, scene, inp, font, sel.sel if view["has_select"] else None, gstate["labels"][0] if view["pointer"] and gstate["labels"] else None, *gm, quiet=quiet)
            info["flux"] = draw_flux(pg, scene, inp, fx, font, org, quiet=quiet)
        def fusion_layer(scene, a=graph_layers if view["graph"] else None):
            if a:
                a(scene)
            info["fusion"] = draw_fusion(pg, scene, inp, font, *gm, quiet=quiet)
        extra = fusion_layer if view["fusion"] and absolute and use_ov and hasattr(inp, "map") else graph_layers if view["graph"] and use_ov and hasattr(inp, "map") else None
        if nodes is not None:
            dots = lambda scene, a=extra: (a(scene) if a else None, [pg.draw.circle(scene, T.SAGE, cam.project(q)[0], 3) for q in nodes])
            extra = dots
        t_p = time.perf_counter()
        if has_map and not paused and view["learn"] != "off":
            predictor.observe_flux(sphere.t, fx, sphere)
        want_cells = view["cells"] != "off"
        if has_map and (view["predict"] != "off" or wlog is not None or want_cells) and (frame_no % PREDICT_EVERY == 0 or pred is None):
            coast, live = predictor.paths(fx, sphere)
            if view["learn"] == "off":
                live = None
            pred = (coast, live) if coast is not None else None
            cellp = None
            if pred is not None:
                cov = lambda path: None if path[1] is None else path[1][-1]
                cellp = (cells.probs(coast[0], cov(coast)), None if live is None else cells.probs(live[0], cov(live)))
            if wlog is not None and not paused and pred is not None:
                wlog.write(sphere.t, *rollview.wind_state(fx, sphere), sphere.r, sphere.v, None if live is None else live[0][:, 0:3],
                           coast[0][:, 0:3], predictor.m.dt if predictor.kind == "tpc" else rollview.DT, predictor.status() if view["learn"] != "off" else {"update": "off"},
                           extra=cell_fields(cells, cellp, loop, sphere))
        prof.add("predict", time.perf_counter() - t_p)
        if has_map and view["predict"] != "off" and pred is not None:
            (cm, cc), live = pred
            lab = f"{rollview.HORIZON:.1f} s"
            def roll(scene, cm=cm, cc=cc, live=live):
                if view["predict"] in ("coast", "both") or live is None:
                    rollview.draw_rollout(pg, scene, cam, cm, cc, rollview.COAST_COLOUR, label=lab if live is None else None, font=font)
                if view["predict"] in ("on", "both") and live is not None:
                    rollview.draw_rollout(pg, scene, cam, live[0], live[1], rollview.PREDICT_COLOUR, label=lab, font=font)
            extra = roll if extra is None else (lambda scene, a=extra: (a(scene), roll(scene)))
        frame_no += 1
        fps = clock.get_fps()
        mode = mode_info(args, inp, fps)
        viz = None
        if has_map:
            f_ref = max(fx.push_gain * 0.3, 1e-6)
            sp = {"f_ref": f_ref, "n": fx.n, "font": font, "efn": fx.energy_at, "e_ref": 0.5 * fx.restoring_pull * f_ref**2,
                  "kind": "1/2 inertia|P|^2 + 1/2 pull|F|^2"}
            viz = (fx.force, sp)
        status = (f"pointers {0 if gstate['p'] is None else len(gstate['p'])} (coarsen {coarsen_label(view['coarsen'], gstate['sk'])})   " if view["pointer"] else "") + (f"learn {view["learn"]} {predictor.kind} ρ(A)={predictor.a:.2f}   " if has_map and view["predict"] != "off" else "") + getattr(inp, "status", "")
        pl = (cells, view["cells"], *(cellp or (None, None)), font, (gstate["p"], view["reach"], None if gstate["tracker"] is None else gstate["tracker"].ids) if has_map and view["pointer"] else None)
        with prof("draw"):
            draw(pg, screen, font, cam, sphere, trial, field, f, trail, log, mode, status, backdrop, rect,
                 title_font, extra, viz, loop, pl, inp, clean, quiet)
        if in_bars:
            lines = [info.get("graph"), info.get("fusion"), info.get("flux")] + (["heat: energy density   arrows: F, colour |F|   slice z = 0 through the sphere"] if viz is not None and viz[1] is not None else [])
            slots_ = [(bar_t, k) for k in range(bar_t.h // lh_bar)] + [(bar_b, k) for k in range(bar_b.h // lh_bar)]
            for line, (bar, k) in zip([x for x in lines if x], slots_):
                screen.blit(font.render(T.fit(font, line, bar.w - 24), True, T.DIM), (bar.x + 12, bar.y + 2 + k * lh_bar))
        if cvm is not None:
            draw_canvas(pg, screen, rect, cvm.canvas, cvm.state.q, cvm.ghost(cb.brake.gain), cvm.hist, minimap=not clean, prints=cvm.prints, now=sphere.t)
            if not clean:
                screen.blit(font.render(T.fit(font, cvm.status, rect.w - 190), True, T.TEXT, T.PANEL), (rect.x + 8, rect.y + 6))
                gesturepanel.draw(pg, screen, font, rect, cvm, sphere.t)
            else:
                screen.blit(font.render(f"cue {cvm.canvas.cue_text}", True, T.TEXT, T.PANEL), (rect.x + 8, rect.y + 6))
        if view["calib"] and hasattr(inp, "draw_pane"):
            pg.draw.rect(screen, T.PANEL, area)
            inp.draw_pane(pg, screen, area, font)
        draw_fist_flags(pg, screen, font, rect, cb.clutch.gain < 1.0, cb.brake.gain > 0.0, clean)
        if calib.active:
            rem = calib.remaining(sphere.t)
            if calib.phase == "countdown":
                draw_banner(pg, screen, fonts, rect, f"STAY STILL  {math.ceil(rem)}", "calibrating: hold still, recording starts next", C_NEUTRAL)
            else:
                draw_banner(pg, screen, fonts, rect, f"RECORDING  {rem:.1f} s", "hold still: velocity noise is measured, nothing is saved but numbers", C_OK,
                            progress=1.0 - rem / calib.seconds)
        elif rcal.active:
            draw_banner(pg, screen, fonts, rect, f"REACH {len(rcal.pts) + 1}/4: {rcal.step}", f"hold your hand at your comfortable {rcal.step.lower()} extreme, then press B (Esc cancels)", C_NEUTRAL)
        elif state == "lost":
            if clean:  # small, at the top, not centred over the canvas
                draw_banner(pg, screen, fonts, pg.Rect(rect.x, rect.y, rect.w, 80), "TRACKING LOST", "", C_BAD)
            else:
                draw_banner(pg, screen, fonts, rect, "TRACKING LOST", "step into view; force decays to zero", C_BAD)
        elif not clean and (res := fb.get("result", sphere.t)) is not None:
            draw_banner(pg, screen, fonts, rect, res[0], "", res[1])
        if paused and not clean:
            draw_banner(pg, screen, fonts, pg.Rect(rect.x, rect.y, rect.w, rect.h // 2), "PAUSED", "P to resume", C_NEUTRAL)
        if (err_ := getattr(getattr(inp, "inner", inp), "take_error", lambda: None)()):
            fb.say("toast", err_, sphere.t, C_BAD, dur=8.0)
        if panel.msg:
            fb.say("toast", panel.msg, sphere.t, dur=3.0)
            panel.msg = ""
        if not clean and (toast := fb.get("toast", sphere.t)) is not None:
            lines = wrap2(font, toast[0], rect.w - 16)  # a long answer wraps upward instead of running off the canvas
            if len(lines) > 1:  # the second line crosses the status row: back it so both stay legible
                pg.draw.rect(screen, (24, 30, 28), (6, size[1] - LEGEND_H - 24 - 18 * (len(lines) - 1) - 2, rect.w - 10, 18 * len(lines) + 2))
            for k_, ln in enumerate(lines):
                screen.blit(font.render(ln, True, toast[1]), (12, size[1] - LEGEND_H - 24 - 18 * (len(lines) - 1 - k_)))
        panel.draw_cmdline(pg, screen, font, 12, size[1] - LEGEND_H - 24)
        if dev and not clean:
            draw_dev(pg, screen, font, inp, f, fps, panel, (mode[0], mode[1]), draw_pill, title_font, prof.stats(), hdiag.lines())
        if panel.help:
            draw_help(pg, screen, fonts, screen.get_rect(), panel.params, panel.page)
        with prof("flip"):
            disp.present()
        prof.frame()
        if args.headless:
            for ts in args.shots:
                if ts not in shots and sphere.t >= ts:
                    pg.image.save(pg.display.get_surface(), str(out / f"kinetic_{ts:04.1f}s.png"))
                    shots.append(ts)
            if sphere.t >= args.seconds:
                running = False
    if not args.headless:
        launcher.save({**saved, **launcher.collect(getattr(inp, "map", None), fx), "selection": sel.save()})
    (out / "trials.json").write_text(json.dumps({"seed": args.seed, "field": args.field, "trials": log, "cue_trials": loop.results}, indent=1))
    if args.profile:
        print(prof.table())
        prof.write(out / "profile.json")
    if tlog is not None:
        tlog.close()
    if wlog is not None:
        wlog.close()
    if tele is not None:
        tele.close()
    if hasattr(inp, "close"):
        inp.close()
    pg.quit()
    reset_fonts()
    return loop.results or log, time.perf_counter() - t_wall


def main(argv=None):
    import sys

    from . import launcher

    argv = sys.argv[1:] if argv is None else list(argv)
    ap = argparse.ArgumentParser(description="Kinetic. No arguments: start menu. --preset hand|pose|avatar|replay sets a "
                                 "sensible session; explicit flags override it.")
    ap.add_argument("--preset", choices=list(launcher.PRESETS), help="; ".join(f"{n}: {d}" for n, (_, d) in launcher.PRESETS.items()))
    ap.add_argument("--select", default=None, metavar="NAME", help="pose nodes that count (WP7.16): all, hands+feet, face-min, face-full, foot, leg-to-hip, hand-torso; "
                    "pose inputs only; the panel toggles node groups")
    ap.add_argument("--graph", action="store_true", help="start with the graph view on")
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--profile", action="store_true", help="print a per-stage frame-time table and write profile.json to --out")
    ap.add_argument("--field", choices=["uniform", "well"], default="uniform")
    ap.add_argument("--pose-live", action="store_true", help="drive the force from the webcam (needs --group camera)")
    ap.add_argument("--face-live", action="store_true", help="drive the flux from your face on the webcam (needs --group camera and data/models/face_landmarker.task)")
    ap.add_argument("--hand-live", action="store_true", help="drive the force from one hand on the webcam (needs --group camera and data/models/hand_landmarker.task)")
    ap.add_argument("--pose-avatar", action="store_true", help="virtual body driven by the keys through the real pose mapper (no camera)")
    ap.add_argument("--avatar-script", default="", help="drive the avatar headless: 'right:1.5-2.5,up:3-4,lost:5-6,reset@7' (implies --pose-avatar; sim seconds; "
                    "holds: right left up down away toward lost; taps: reset recal cue)")
    ap.add_argument("--slots", type=int, default=2, choices=range(1, 5), metavar="S", help="people (--pose-live) or hands (--hand-live) tracked at once, 1 to 4; "
                    "all feed the one shared field (1 keeps the single-person input)")
    ap.add_argument("--jitter", type=float, default=0.0, help="--people-demo: Gaussian detector noise in metres on every node (0.002 is a steady webcam); for calibration demos")
    ap.add_argument("--people-demo", action="store_true", help="no camera: two virtual bodies, the second enters at 1.5 s and leaves at 5 s (script: see --avatar-script)")
    ap.add_argument("--pose-replay", default="", help="pose log path, or 'scripted' for the built-in test motion")
    ap.add_argument("--hold", default="", metavar="SPEC", help="scripted key holds for headless runs: clutch:1.0-2.0,brake:3.0-4.0 (the [ and ] stand-ins for the left and right fist)")
    ap.add_argument("--mode", choices=("sphere", "plane", "canvas"), default="sphere", help="view mode: sphere = the global flux pushes the sphere over the lattice; plane = pointer mode, the hand is a pointer on the hex cells (same as --coarsen top); canvas = the screen is a viewport onto a large canvas, hand motion pans, rotates and zooms it (:mode switches live)")
    ap.add_argument("--source", choices=("hand", "pose", "face"), default=None, help="live input source (same as --hand-live / --pose-live / --face-live; switchable live with :source or the panel row)")
    ap.add_argument("--canvas", action="store_true", help="same as --mode canvas. WP7.22: the screen is a viewport onto a large synthetic canvas of hex cells (words, letters); hand motion pans, rotates and zooms it with inertia; :gesture rec|stop|play|list|match; keys , . rotate and - = zoom")
    ap.add_argument("--telemetry", type=int, nargs="?", const=7077, default=0, metavar="PORT", help="publish numbers-only telemetry on localhost (default port 7077) for the separate sensing panel: uv run --group tui kinetic-tui")
    ap.add_argument("--tui", action="store_true", help="also open the sensing panel (implies --telemetry): a tmux split when inside tmux, else a new terminal window")
    ap.add_argument("--cmd-at", default="", metavar="SPEC", help="panel commands at sim times for headless runs: '1.0=source pose;2.5=blend 0.3'")
    ap.add_argument("--clean", action="store_true", help="start with only the canvas visible (no HUD, legends or panel; H toggles, F fullscreen)")
    ap.add_argument("--mapping", choices=MODES, default=None, help="camera image to plane: absolute = the position in the image decides (default for live inputs), relative = from the wrist at calibration")
    ap.add_argument("--overlay", action="store_true", help="start in the camera-backdrop view (V toggles); the image is the plane z = 0")
    ap.add_argument("--no-mirror", action="store_true", help="do not flip x of the pose input (default: mirrored, like a mirror view)")
    ap.add_argument("--camera", default="0", help="camera(s) for --pose-live / --hand-live / --face-live: device index or a name substring (e.g. rgb, ir, integrated); two separated by a comma (--camera rgb,ir) combine for the hand. The settings panel row `cameras` changes them live")
    ap.add_argument("--blend", type=float, default=0.5, help="two cameras: weight of the second (IR) camera, 0 = first only, 1 = second only (panel row camera_blend, :blend)")
    ap.add_argument("--size", type=lambda v: [int(x) for x in v.lower().split("x")], default=[960, 720], metavar="WxH",
                    help="initial window size; the window is resizable, F11 toggles fullscreen")
    ap.add_argument("--trials", type=int, default=0, metavar="N", help="run N cue trials (a translucent target to steer the sphere onto) and log them to data/trials/ (WP7.4); 0 = off")
    ap.add_argument("--hold-time", type=float, default=0.3, help="seconds the sphere must stay within the cue radius")
    ap.add_argument("--trial-name", default="", help="name part of the trial log file data/trials/<date>-<name>.jsonl (default: the preset)")
    ap.add_argument("--replay-trials", default="", metavar="FILE", help="play a trial log (data/trials/*.jsonl) back in the viewer: logged sphere, cue and nodes")
    ap.add_argument("--predict", choices=("off", "on", "coast", "both"), default="off", help="draw the predicted-motion path (amber) and the coast reference (sage); key O cycles")
    ap.add_argument("--predictor", choices=("tpc", "stub"), default="tpc", help="wind predictor: tpc = WindTPC (Cairn), stub = one-source AR(1) fallback")
    ap.add_argument("--wind-log", default="", metavar="NAME", help="stream wind state, forecasts and the model status to data/wind/NAME.jsonl (needs a flux input)")
    ap.add_argument("--cells", choices=("off", "coast", "predict", "both"), default="both", help="shade cells by p(stop cell): coast (sage), predicted (amber); plane mode")
    ap.add_argument("--cell-labels", default="", metavar="TEXT", help="cell labels: one per character ('abc') or comma separated ('a,b,SPC'); default A-Z and 12 controls")
    ap.add_argument("--coarsen", default="off", metavar="LEVEL", help="pointer mode (WP7.20): coarsen the skeleton graph to this level, one local gust per cluster: N or top (anatomical levels for pose and hand, heavy-edge matching otherwise), anat:N or edge:N to force a method; off (default) = the global flux")
    ap.add_argument("--well-depth", type=float, default=0.0, help="lattice well depth (0 = readout only, the physics is unchanged; try 0.5)")
    ap.add_argument("--calibration", default=None, metavar="FILE", help="saved camera calibration (data/calibration/*.json): hand input with matching cameras then uses the 3D fuser with these poses (HUD: fusion 3D), else the 2D fuser")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seconds", type=float, default=20.0)
    ap.add_argument("--shots", type=float, nargs="*", default=[1.0, 4.0])
    ap.add_argument("--menu", action="store_true", help="open the legacy pygame start menu instead of the TUI-first console")
    ap.add_argument("--out", default="data/kinetic")
    if not argv:
        from kineticcomputing.sonify.tui import main as tui_main

        tui_main([])
        return
    if argv == ["--menu"]:
        picked = launcher.start_menu()
        if picked is None:
            return
        argv = picked
    pre = ap.parse_known_args(argv)[0].preset
    if pre:
        ap.set_defaults(**launcher.PRESETS[pre][0])
    args = ap.parse_args(argv)
    if args.tui and not args.telemetry:
        args.telemetry = 7077
    from . import cameras

    specs = [x for x in str(args.camera).split(",") if x.strip()]
    devs = [] if all(x.strip().isdigit() for x in specs) else cameras.list_devices()
    if args.source:
        args.hand_live, args.pose_live, args.face_live = (args.source == k for k in ("hand", "pose", "face"))
        args.overlay = True
    if args.mode == "canvas":
        args.canvas = True
    elif args.canvas:
        args.mode = "canvas"
    if args.mode == "plane" and args.coarsen == "off":
        args.coarsen = "top"
    args.cameras = [cameras.resolve(x, devs) for x in specs]
    args.camera = args.cameras[0]
    dests = {"--no-mirror": "mirror"}
    args.explicit = {d for f, d in dests.items() if any(a == f or a.startswith(f + "=") for a in argv)}
    log, wall = run(args)
    print(f"{len(log)} trials, wall {wall:.1f} s")


if __name__ == "__main__":
    main()
