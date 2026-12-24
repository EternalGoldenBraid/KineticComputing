"""Kinetic: a massive sphere in a cube, steered by your body through the flux field.

Run (window):    uv run kinetic   (or: python -m kineticcomputing.interface.app)
Run (headless):  uv run python -m kineticcomputing.interface.app --headless --out data/kinetic
Keys: arrows = x/y force, Q/E = depth (z) force, Space = reset sphere to the centre and restart the trial,
R = new target, P = pause, C = recalibrate, D = dev panel, V = view, G = graph view, Tab = panel focus (j/k h/l),
: = command line, ? = help, Esc = quit.
Inputs: synthetic, keyboard, pose replay, avatar (--pose-avatar, optional --avatar-script), live webcam (--pose-live, --hand-live, --face-live).
"""

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np

from types import SimpleNamespace

from .adaptview import draw_card
from .fluxview import draw_diff_slice, draw_slice
from .physics import Field, Sphere, Trial, UniformField, WellField

from . import theme as T
from .theme import BG, DIM, TEXT as FG

C_SPHERE, C_TARGET, C_FORCE, C_TRAIL, C_FIELD = T.MIST, T.ACCENT, T.GOLD, T.SAGE, T.LILAC
GAIN = 6.0  # force magnitude for full key deflection


class Camera:
    def __init__(self, size, yaw=0.6, pitch=0.35, dist=4.2, focal=1.8):
        self.w, self.h = size
        self.yaw, self.pitch, self.dist, self.focal = yaw, pitch, dist, focal
        cy, sy, cp, sp = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch)
        ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
        rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
        self.R = rx @ ry

    def project(self, p):
        q = self.R @ np.asarray(p, float)
        z = self.dist + q[2]
        s = self.focal * min(self.w, self.h) / 2 / z
        return (self.w / 2 + s * q[0] * 1.0, self.h / 2 - s * q[1]), s, z


class OverlayCamera:
    """Pinhole at the physical camera: looking along -z from z = dist, so x/y of the volume line up with the image.

    The camera image is the plane z = 0 (the cube cross-section [-1, 1]^2 spans `unit` pixels per half-side);
    points toward the camera (z > 0) appear larger and spread outward, points away shrink toward the centre.
    """

    def __init__(self, size, dist=3.0, unit=0.42):
        self.w, self.h = size
        self.dist, self.unit = dist, unit * size[1]

    def project(self, p):
        p = np.asarray(p, float)
        z = self.dist - p[2]
        s = self.unit * self.dist / z
        return (self.w / 2 + s * p[0], self.h / 2 - s * p[1]), s, z


def backdrop_surface(pg, img_bgr, size, mirror=False, dim=0.55):
    """Camera image as a dimmed pygame surface scaled to the window."""
    import cv2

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
        return GAIN * np.array([k[pg.K_RIGHT] - k[pg.K_LEFT], k[pg.K_UP] - k[pg.K_DOWN], k[pg.K_e] - k[pg.K_q]], float)


class SyntheticInput:
    """Autopilot for tests and headless demos: PD control toward the target. Not a human."""

    def __init__(self, kp=8.0, kd=4.0):
        self.kp, self.kd = kp, kd

    def sample(self, sphere, trial, t):
        f = self.kp * (trial.target - sphere.r) - self.kd * sphere.v
        n = np.linalg.norm(f)
        return f if n <= GAIN else f * GAIN / n


def new_trial(rng, sphere):
    while True:
        tgt = rng.uniform(-0.7, 0.7, 3)
        if np.linalg.norm(tgt - sphere.r) > 0.7:
            return Trial(target=tgt)


HUD_H, LEGEND_H = 128, 28  # text strip above and one quiet key line below the scene, so neither overlaps the cube
LEGEND = "? all keys   Space reset   R cue   P pause   C recal   K calibrate   Tab panel   : command   Esc quit"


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


def draw(pg, surf, font, cam, sphere, trial, field: Field, force, trail, log, mode, status="", backdrop=None,
         rect=None, title_font=None, extra=None, viz=None, loop=None):
    """Scene into `rect` (cam must be sized to it), HUD text above, key legend below. `extra(scene)` draws on top of the scene."""
    rect = rect or surf.get_rect()
    surf.fill(BG)
    scene = surf.subsurface(rect)
    if backdrop is not None:
        scene.blit(backdrop, (0, 0))
    _scene(pg, scene, cam, sphere, trial, field, force, trail, viz, loop)
    if extra is not None:
        extra(scene)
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
    surf.blit(font.render(T.fit(font, tail, rect.width - 24), True, DIM), (12, 64 + 40))
    surf.blit(font.render(T.fit(font, LEGEND, rect.width - 24), True, DIM), (12, surf.get_height() - LEGEND_H + 6))


def _scene(pg, surf, cam, sphere, trial, field, force, trail, viz=None, loop=None):
    c = [np.array([x, y, z]) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]
    edges = [(i, j) for i in range(8) for j in range(i + 1, 8) if np.sum(np.abs(c[i] - c[j])) == 2]
    nearest = min(range(8), key=lambda i: cam.project(c[i])[2])
    for i, j in edges:
        near = nearest in (i, j)
        pg.draw.line(surf, FG if near else DIM, cam.project(c[i])[0], cam.project(c[j])[0], 2 if near else 1)
    for g in np.linspace(-1, 1, 5):  # floor grid at y = -1 for a depth cue
        pg.draw.line(surf, T.FAINT, cam.project([g, -1, -1])[0], cam.project([g, -1, 1])[0], 1)
        pg.draw.line(surf, T.FAINT, cam.project([-1, -1, g])[0], cam.project([1, -1, g])[0], 1)
    if not isinstance(field, UniformField):  # field slice at z = 0
        for gx in np.linspace(-0.8, 0.8, 5):
            for gy in np.linspace(-0.8, 0.8, 5):
                p = np.array([gx, gy, 0.0])
                a, _, _ = cam.project(p)
                b, _, _ = cam.project(p + 0.05 * field.force(p, sphere.t))
                pg.draw.line(surf, C_FIELD, a, b, 2)
    if viz is not None:  # the force field: dense slice with heatmap (spatial) or a 5x5 arrow slice (uniform)
        fn, spatial = viz
        if spatial is not None and "diff" in spatial:
            draw_diff_slice(pg, surf, cam, fn, spatial["diff"][0], spatial["axis"], sphere.r[spatial["axis"]], spatial["diff"][1], spatial["n"], spatial["font"])
        elif spatial is None:
            for gx in np.linspace(-0.8, 0.8, 5):
                for gy in np.linspace(-0.8, 0.8, 5):
                    p = np.array([gx, gy, sphere.r[2]])
                    F = fn(p)
                    n = np.linalg.norm(F)
                    if n > 1e-6:
                        a, _, _ = cam.project(p)
                        b, _, _ = cam.project(p + F * min(0.1, 0.3 / n))
                        pg.draw.line(surf, C_FIELD, a, b, 2)
                        pg.draw.circle(surf, C_FIELD, b, 2)
        else:
            draw_slice(pg, surf, cam, fn, spatial["axis"], sphere.r[spatial["axis"]], spatial["f_ref"], spatial["n"], spatial["font"],
                       **{k: spatial[k] for k in ("efn", "e_ref", "kind") if k in spatial})
    # target: ring plus a drop line to the floor
    cue, tol, show = (loop.cue, loop.radius, loop.cue_visible) if loop is not None and loop.used else (trial.target, trial.tol, True)
    if show:  # a small translucent amber sphere; it exerts no force
        tp, ts, _ = cam.project(cue)
        rad = max(3, int(tol * ts))
        pg.draw.line(surf, T.BARK, tp, cam.project([cue[0], -1, cue[2]])[0], 1)
        glass = pg.Surface((2 * rad + 2, 2 * rad + 2), pg.SRCALPHA)
        pg.draw.circle(glass, (*C_TARGET, 70), (rad + 1, rad + 1), rad)
        surf.blit(glass, (tp[0] - rad - 1, tp[1] - rad - 1))
        pg.draw.circle(surf, C_TARGET, tp, rad, 2)
    pts = [cam.project(p)[0] for p in trail]
    if len(pts) > 1:
        pg.draw.lines(surf, T.SAGE, False, pts, 2)
    # shadow on floor, then sphere (size encodes depth)
    sh, ss, _ = cam.project([sphere.r[0], -1, sphere.r[2]])
    pg.draw.ellipse(surf, T.PANEL, (sh[0] - sphere.radius * ss, sh[1] - sphere.radius * ss * 0.35,
                                        2 * sphere.radius * ss, 0.7 * sphere.radius * ss))
    sp, ssz, _ = cam.project(sphere.r)
    pg.draw.circle(surf, C_SPHERE, sp, max(3, int(sphere.radius * ssz)))
    if np.linalg.norm(force) > 1e-6:
        tip, _, _ = cam.project(sphere.r + 0.15 * force)
        pg.draw.line(surf, C_FORCE, sp, tip, 3)
        pg.draw.circle(surf, C_FORCE, tip, 4)


def draw_ghost(pg, surf, cam, shadow):
    """The baseline sphere: a cool sage ring, so its distance from the real sphere is the effect of adaptation."""
    p, s, _ = cam.project(shadow.sphere.r)
    pg.draw.circle(surf, T.SAGE, p, max(3, int(shadow.sphere.radius * s)), 2)
    q, _, _ = cam.project(shadow.sphere.r + 0.0)
    pg.draw.circle(surf, T.SAGE, q, 2)


def _make_input(args, pg, reach=None):
    from .pose_control import AvatarInput, LivePoseInput, PoseToForce, ReplayPoseInput, scripted_motion
    from .pose import read_log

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

        return HandLiveInput(mirror=not args.no_mirror, camera=args.camera), "HAND (webcam, MediaPipe hand)"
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
    from .devpanel import C_BAD, C_NEUTRAL, C_OK, Feedback, draw_banner, draw_dev, input_state
    from .fluxview import AXES
    from .graphview import draw_flux, draw_graph
    from .selectstate import SelectState
    from .slotstate import slots_of

    pg.init()
    from .display import Display

    disp = Display(pg, tuple(args.size))
    screen = disp.canvas
    font = pg.font.SysFont("dejavusans", 16)
    fonts = (pg.font.SysFont("dejavusans", 30, bold=True), pg.font.SysFont("dejavusans", 18))
    view = {"overlay": args.overlay or args.pose_live or args.hand_live or args.face_live, "graph": bool(getattr(args, "graph", False)),
            "rollout": args.rollout, "adapt": "on" if args.adapt != "off" else "off", "ghost": False, "diff": False}
    rng = np.random.default_rng(args.seed)
    sphere = Sphere()
    from .adapt import Adapter

    adapter = Adapter(args.adapt)
    from .shadow import Shadow, anisotropy, field_effect, summary as shadow_summary

    shadow, effect, aniso = Shadow(), 0.0, 1.0
    field: Field = WellField(np.zeros(3)) if args.field == "well" else UniformField()
    from .trials import ReachScript, TrialLoop

    loop = TrialLoop(n=args.trials, radius=args.cue_radius, hold=args.hold_time, seed=args.seed)
    reach = None
    if args.trials and args.pose_avatar and not args.avatar_script and args.headless:
        reach = ReachScript(loop, sphere)  # the synthetic user reaches for each cue, so the loop runs without a camera
    inp, name = _make_input(args, pg, reach)
    view.update(mouth=False, has_mouth=hasattr(inp, "mouth_open"), has_slots=hasattr(inp, "set_capacity"), slots=args.slots)
    fx = Flux()
    from .calibrate import Calibration

    calib = Calibration()
    explicit = getattr(args, "explicit", ())
    saved = {} if args.headless else launcher.load()
    launcher.apply_saved(saved, getattr(inp, "map", None), fx, explicit)
    if args.dynamics:
        fx.dynamics = args.dynamics
    if reach is not None:
        fx.substrate = "uniform"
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
    dev = hasattr(inp, "map")  # developer panel is on by default for pose inputs
    title_font = pg.font.SysFont("dejavusans", 20, bold=True)
    trial = new_trial(rng, sphere)
    trial.begin(sphere)
    trail, log, shots = [], [], []
    from .trials import TrialLoop, TrialLog, frame_record, log_path

    tlog = None
    clock, acc, t_wall, running, paused = pg.time.Clock(), 0.0, time.perf_counter(), True, False
    fb = Feedback()
    from . import rollview

    pred, frame_no, nodes = None, 0, None
    adapt_events = []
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
        if key == "adapt":
            fb.say("toast", adapter.command({"frozen": "freeze"}.get(value, value), fx, sphere), sphere.t, C_NEUTRAL, dur=2.0)
            view["adapt"] = {"on": "on", "frozen": "frozen"}.get(adapter.state, "off")
            return
        view[key] = value
        if key in ("ghost", "diff"):
            want = value or (view["diff"] if key == "ghost" else False) or (view["ghost"] if key == "diff" else False)
            if key == "diff" and value:
                view["ghost"] = True
            if view["ghost"] and not shadow.on and hasattr(inp, "map"):
                if adapter.theta0 is None:
                    adapter.command("baseline", fx, sphere)
                shadow.enable(fx, sphere)
            elif not view["ghost"]:
                shadow.disable()
                view["diff"] = False
            if key == "ghost" and not value:
                view["diff"] = False
            if not hasattr(inp, "map"):
                view["ghost"] = view["diff"] = False
        if key == "trials":
            trials_on(value)
        if key == "slots":
            inp.set_capacity(value)
            fb.say("toast", f"tracking {value} slot(s), restarted", sphere.t, C_NEUTRAL)
        if key == "graph" and value and hasattr(inp, "map"):
            view["overlay"] = True  # the graph lives in image space
        if key == "overlay" and not value:
            view["graph"] = False

    def act(name):
        nonlocal trial, trail, paused, running
        if name == "quit":
            running = False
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
        elif name == "pause":
            paused = not paused
            fb.say("toast", "paused" if paused else "resumed", sphere.t, dur=1.5)
        elif name == "recal" and hasattr(inp, "recalibrate"):
            inp.recalibrate()
            fb.say("toast", "reset: pose normalisation re-anchored", sphere.t, C_NEUTRAL)
        elif name == "diff":
            set_view("diff", not view["diff"])
            fb.say("toast", "field difference " + ("on: adapted - baseline" if view["diff"] else "off"), sphere.t, C_NEUTRAL, dur=1.5)
        elif name == "rollout":
            view["rollout"] = {"off": "held", "held": "coast", "coast": "off"}[view["rollout"]]
            fb.say("toast", f"rollout {view['rollout']}", sphere.t, dur=1.5)
        elif name == "trial":
            trials_on(not loop.enabled)
        elif name == "reset":  # sphere to the centre, same cue, fresh trial clock; physics itself is untouched
            sphere.r, sphere.v, trail = np.zeros(3), np.zeros(3), []
            loop.restart_cue(sphere.t)
            trial = Trial(target=trial.target)
            trial.begin(sphere)
            fb.say("toast", "sphere reset to the centre, trial restarted", sphere.t, C_OK)
        elif name == "cue" and loop.used:
            loop.skip(sphere.t)
            fb.say("toast", "trial skipped", sphere.t)
        elif name == "cue":
            trial = new_trial(rng, sphere)
            trial.begin(sphere)
            fb.say("toast", "new cue", sphere.t)
        return True

    def mode_text(_):
        t, _, d = mode_info(args, inp, clock.get_fps())
        return f"{t}: {d}"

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

    def cmd_rollout(a):
        v = {"on": "held"}.get(a[0], a[0]) if a else ""
        if v not in ("off", "held", "coast"):
            return f"usage: rollout held|coast|off   (now {view['rollout']})"
        view["rollout"] = v
        return f"rollout {v}"

    def cmd_view(key):
        def run_(a):
            if a and a[0] in ("on", "off"):
                set_view(key, a[0] == "on")
            return f"{key} {'on' if view[key] else 'off'}" + ("" if hasattr(inp, "map") else " (needs a flux input)")
        return run_

    def cmd_adapt(a):
        if a and a[0] in ("on", "off", "freeze", "reset", "baseline"):
            try:
                if a[0] == "on":
                    import torch  # noqa: F401
            except ImportError:
                return "adapt needs torch: uv sync --all-groups"
            msg = adapter.command(a[0], fx, sphere)
            view["adapt"] = adapter.state
            return msg
        return f"usage: adapt on|off|freeze|reset|baseline   ({adapter.state}, {adapter.mode})"

    def cmd_theta(a):
        from . import thetastore

        if a and a[0] == "list":
            return "saved: " + (", ".join(thetastore.names()) or "none")
        if len(a) != 2 or a[0] not in ("save", "load"):
            return "usage: theta save NAME | load NAME[@version] | list"
        if a[0] == "save":
            return f"saved {thetastore.save(a[1], launcher.collect(getattr(inp, 'map', None), fx))}"
        launcher.apply_saved(thetastore.load(a[1]), getattr(inp, "map", None), fx)
        return f"loaded {a[1]}"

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

    actions.update(select=cmd_select, group=cmd_group, trial=cmd_trial, rollout=cmd_rollout, theta=cmd_theta, adapt=cmd_adapt, ghost=cmd_view("ghost"), diff=cmd_view("diff"))
    for key in ("diff", "ghost"):
        if getattr(args, key, False):
            set_view(key, True)
    panel = ControlPanel(build_params(getattr(inp, "map", None), view, lambda: act("recal"), set_view, fx, loop), actions)
    keymap = {pg.K_f: "diff", pg.K_SPACE: "reset", pg.K_r: "cue", pg.K_p: "pause", pg.K_c: "recal", pg.K_g: "graph", pg.K_k: "calibrate", pg.K_t: "trial", pg.K_n: "cue", pg.K_o: "rollout"}
    if args.trials:
        trials_on(True)
    while running:
        for e in pg.event.get():
            if disp.handle(e):
                screen = disp.canvas
                continue
            if panel.handle(pg, e):
                continue
            if e.type == pg.QUIT or (e.type == pg.KEYDOWN and e.key == pg.K_ESCAPE):
                running = False
            if e.type == pg.KEYDOWN and e.key == pg.K_d and hasattr(inp, "map"):
                dev = not dev
            if e.type == pg.KEYDOWN and e.key == pg.K_v:
                set_view("overlay", not view["overlay"])
            if e.type == pg.KEYDOWN and e.key in keymap:
                act(keymap[e.key])
        for tap in script.due(sphere.t) if script else ():
            act(tap)
        if args.headless:
            n_steps = round(1 / 60 / sphere.dt)
        else:
            acc += clock.tick(60) / 1000.0
            n_steps, acc = int(acc / sphere.dt), acc % sphere.dt
        has_map = hasattr(inp, "map")
        if rep is not None and not paused:  # play a trial log back: the logged sphere, cue and nodes replace the simulation
            rec = next(rep, None)
            if rec is None:
                running = False
            else:
                sphere.t, sphere.r, sphere.v = rec["t"], np.array(rec["r"]), np.array(rec["v"])
                loop.cue, loop.index = np.array(rec["cue"]), rec["trial"]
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
                st_ = slots_of(inp, sel.sel)
                if shadow.on and adapter.theta0 is not None:
                    started = st_.take_started() if st_.n_seen != fx._seen else ()
                    fx.tick(SimpleNamespace(n_seen=st_.n_seen, X=st_.X, m=st_.m, t=st_.t, mirror=st_.mirror, full=st_.full, take_started=lambda s=started: s), sphere.dt)
                    shadow.tick(fx, st_, started, sphere.dt, field, adapter.theta0)
                else:
                    fx.tick(st_, sphere.dt)
                if calib.active and (done := calib.feed(sphere.t, slots_of(inp, sel.sel), fx)) is not None:
                    fb.say("toast", done.summary(), sphere.t, C_OK, dur=10.0)
                    if not args.headless:
                        launcher.save({**saved, **launcher.collect(getattr(inp, "map", None), fx), "selection": sel.save()})
                elif calib.phase == "failed" and calib.error:
                    fb.say("toast", "calibration failed: " + calib.error, sphere.t, C_BAD, dur=6.0)
                    calib.error = ""
                fx.felt = fx.force(sphere.r)
                u = fx.felt.copy()  # the wrist mapper's own force is not used: flux is the force model
            f = u + field.force(sphere.r, sphere.t)
            sphere.step(f)
            if shadow.on:
                shadow.track(sphere)
            if not loop.used:
                trial.update(sphere)
        state = input_state(inp)
        if loop.used and not paused and rep is None:
            ev = loop.step(sphere.t, sphere.r, state != "lost")
            if shadow.on and ev == "cue_on":
                shadow.begin(sphere, loop.cue, loop.radius, loop.hold, loop.index)
            if shadow.on and ev in ("acquired", "timeout", "lost"):
                row = shadow.finish()
                if row is not None and ev != "lost":
                    fb.say("toast", shadow_summary(row), sphere.t, C_NEUTRAL, dur=6.0)
            if has_map and adapter.state != "off":
                note = adapter.update(fx, sphere, loop, state != "lost", calib.active)
                view["adapt"] = adapter.state
                if note:
                    fb.say("toast", "adaptation " + note, sphere.t, C_BAD, dur=5.0)
                    adapt_events.append({"t": round(sphere.t, 2), "event": note})
            if ev in ("acquired", "timeout", "lost"):
                fb.say("result", {"acquired": "REACHED", "timeout": "TIMEOUT", "lost": "TRACKING LOST, trial void"}[ev], sphere.t,
                       C_OK if ev == "acquired" else C_BAD, dur=1.5)
            if loop.done:
                fb.say("toast", f"trials done: {loop.hud()}", sphere.t, C_OK, dur=6.0)
            if tlog is not None and (loop.enabled or ev):
                X = m = None
                if has_map:
                    st = slots_of(inp, sel.sel)
                    k = st.first or 0
                    X, m = (st.X[k], st.m[k]) if st.X.size else (None, None)
                theta = {"rho": fx.rho, "gamma_s": fx.gamma_s, "k_s": fx.k_s, "c": fx.c, "kappa": fx.kappa, "sigma": fx.sigma}
                tlog.write(frame_record(loop, sphere.t, sphere.r, sphere.v, X, m, theta, ev,
                                        {"dynamics": fx.dynamics, "adapt": adapter.state, "select": sel.name, "slots": getattr(inp, "capacity", 1) if hasattr(inp, "set_capacity") else 1}))
        if not paused:
            trail.append(sphere.r.copy())
            trail = trail[-180:]
        if trial.done and not loop.used:
            log.append({**trial.result, "target": trial.target.tolist(), "input": name})
            r = trial.result
            fb.say("result", f"REACHED in {r['time_to_acquire']:.1f} s" if r["success"] else f"TIMEOUT, {r['final_distance']:.2f} from the cue",
                   sphere.t, C_OK if r["success"] else C_BAD, dur=2.0)
            trial = new_trial(rng, sphere)
            trial.begin(sphere)
            trail = []
        frame = getattr(inp, "frame", None)
        use_ov = view["overlay"]
        size = screen.get_size()
        rect = scene_rect(pg, size, dev)
        cam = OverlayCamera(rect.size) if use_ov else Camera(rect.size, dist=4.0)
        mir = inp.map.mirror if hasattr(inp, "map") else not args.no_mirror
        backdrop = None
        if use_ov:
            backdrop = backdrop_surface(pg, frame, rect.size, mir) if frame is not None else backdrop_cache.setdefault(
                rect.size, synthetic_backdrop(pg, rect.size))
        extra = (lambda scene: (draw_graph(pg, scene, inp, font, sel.sel if view["has_select"] else None), draw_flux(pg, scene, inp, fx, font))) \
            if view["graph"] and use_ov and hasattr(inp, "map") else None
        pred_loss = None
        if nodes is not None:
            dots = lambda scene, a=extra: (a(scene) if a else None, [pg.draw.circle(scene, T.SAGE, cam.project(q)[0], 3) for q in nodes])
            extra = dots
        if has_map and view["rollout"] != "off":
            if frame_no % 3 == 0 or pred is None:
                pred = rollview.predict_path(fx, sphere, view["rollout"], loop.cue if loop.cue_visible else None)
            means, covs, pred_loss = pred
            col = rollview.MODE_COLOUR[view["rollout"]]
            roll = lambda scene: rollview.draw_rollout(pg, scene, cam, means, covs, col)
            extra = roll if extra is None else (lambda scene, a=extra: (a(scene), roll(scene)))
        frame_no += 1
        fps = clock.get_fps()
        mode = mode_info(args, inp, fps)
        viz = None
        if shadow.on and has_map and frame_no % 6 == 0:
            effect, aniso = field_effect(fx, shadow.fx), anisotropy(fx, sphere.r)
        if has_map:
            sp = None
            if fx.substrate == "spatial":
                sp = {"axis": AXES.index(fx.slice), "f_ref": max(fx.kappa * fx.tau_s * 0.5, 1e-6), "n": fx.n, "font": font}
                if fx.dynamics == "second" and fx.rho > 0:  # kinetic + restoring energy of the medium
                    sp.update(efn=fx.energy_at, e_ref=0.5 * fx.k_s * sp["f_ref"] ** 2, kind="1/2 rho|P|^2 + 1/2 k|F|^2")
            if view["diff"] and shadow.on:
                sp = sp or {"axis": AXES.index(fx.slice), "f_ref": max(fx.kappa * fx.tau_s * 0.5, 1e-6), "n": fx.n, "font": font}
                sp["diff"] = (shadow.fx.force, 0.25 * sp["f_ref"])
            viz = (fx.force, sp)
        if has_map and (shadow.on or adapter.state != "off"):
            prev = extra
            gh = lambda scene, a=prev: (a(scene) if a else None, draw_ghost(pg, scene, cam, shadow) if shadow.on else None,
                                        draw_card(pg, scene, font, adapter, fx, shadow if shadow.on else None, effect, aniso))
            extra = gh
        status = (f"effect {100 * effect:.0f}%   " if shadow.on else "") + (adapter.badge(fx) + "   " if has_map and adapter.state != "off" else "") + (f"pred loss {pred_loss:.0f}   " if pred_loss is not None else "") + getattr(inp, "status", "")
        draw(pg, screen, font, cam, sphere, trial, field, f, trail, log, mode, status, backdrop, rect,
             title_font, extra, viz, loop)
        if calib.active:
            rem = calib.remaining(sphere.t)
            if calib.phase == "countdown":
                draw_banner(pg, screen, fonts, rect, f"STAY STILL  {math.ceil(rem)}", "calibrating: hold still, recording starts next", C_NEUTRAL)
            else:
                draw_banner(pg, screen, fonts, rect, f"RECORDING  {rem:.1f} s", "hold still: velocity noise is measured, nothing is saved but numbers", C_OK,
                            progress=1.0 - rem / calib.seconds)
        elif state == "lost":
            draw_banner(pg, screen, fonts, rect, "TRACKING LOST", "step into view; force decays to zero", C_BAD)
        elif (res := fb.get("result", sphere.t)) is not None:
            draw_banner(pg, screen, fonts, rect, res[0], "", res[1])
        if paused:
            draw_banner(pg, screen, fonts, pg.Rect(rect.x, rect.y, rect.w, rect.h // 2), "PAUSED", "P to resume", C_NEUTRAL)
        if panel.msg:
            fb.say("toast", panel.msg, sphere.t, dur=3.0)
            panel.msg = ""
        if (toast := fb.get("toast", sphere.t)) is not None:
            screen.blit(font.render(toast[0], True, toast[1]), (12, size[1] - LEGEND_H - 24))
        panel.draw_cmdline(pg, screen, font, 12, size[1] - LEGEND_H - 24)
        if dev:
            draw_dev(pg, screen, font, inp, f, fps, panel, (mode[0], mode[1]), draw_pill, title_font)
        if panel.help:
            draw_help(pg, screen, fonts, screen.get_rect(), panel.params, panel.page)
        disp.present()
        if args.headless:
            for ts in args.shots:
                if ts not in shots and sphere.t >= ts:
                    pg.image.save(pg.display.get_surface(), str(out / f"kinetic_{ts:04.1f}s.png"))
                    shots.append(ts)
            if sphere.t >= args.seconds:
                running = False
    if not args.headless:
        launcher.save({**saved, **launcher.collect(getattr(inp, "map", None), fx), "selection": sel.save()})
    (out / "trials.json").write_text(json.dumps({"seed": args.seed, "field": args.field, "trials": log, "cue_trials": loop.results, "adapt": {"mode": adapter.mode, "state": adapter.state, "events": adapt_events,
                                                                                                                  "drift_pct": adapter.drift(fx) if adapter.theta0 else {}, "loss_start_per_trial": adapter.history}}, indent=1))
    if tlog is not None:
        tlog.close()
    if hasattr(inp, "close"):
        inp.close()
    pg.quit()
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
    ap.add_argument("--field", choices=["uniform", "well"], default="uniform")
    ap.add_argument("--pose-live", action="store_true", help="drive the force from the webcam (needs --group camera)")
    ap.add_argument("--face-live", action="store_true", help="drive the flux from your face on the webcam (needs --group camera and data/models/face_landmarker.task)")
    ap.add_argument("--hand-live", action="store_true", help="drive the force from one hand on the webcam (needs --group camera and data/models/hand_landmarker.task)")
    ap.add_argument("--pose-avatar", action="store_true", help="virtual body driven by the keys through the real pose mapper (no camera)")
    ap.add_argument("--avatar-script", default="", help="drive the avatar headless: 'right:1.5-2.5,up:3-4,lost:5-6,reset@7' (implies --pose-avatar; sim seconds; "
                    "holds: right left up down away toward lost; taps: reset recal cue)")
    ap.add_argument("--slots", type=int, default=2, choices=range(1, 5), metavar="S", help="people (--pose-live) or hands (--hand-live) tracked at once, 1 to 4; "
                    "all feed the one shared field (1 keeps the single-person input)")
    ap.add_argument("--dynamics", choices=("first", "second"), default=None, help="substrate law: first = decaying field, second = medium with inertia (default, remembered)")
    ap.add_argument("--jitter", type=float, default=0.0, help="--people-demo: Gaussian detector noise in metres on every node (0.002 is a steady webcam); for calibration demos")
    ap.add_argument("--people-demo", action="store_true", help="no camera: two virtual bodies, the second enters at 1.5 s and leaves at 5 s (script: see --avatar-script)")
    ap.add_argument("--pose-replay", default="", help="pose log path, or 'scripted' for the built-in test motion")
    ap.add_argument("--overlay", action="store_true", help="start in the camera-overlay view (V toggles); the image is the plane z = 0")
    ap.add_argument("--no-mirror", action="store_true", help="do not flip x of the pose input (default: mirrored, like a mirror view)")
    ap.add_argument("--camera", default="0", help="camera for --pose-live / --hand-live / --face-live: device index or a name substring (e.g. rgb, ir, integrated)")
    ap.add_argument("--size", type=lambda v: [int(x) for x in v.lower().split("x")], default=[960, 720], metavar="WxH",
                    help="initial window size; the window is resizable, F11 toggles fullscreen")
    ap.add_argument("--trials", type=int, default=0, metavar="N", help="run N cue trials (a translucent target to steer the sphere onto) and log them to data/trials/ (WP7.4); 0 = off")
    ap.add_argument("--cue-radius", type=float, default=0.15, help="the sphere must come within this distance of the cue (cube half-sides)")
    ap.add_argument("--hold-time", type=float, default=0.3, help="seconds the sphere must stay within the cue radius")
    ap.add_argument("--trial-name", default="", help="name part of the trial log file data/trials/<date>-<name>.jsonl (default: the preset)")
    ap.add_argument("--replay-trials", default="", metavar="FILE", help="play a trial log (data/trials/*.jsonl) back in the viewer: logged sphere, cue and nodes")
    ap.add_argument("--adapt", choices=("off", "pc", "bptt"), default="off", help="online adaptation of the substrate parameters during cue approaches (needs torch: uv sync --all-groups)")
    ap.add_argument("--ghost", action="store_true", help="draw the baseline (theta0) sphere beside the real one")
    ap.add_argument("--diff", action="store_true", help="start in the field difference view (adapted - baseline; implies --ghost)")
    ap.add_argument("--rollout", choices=("off", "held", "coast"), default="off", help="draw the predicted sphere path with a covariance tube (key O)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seconds", type=float, default=20.0)
    ap.add_argument("--shots", type=float, nargs="*", default=[1.0, 4.0])
    ap.add_argument("--out", default="data/kinetic")
    if not argv:
        picked = launcher.start_menu()
        if picked is None:
            return
        argv = ["--preset", picked[0], "--camera", str(picked[1])]
    pre = ap.parse_known_args(argv)[0].preset
    if pre:
        ap.set_defaults(**launcher.PRESETS[pre][0])
    args = ap.parse_args(argv)
    from . import cameras

    args.camera = cameras.resolve(args.camera, [] if str(args.camera).isdigit() else cameras.list_devices())
    dests = {"--no-mirror": "mirror"}
    args.explicit = {d for f, d in dests.items() if any(a == f or a.startswith(f + "=") for a in argv)}
    log, wall = run(args)
    print(f"{len(log)} trials, wall {wall:.1f} s")


if __name__ == "__main__":
    main()
