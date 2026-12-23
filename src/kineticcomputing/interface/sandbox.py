"""Interactive 3D sandbox: a massive sphere in a cube, steered by a force input.

Run (window):    uv run python -m kineticcomputing.interface.sandbox
Run (headless):  uv run python -m kineticcomputing.interface.sandbox --headless --out data/sandbox
Keys: arrows = x/y force, Q/E = depth (z) force, Space = reset sphere to the centre and restart the trial,
R = new target, P = pause, C = recalibrate, D = dev panel, V = view, G = graph view, Tab = panel focus (j/k h/l),
: = command line, ? = help, Esc = quit.
Inputs: synthetic, keyboard, pose replay, avatar (--pose-avatar, optional --avatar-script), live webcam (--pose-live, --hand-live).
"""

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np

from .physics import Field, Sphere, Trial, UniformField, WellField

BG, FG, DIM = (17, 20, 24), (230, 230, 230), (90, 96, 106)
C_HAND = (100, 220, 190)  # the hand's target in attract / repel
C_SPHERE, C_TARGET, C_FORCE, C_TRAIL, C_FIELD = (79, 195, 247), (255, 213, 79), (239, 83, 80), (79, 195, 247), (186, 104, 200)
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


HUD_H, LEGEND_H = 128, 46  # text strip above and key legend below the scene, so neither overlaps the cube
LEGEND = ["arrows x/y  Q/E depth  W/S lift   Space reset   R cue   P pause   C recal",
          "Tab focus panel   : cmd   ? help   G graph   V view   D panel   Esc quit"]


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
        pg.draw.line(surf, (60, 66, 76), (gx, 0), (gx, size[1]), 1)
    for gy in range(0, size[1], 80):
        pg.draw.line(surf, (60, 66, 76), (0, gy), (size[0], gy), 1)
    return surf


def mode_info(args, inp, fps=0.0, ctrl=None):
    """(title, colour, detail line) of the active input: what is driving the sphere, which model and camera, mirror, fps."""
    if args.hand_live:
        title, model, cam = "HAND-LIVE", "MediaPipe hand_landmarker", True
    elif args.pose_live:
        title, model, cam = "POSE-LIVE", "MediaPipe pose_landmarker_lite", True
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
    parts += [f"control {ctrl.mode}"] if (ctrl and m) else []
    parts += [f"{fps:.0f} fps"] + ([f"field {args.field}"] if args.field != "uniform" else [])
    return title, (129, 199, 132) if cam else (255, 213, 79), "  |  ".join(parts)


def draw_pill(pg, surf, font, x, y, title, colour):
    img = font.render(f"INPUT: {title}", True, BG)
    r = pg.Rect(x, y, img.get_width() + 20, img.get_height() + 6)
    pg.draw.rect(surf, colour, r, border_radius=6)
    surf.blit(img, (x + 10, y + 3))
    return r


def draw(pg, surf, font, cam, sphere, trial, field: Field, force, trail, log, mode, status="", backdrop=None, marker=None,
         rect=None, title_font=None, extra=None, viz=None):
    """Scene into `rect` (cam must be sized to it), HUD text above, key legend below. `extra(scene)` draws on top of the scene."""
    rect = rect or surf.get_rect()
    surf.fill(BG)
    scene = surf.subsurface(rect)
    if backdrop is not None:
        scene.blit(backdrop, (0, 0))
    _scene(pg, scene, cam, sphere, trial, field, force, trail, marker, viz)
    if extra is not None:
        extra(scene)
    draw_pill(pg, surf, title_font or font, 12, 6, mode[0], mode[1])
    surf.blit(font.render(mode[2], True, FG), (12, 40))
    d = np.linalg.norm(sphere.r - trial.target)
    lines = [f"t {sphere.t:5.1f} s   trial {len(log) + 1}   distance to cue {d:4.2f}   time left {max(trial.timeout - (sphere.t - trial.t0), 0):3.1f} s",
             f"force ({force[0]:+.1f}, {force[1]:+.1f}, {force[2]:+.1f})   speed {np.linalg.norm(sphere.v):.2f}",
             status]
    if log:
        r = log[-1]
        lines[2] = f"last: {'reached' if r['success'] else 'timeout'} in {r['time_to_acquire']:.1f} s   |   {status}"
    for k, line in enumerate(lines):
        surf.blit(font.render(line, True, FG if k < 2 else DIM), (12, 66 + 20 * k))
    for k, line in enumerate(LEGEND):
        surf.blit(font.render(line, True, DIM), (12, surf.get_height() - LEGEND_H + 4 + 20 * k))


def _scene(pg, surf, cam, sphere, trial, field, force, trail, marker, viz=None):
    if marker is not None:  # the tracked wrist, in image coordinates, so the input is visible
        pg.draw.circle(surf, C_FORCE, marker, 9, 2)
    c = [np.array([x, y, z]) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]
    edges = [(i, j) for i in range(8) for j in range(i + 1, 8) if np.sum(np.abs(c[i] - c[j])) == 2]
    nearest = min(range(8), key=lambda i: cam.project(c[i])[2])
    for i, j in edges:
        near = nearest in (i, j)
        pg.draw.line(surf, FG if near else DIM, cam.project(c[i])[0], cam.project(c[j])[0], 2 if near else 1)
    for g in np.linspace(-1, 1, 5):  # floor grid at y = -1 for a depth cue
        pg.draw.line(surf, (38, 43, 50), cam.project([g, -1, -1])[0], cam.project([g, -1, 1])[0], 1)
        pg.draw.line(surf, (38, 43, 50), cam.project([-1, -1, g])[0], cam.project([1, -1, g])[0], 1)
    if not isinstance(field, UniformField):  # field slice at z = 0
        for gx in np.linspace(-0.8, 0.8, 5):
            for gy in np.linspace(-0.8, 0.8, 5):
                p = np.array([gx, gy, 0.0])
                a, _, _ = cam.project(p)
                b, _, _ = cam.project(p + 0.05 * field.force(p, sphere.t))
                pg.draw.line(surf, C_FIELD, a, b, 2)
    from .fluxview import draw_slice

    if viz is not None:  # the control field on the plane through the sphere, and the hand's target
        fn, hand_target, spatial = viz
        for gx in np.linspace(-0.8, 0.8, 5 if spatial is None else 0):
            for gy in np.linspace(-0.8, 0.8, 5):
                p = np.array([gx, gy, sphere.r[2]])
                F = fn(p)
                n = np.linalg.norm(F)
                if n > 1e-6:
                    a, _, _ = cam.project(p)
                    b, _, _ = cam.project(p + F * min(0.1, 0.3 / n))
                    pg.draw.line(surf, C_FIELD, a, b, 2)
                    pg.draw.circle(surf, C_FIELD, b, 2)
        if hand_target is not None:
            hp, hs, _ = cam.project(hand_target)
            pg.draw.line(surf, (50, 90, 80), hp, cam.project([hand_target[0], -1, hand_target[2]])[0], 1)
            pg.draw.line(surf, C_HAND, (hp[0] - 9, hp[1]), (hp[0] + 9, hp[1]), 2)
            pg.draw.line(surf, C_HAND, (hp[0], hp[1] - 9), (hp[0], hp[1] + 9), 2)
            pg.draw.circle(surf, C_HAND, hp, 6, 2)
    if viz is not None and viz[2] is not None:
        draw_slice(pg, surf, cam, fn, viz[2]["axis"], sphere.r[viz[2]["axis"]], viz[2]["f_ref"], viz[2]["n"], viz[2]["font"])
    # target: ring plus a drop line to the floor
    tp, ts, _ = cam.project(trial.target)
    pg.draw.line(surf, (70, 62, 30), tp, cam.project([trial.target[0], -1, trial.target[2]])[0], 1)
    pg.draw.circle(surf, C_TARGET, tp, max(3, int(trial.tol * ts)), 2)
    pts = [cam.project(p)[0] for p in trail]
    if len(pts) > 1:
        pg.draw.lines(surf, (40, 100, 130), False, pts, 2)
    # shadow on floor, then sphere (size encodes depth)
    sh, ss, _ = cam.project([sphere.r[0], -1, sphere.r[2]])
    pg.draw.ellipse(surf, (30, 36, 44), (sh[0] - sphere.radius * ss, sh[1] - sphere.radius * ss * 0.35,
                                        2 * sphere.radius * ss, 0.7 * sphere.radius * ss))
    sp, ssz, _ = cam.project(sphere.r)
    pg.draw.circle(surf, C_SPHERE, sp, max(3, int(sphere.radius * ssz)))
    if np.linalg.norm(force) > 1e-6:
        tip, _, _ = cam.project(sphere.r + 0.15 * force)
        pg.draw.line(surf, C_FORCE, sp, tip, 3)
        pg.draw.circle(surf, C_FORCE, tip, 4)


def _make_input(args, pg):
    from .pose_control import AvatarInput, LivePoseInput, PoseToForce, ReplayPoseInput, scripted_motion
    from .pose import read_log

    mapper = PoseToForce(mirror=not args.no_mirror)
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

        return AvatarInput(pg, mapper, script=Script(args.avatar_script) if args.avatar_script else None), "AVATAR (virtual body)"
    if args.headless:
        return SyntheticInput(), "SYNTHETIC autopilot input"
    return KeyboardInput(pg), "KEYBOARD input"


def run(args):
    if args.headless:
        os.environ["SDL_VIDEODRIVER"] = "dummy"
    import pygame as pg

    from . import launcher
    from .controlmode import Control
    from .controls import ControlPanel, build_params, draw_help
    from .devpanel import C_BAD, C_NEUTRAL, C_OK, Feedback, draw_banner, draw_dev, input_state
    from .fluxview import AXES
    from .graphview import draw_flux, draw_graph

    pg.init()
    from .display import Display

    disp = Display(pg, tuple(args.size))
    screen = disp.canvas
    font = pg.font.SysFont("dejavusans", 16)
    fonts = (pg.font.SysFont("dejavusans", 30, bold=True), pg.font.SysFont("dejavusans", 18))
    view = {"overlay": args.overlay or args.pose_live or args.hand_live, "graph": bool(getattr(args, "graph", False))}
    rng = np.random.default_rng(args.seed)
    sphere = Sphere()
    field: Field = WellField(np.zeros(3)) if args.field == "well" else UniformField()
    inp, name = _make_input(args, pg)
    ctrl = Control(mode=args.control, k=args.k)
    explicit = getattr(args, "explicit", ())
    saved = {} if args.headless else launcher.load()
    launcher.apply_saved(saved, getattr(inp, "map", None), ctrl, explicit)
    script = getattr(inp, "script", None)
    dev = hasattr(inp, "map")  # developer panel is on by default for pose inputs
    title_font = pg.font.SysFont("dejavusans", 20, bold=True)
    trial = new_trial(rng, sphere)
    trial.begin(sphere)
    trail, log, shots = [], [], []
    clock, acc, t_wall, running, paused = pg.time.Clock(), 0.0, time.perf_counter(), True, False
    fb, was_calibrating = Feedback(), True
    backdrop_cache = {}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    f = np.zeros(3)

    def set_view(key, value):
        view[key] = value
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
        elif name == "pause":
            paused = not paused
            fb.say("toast", "paused" if paused else "resumed", sphere.t, dur=1.5)
        elif name == "recal" and hasattr(inp, "recalibrate"):
            inp.recalibrate()
            fb.say("toast", "recalibrating: hold the hand at rest", sphere.t, C_NEUTRAL)
        elif name == "reset":  # sphere to the centre, same cue, fresh trial clock; physics itself is untouched
            sphere.r, sphere.v, trail = np.zeros(3), np.zeros(3), []
            trial = Trial(target=trial.target)
            trial.begin(sphere)
            fb.say("toast", "sphere reset to the centre, trial restarted", sphere.t, C_OK)
        elif name == "cue":
            trial = new_trial(rng, sphere)
            trial.begin(sphere)
            fb.say("toast", "new cue", sphere.t)
        return True

    def mode_text(_):
        t, _, d = mode_info(args, inp, clock.get_fps(), ctrl)
        return f"{t}: {d}"

    actions = {n: (lambda a, n=n: act(n) or "") for n in ("recal", "reset", "cue", "pause", "quit", "graph")}
    actions["mode"] = mode_text
    panel = ControlPanel(build_params(getattr(inp, "map", None), view, lambda: act("recal"), set_view, ctrl), actions)
    keymap = {pg.K_SPACE: "reset", pg.K_r: "cue", pg.K_p: "pause", pg.K_c: "recal", pg.K_g: "graph"}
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
        ok = input_state(inp) == "ok"
        for _ in range(0 if paused else n_steps):
            u = inp.sample(sphere, trial, sphere.t)
            if has_map:
                if ctrl.mode == "flux":
                    ctrl.flux.tick(inp.map, sphere.dt, (getattr(inp, "graph", None) or (None, None))[1])
                u = ctrl.apply(u, sphere.r, inp.map, ok)[0]
            f = u + field.force(sphere.r, sphere.t)
            sphere.step(f)
            trial.update(sphere)
        if not paused:
            trail.append(sphere.r.copy())
            trail = trail[-180:]
        if trial.done:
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
        marker = None
        wrist = getattr(inp, "wrist_px", None)
        if use_ov and frame is not None and wrist is not None and ctrl.mode != "flux":
            wx = (1 - wrist[0] if mir else wrist[0]) * rect.w
            marker = (int(wx), int(wrist[1] * rect.h))
        backdrop = None
        if use_ov:
            backdrop = backdrop_surface(pg, frame, rect.size, mir) if frame is not None else backdrop_cache.setdefault(
                rect.size, synthetic_backdrop(pg, rect.size))
        extra = (lambda scene: (draw_graph(pg, scene, inp, font, ctrl.mode != "flux"), ctrl.mode == "flux" and draw_flux(pg, scene, inp, ctrl.flux, font))) \
            if view["graph"] and use_ov and hasattr(inp, "map") else None
        fps = clock.get_fps()
        mode = mode_info(args, inp, fps, ctrl)
        viz = None
        if has_map and ctrl.mode == "flux":
            fx = ctrl.flux
            sp = None
            if fx.substrate == "spatial":
                sp = {"axis": AXES.index(fx.slice), "f_ref": max(fx.kappa * fx.tau_s * 0.5, 1e-6), "n": fx.n, "font": font}
            viz = (fx.force, None, sp)
        elif has_map and ctrl.mode != "push" and ok:
            tgt = ctrl.target(inp.map)
            viz = (lambda p: ctrl.apply(None, p, inp.map, True)[0], tgt, None)
        elif has_map and ok:
            u_now = f - field.force(sphere.r, sphere.t)
            viz = (lambda p: u_now, None, None)
        draw(pg, screen, font, cam, sphere, trial, field, f, trail, log, mode, getattr(inp, "status", ""), backdrop, marker, rect,
             title_font, extra, viz)
        state = input_state(inp)
        if ctrl.mode == "flux" and state == "calibrating":
            state = "ok"  # flux has no neutral to set
            was_calibrating = False
        if state == "calibrating":
            was_calibrating = True
        elif state == "ok" and was_calibrating:
            was_calibrating = False
            fb.say("toast", "calibrated: move the hand out of the green box to push", sphere.t, C_OK, dur=3.0)
        if state == "lost":
            draw_banner(pg, screen, fonts, rect, "TRACKING LOST", "step into view; force decays to zero", C_BAD)
        elif state == "calibrating":
            draw_banner(pg, screen, fonts, rect, "CALIBRATING", "hold your hand still at rest", C_NEUTRAL, inp.map.calib_progress)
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
            draw_dev(pg, screen, font, inp, f, fps, panel, (mode[0], mode[1]), draw_pill, title_font, ctrl.mode != "flux")
        if panel.help:
            draw_help(pg, screen, fonts, screen.get_rect())
        disp.present()
        if args.headless:
            for ts in args.shots:
                if ts not in shots and sphere.t >= ts:
                    pg.image.save(pg.display.get_surface(), str(out / f"sandbox_{ts:04.1f}s.png"))
                    shots.append(ts)
            if sphere.t >= args.seconds:
                running = False
    if not args.headless:
        launcher.save({**saved, **launcher.collect(getattr(inp, "map", None), ctrl)})
    (out / "trials.json").write_text(json.dumps({"seed": args.seed, "field": args.field, "trials": log}, indent=1))
    if hasattr(inp, "close"):
        inp.close()
    pg.quit()
    return log, time.perf_counter() - t_wall


def main(argv=None):
    import sys

    from . import launcher

    argv = sys.argv[1:] if argv is None else list(argv)
    ap = argparse.ArgumentParser(description="Kinetic sandbox. No arguments: start menu. --preset hand|pose|avatar|replay sets a "
                                 "sensible session; explicit flags override it.")
    ap.add_argument("--preset", choices=list(launcher.PRESETS), help="; ".join(f"{n}: {d}" for n, (_, d) in launcher.PRESETS.items()))
    ap.add_argument("--graph", action="store_true", help="start with the graph view on")
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--field", choices=["uniform", "well"], default="uniform")
    ap.add_argument("--pose-live", action="store_true", help="drive the force from the webcam (needs --group camera)")
    ap.add_argument("--hand-live", action="store_true", help="drive the force from one hand on the webcam (needs --group camera and data/models/hand_landmarker.task)")
    ap.add_argument("--pose-avatar", action="store_true", help="virtual body driven by the keys through the real pose mapper (no camera)")
    ap.add_argument("--avatar-script", default="", help="drive the avatar headless: 'right:1.5-2.5,up:3-4,lost:5-6,reset@7' (implies --pose-avatar; sim seconds; "
                    "holds: right left up down away toward lost; taps: reset recal cue)")
    ap.add_argument("--pose-replay", default="", help="pose log path, or 'scripted' for the built-in test motion")
    ap.add_argument("--overlay", action="store_true", help="start in the camera-overlay view (V toggles); the image is the plane z = 0")
    ap.add_argument("--no-mirror", action="store_true", help="do not flip x of the pose input (default: mirrored, like a mirror view)")
    ap.add_argument("--camera", default="0", help="camera for --pose-live / --hand-live: device index or a name substring (e.g. rgb, ir, integrated)")
    ap.add_argument("--control", choices=("push", "attract", "repel", "flux"), default="push",
                    help="push: hand offset is a force; attract/repel: hand offset places a target, F = -/+ k (r - target); "
                    "flux: whole-pose mean velocity drives a decaying uniform force (WP7.13)")
    ap.add_argument("--k", type=float, default=4.0, help="stiffness for attract / repel")
    ap.add_argument("--size", type=lambda v: [int(x) for x in v.lower().split("x")], default=[960, 720], metavar="WxH",
                    help="initial window size; the window is resizable, F11 toggles fullscreen")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seconds", type=float, default=20.0)
    ap.add_argument("--shots", type=float, nargs="*", default=[1.0, 4.0])
    ap.add_argument("--out", default="data/sandbox")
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
    dests = {"--control": "mode", "--k": "k", "--no-mirror": "mirror"}
    args.explicit = {d for f, d in dests.items() if any(a == f or a.startswith(f + "=") for a in argv)}
    log, wall = run(args)
    print(f"{len(log)} trials, wall {wall:.1f} s")


if __name__ == "__main__":
    main()
