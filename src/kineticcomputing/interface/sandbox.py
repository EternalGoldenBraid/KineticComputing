"""Interactive 3D sandbox: a massive sphere in a cube, steered by a force input.

Run (window):    uv run python -m kineticcomputing.interface.sandbox
Run (headless):  uv run python -m kineticcomputing.interface.sandbox --headless --out data/sandbox
Keys: arrows = x/y force, Q/E = depth (z) force, R = new target, Esc = quit.
Inputs: synthetic, keyboard, pose replay, or live webcam (--pose-live). V toggles the camera-overlay view.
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


def draw(pg, surf, font, cam, sphere, trial, field: Field, force, trail, log, label, status="", backdrop=None, marker=None):
    if backdrop is None:
        surf.fill(BG)
    else:
        surf.blit(backdrop, (0, 0))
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
    # target: ring plus a drop line to the floor
    tp, ts, _ = cam.project(trial.target)
    pg.draw.line(surf, (70, 62, 30), tp, cam.project([trial.target[0], -1, trial.target[2]])[0], 1)
    pg.draw.circle(surf, C_TARGET, tp, max(3, int(trial.tol * ts)), 2)
    # trail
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
    d = np.linalg.norm(sphere.r - trial.target)
    lines = [label,
             f"t {sphere.t:5.1f} s   trial {len(log) + 1}   distance to cue {d:4.2f}",
             f"force ({force[0]:+.1f}, {force[1]:+.1f}, {force[2]:+.1f})   speed {np.linalg.norm(sphere.v):.2f}"]
    if log:
        r = log[-1]
        lines.append(f"last: {'reached' if r['success'] else 'timeout'} in {r['time_to_acquire']:.1f} s")
    if status:
        lines.append(status)
    lines.append("arrows: x/y   Q/E: depth   R: new cue   V: view   Esc: quit")
    for k, s in enumerate(lines):
        surf.blit(font.render(s, True, FG if k < len(lines) - 1 else DIM), (12, 10 + 22 * k))


def _make_input(args, pg):
    from .pose_control import AvatarInput, LivePoseInput, PoseToForce, ReplayPoseInput, scripted_motion
    from .pose import read_log

    mapper = PoseToForce(mirror=args.mirror)
    if args.pose_live:
        return LivePoseInput(mapper), "POSE (webcam)"
    if args.pose_replay:
        frames = scripted_motion()[0] if args.pose_replay == "scripted" else read_log(args.pose_replay)[1]
        return ReplayPoseInput(frames, mapper), f"POSE replay ({args.pose_replay})"
    if args.pose_avatar:
        return AvatarInput(pg, mapper), "AVATAR (virtual body)"
    if args.headless:
        return SyntheticInput(), "SYNTHETIC autopilot input"
    return KeyboardInput(pg), "KEYBOARD input"


def run(args):
    if args.headless:
        os.environ["SDL_VIDEODRIVER"] = "dummy"
    import pygame as pg

    pg.init()
    size = (960, 720)
    screen = pg.display.set_mode(size)
    font = pg.font.SysFont("dejavusans", 16)
    cam, ov_cam = Camera(size), OverlayCamera(size)
    overlay = args.overlay or args.pose_live
    rng = np.random.default_rng(args.seed)
    sphere = Sphere()
    field: Field = WellField(np.zeros(3)) if args.field == "well" else UniformField()
    inp, name = _make_input(args, pg)
    dev = hasattr(inp, "map")  # developer panel is on by default for pose inputs
    label = f"{name}  field: {args.field}"
    trial = new_trial(rng, sphere)
    trial.begin(sphere)
    trail, log, shots = [], [], []
    clock, acc, t_wall, running = pg.time.Clock(), 0.0, time.perf_counter(), True
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    f = np.zeros(3)
    while running:
        for e in pg.event.get():
            if e.type == pg.QUIT or (e.type == pg.KEYDOWN and e.key == pg.K_ESCAPE):
                running = False
            if e.type == pg.KEYDOWN and e.key == pg.K_d and hasattr(inp, "map"):
                dev = not dev
            if e.type == pg.KEYDOWN and e.key == pg.K_c and hasattr(inp, "recalibrate"):
                inp.recalibrate()
            if e.type == pg.KEYDOWN and e.key == pg.K_v:
                overlay = not overlay
            if e.type == pg.KEYDOWN and e.key == pg.K_r:
                trial = new_trial(rng, sphere)
                trial.begin(sphere)
        if args.headless:
            n_steps = round(1 / 60 / sphere.dt)
        else:
            acc += clock.tick(60) / 1000.0
            n_steps, acc = int(acc / sphere.dt), acc % sphere.dt
        for _ in range(n_steps):
            u = inp.sample(sphere, trial, sphere.t)
            f = u + field.force(sphere.r, sphere.t)
            sphere.step(f)
            trial.update(sphere)
        trail.append(sphere.r.copy())
        trail = trail[-180:]
        if trial.done:
            log.append({**trial.result, "target": trial.target.tolist(), "input": name})
            trial = new_trial(rng, sphere)
            trial.begin(sphere)
            trail = []
        frame = getattr(inp, "frame", None)
        use_ov = overlay and frame is not None
        wrist = getattr(inp, "wrist_px", None)
        marker = None
        if use_ov and wrist is not None:
            wx = (1 - wrist[0] if args.mirror else wrist[0]) * size[0]
            marker = (int(wx), int(wrist[1] * size[1]))
        draw(pg, screen, font, ov_cam if use_ov else cam, sphere, trial, field, f, trail, log, label,
             getattr(inp, "status", ""), backdrop_surface(pg, frame, size, args.mirror) if use_ov else None, marker)
        if dev:
            from .devpanel import draw_dev

            draw_dev(pg, screen, font, inp, f, clock.get_fps())
        pg.display.flip()
        if args.headless:
            for ts in args.shots:
                if ts not in shots and sphere.t >= ts:
                    pg.image.save(screen, str(out / f"sandbox_{ts:04.1f}s.png"))
                    shots.append(ts)
            if sphere.t >= args.seconds:
                running = False
    (out / "trials.json").write_text(json.dumps({"seed": args.seed, "field": args.field, "trials": log}, indent=1))
    if hasattr(inp, "close"):
        inp.close()
    pg.quit()
    return log, time.perf_counter() - t_wall


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--field", choices=["uniform", "well"], default="uniform")
    ap.add_argument("--pose-live", action="store_true", help="drive the force from the webcam (needs --group camera)")
    ap.add_argument("--pose-avatar", action="store_true", help="virtual body driven by the keys through the real pose mapper (no camera)")
    ap.add_argument("--pose-replay", default="", help="pose log path, or 'scripted' for the built-in test motion")
    ap.add_argument("--overlay", action="store_true", help="start in the camera-overlay view (V toggles); the image is the plane z = 0")
    ap.add_argument("--mirror", action="store_true", help="flip x of the pose input")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seconds", type=float, default=20.0)
    ap.add_argument("--shots", type=float, nargs="*", default=[1.0, 4.0])
    ap.add_argument("--out", default="data/sandbox")
    log, wall = run(ap.parse_args())
    print(f"{len(log)} trials, wall {wall:.1f} s")


if __name__ == "__main__":
    main()
