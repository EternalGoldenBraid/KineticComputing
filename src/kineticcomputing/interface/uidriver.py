"""WP7 UI end-to-end driver: runs the REAL entry points (start menu, camera/calibration screen, the app) in this process under SDL's dummy
drivers, posts key events, steps frames, saves screenshots (PNG) and dumps state.

    def scenario(ui):                       # a generator: `yield n` lets n frames pass
        ui.press("m"); yield 2              # start menu: cycle the view mode
        assert ui.menu.mode == "plane"
        ui.shot("menu_plane")
        ui.press("return"); yield 5         # launch the app (argv from the menu)
        yield from ui.until(lambda: ui.hud, 120)
        ui.quit()                           # the scenario ends; the driver closes whatever is still open

    UIDriver(out_dir).run(lambda: app.main([]), scenario)

What is real: `launcher.start_menu`, `calibview.run_camera_select`, `app.main`, the device enumeration (`cameras.list_devices` with its ioctl
probe, fed by an emulated /dev/video* and V4L2 answers), the Menu, CameraSelect, CairnCalibrator, LiveFeed, MultiCamHandInput and the app loop.
What is synthetic (default): the capture backend. `sources.CameraWorker` becomes `GeoWorker` (a rigid hand cloud moving in 3D, seen by pinhole
cameras at known poses, so calibration can converge) and the menu preview draws a gradient. No camera frame is ever read, saved or shown:
landmarks and numbers only. With KINETIC_REAL_CAMERAS=1 (`real_cameras()`) nothing is replaced and the real devices are used, numbers and
state only; the scenarios then assert on state, not on exact values.

Hooks: `pg.event.get` is one frame boundary (the surface at that moment is the previous frame, so `shot()` sees what a user sees);
screen changes are tracked by wrapping the entry points; instances (Menu, CameraSelect, SwitchInput, ...) are recorded by wrapping `__init__`.
An exception in the app propagates out of `run`; `max_frames` turns a hang into a `DriverTimeout`.
"""

import os
import struct
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

# set before pygame is imported anywhere (the driver may be imported first in a test process)
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

SYNTHETIC_DEVICES = (  # (video index, V4L2 card name, formats): 1 is a metadata node and must be skipped by the probe
    (0, "Integrated RGB", ("MJPG", "YUYV")),
    (1, "Integrated RGB", ("META",)),
    (2, "Integrated IR", ("GREY",)),
    (4, "Logitech C930e", ("MJPG", "YUYV")),
)
SIZE = (640, 480)


def real_cameras() -> bool:
    return os.environ.get("KINETIC_REAL_CAMERAS") == "1"


class DriverTimeout(RuntimeError):
    pass


# ---- synthetic V4L2: /dev/video* and the two ioctls cameras.probe uses -------------------------------------------------------------------

class _FakeFile:
    def __init__(self, path):
        self.path = path

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _fake_open_factory(real_open, table):
    def fake_open(path, *a, **k):
        if str(path) in table:
            return _FakeFile(str(path))
        return real_open(path, *a, **k)

    return fake_open


class _FakeFcntl:
    def __init__(self, table):
        self.table = table

    def ioctl(self, fd, req, buf):
        from . import cameras as C

        name, fmts = self.table[fd.path]
        if req == C.QUERYCAP:
            buf[16:16 + 32] = name.encode().ljust(32, b"\0")[:32]
            capture = "META" not in fmts
            struct.pack_into("II", buf, 84, C.CAP_DEVICE_CAPS, C.CAP_VIDEO_CAPTURE if capture else 0x8000000)
        elif req == C.ENUM_FMT:
            i = struct.unpack_from("I", buf, 0)[0]
            if i >= len(fmts):
                raise OSError("no more formats")
            buf[44:48] = fmts[i].ljust(4).encode()
        else:
            raise OSError(f"unexpected ioctl {req:#x}")


class _FakeCap:
    """The menu preview's capture: a moving gradient (synthetic, 64x48); it is drawn on the screen only, like a real preview."""

    def __init__(self, index):
        self.n = 0

    def isOpened(self):
        return True

    def read(self):
        self.n += 1
        x = np.linspace(0, 255, 64, dtype=np.uint8)[None, :].repeat(48, 0)
        return True, np.stack([x, np.roll(x, self.n, 1), x[::-1]], 2)

    def release(self):
        pass


# ---- synthetic camera backend: a 3D hand seen by calibratable pinhole cameras -------------------------------------------------------------

def pose_for(rank: int):
    """World -> camera pose of the `rank`-th camera: rank 0 is the reference; the others sit 0.3 m apart on x, each turned 10 degrees."""
    from .camgeom import CameraPose, intrinsics

    a = 0.17 * rank
    R = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    return CameraPose(R, np.array([-0.3 * rank, 0.0, 0.02 * rank]), intrinsics(*SIZE))


def hand_cloud(t: float) -> np.ndarray:
    """(21, 3) metres: a hand-sized cloud that translates and turns over time, so calibration sees parallax."""
    k = np.arange(1, 21)
    tmpl = np.column_stack([((k - 1) // 4 - 2) * 0.02 * (1 + 0.3 * ((k - 1) % 4)), -((k - 1) % 4 + 1) * 0.045, 0.01 * ((k - 1) % 4)])
    tmpl = np.vstack([[0.0, 0.0, 0.0], tmpl])
    a, b = 0.6 * np.sin(1.1 * t), 0.4 * np.sin(0.7 * t + 1)
    Ry = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    Rx = np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]])
    c = np.array([0.18 * np.sin(0.9 * t), 0.10 * np.cos(0.6 * t), 0.55 + 0.15 * np.sin(0.5 * t)])
    return tmpl @ (Ry @ Rx).T + c


def room_frame(pose, kind: str, grey: bool = False, wall_z: float = 3.0, seed: int = 7) -> np.ndarray:
    """(480, 640, 3) uint8 view of a wall at z = `wall_z` m through `pose` (world -> camera). 'texture' is a fixed multi-scale colour noise
    painted on the wall (same wall for every camera, so features match across views); 'blank' is one tint with faint sensor noise."""
    import cv2

    w, h = SIZE
    if kind == "blank":
        f = np.full((h, w, 3), (120, 140, 165), np.uint8)
        return np.clip(f + np.random.default_rng(seed).normal(0, 0.7, f.shape), 0, 255).astype(np.uint8)
    def texture(sd):
        rng = np.random.default_rng(sd)
        tex = np.zeros((1024, 1024, 3), np.float32)
        for sigma, amp in ((1.5, 30), (4, 35), (12, 30)):
            n = cv2.GaussianBlur(rng.normal(0, 1, tex.shape).astype(np.float32), (0, 0), sigma)
            tex += amp * n / n.std()
        return np.clip(128 + tex, 0, 255).astype(np.uint8)

    u, v = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    rays = (np.linalg.inv(pose.K) @ np.stack([u.ravel(), v.ravel(), np.ones(u.size)])).T @ pose.R  # world-frame directions
    c = -pose.R.T @ pose.t
    per_m = 300.0  # texture pixels per metre
    # a far wall and a nearer shelf in front of part of it: one plane alone is degenerate for pose (no depth structure, little parallax)
    img, depth = np.zeros((h, w, 3), np.uint8), np.full(h * w, np.inf)
    for z, box, sd in ((wall_z, None, seed), (1.4, (-0.55, 0.25, -0.35, 0.45), seed + 1), (2.2, (0.1, 0.9, -0.4, 0.2), seed + 2)):
        s_ = (z - c[2]) / rays[:, 2]
        X, Y = c[0] + s_ * rays[:, 0], c[1] + s_ * rays[:, 1]
        hit = (s_ > 0) & (s_ < depth)
        if box is not None:
            hit &= (X > box[0]) & (X < box[1]) & (Y > box[2]) & (Y < box[3])
        layer = cv2.remap(texture(sd), (X * per_m + 512).reshape(h, w).astype(np.float32), (Y * per_m + 512).reshape(h, w).astype(np.float32),
                          cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        m = hit.reshape(h, w)
        img[m] = layer[m]
        depth[hit] = s_[hit]
    if grey:
        g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        img = np.repeat(g[..., None], 3, 2)
    return img


class GeoWorker:
    """Replaces `sources.CameraWorker`: same interface (`cam`, `fps`, `mean`, `aspect`, `latest()`, `close()`), landmarks computed from the clock
    at 30 Hz; the grey camera is noisier, less confident and misses every third frame. No thread, no frame."""

    RANK = {}  # video index -> rank, filled from the emulated devices
    ROOM = None  # None | 'texture' | 'blank': what latest_frame shows
    NO_HAND = False  # no hand in view: only the background can calibrate
    LAG = {}  # video index -> seconds the picture trails its stamp (a slow pipeline); the stamp is when the frame was read
    TWO_HANDS = False  # synthetic two-hand mode: two separated 3D hands, swapped order & flipped labels on non-ref cameras

    def __init__(self, cam, t0):
        self.cam, self.t0, self.fps, self.mean, self.aspect = cam, t0, 30.0, 0.15 if cam.grey else 0.4, SIZE[0] / SIZE[1]
        from .intrinsics import guess_intrinsics

        self.pose, self._rng = pose_for(self.RANK.get(cam.index, len(self.RANK))), np.random.default_rng(cam.index)
        self._room = None
        self.pose.K = guess_intrinsics(cam.name, *SIZE)[0]  # the same K the calibrator assumes for this device name

    def latest(self):
        from .hand import HandFrame

        t = time.perf_counter() - self.t0
        n = int(t * 30)
        ts = n / 30
        if n == 0 or self.NO_HAND or (self.cam.grey and n % 3 == 0):
            return n, ts, []
        t_eff = ts - self.LAG.get(self.cam.index, 0.0)
        if self.TWO_HANDS:
            if self.TWO_HANDS == "both_still":
                X0 = hand_cloud(0.0) + np.array([-0.14, 0.0, 0.15])
                X1 = hand_cloud(1.7) + np.array([0.16, 0.04, 0.25])
            elif self.TWO_HANDS == "one_moving":
                X0 = hand_cloud(t_eff) + np.array([-0.14, 0.0, 0.15])
                X1 = hand_cloud(1.7) + np.array([0.16, 0.04, 0.25])
            else:
                X0 = hand_cloud(t_eff) + np.array([-0.14, 0.0, 0.15])
                X1 = hand_cloud(t_eff + 1.7) + np.array([0.16, 0.04, 0.25])
            rank = self.RANK.get(self.cam.index, 0)
            # Non-reference cameras emit [X1, X0] with flipped handedness to stress cross-camera association
            pairs = [(X0, "Left", "Right"), (X1, "Right", "Left")] if rank == 0 else [(X1, "Left", "Right"), (X0, "Right", "Left")]
            out = []
            for k, (X, handed, raw) in enumerate(pairs):
                px = self.pose.project(X)
                if self.cam.grey:
                    px = px + self._rng.normal(0, 0.6, px.shape)
                out.append(HandFrame(ts, X - X[0], np.ones(21), 8.0, px / SIZE, handed, False, k, 0.6 if self.cam.grey else 0.95, raw))
            return n, ts, out
        X = hand_cloud(t_eff)
        px = self.pose.project(X)
        if self.cam.grey:
            px = px + self._rng.normal(0, 0.6, px.shape)
        lm = X - X[0]
        return n, ts, [HandFrame(ts, lm, np.ones(21), 8.0, px / SIZE, "Right", False, 0, 0.6 if self.cam.grey else 0.95, "Left")]

    def latest_frame(self):
        """A synthetic picture, so the feed thumbnails can be driven and shot: a gradient, or with `ROOM` set a static textured or blank wall
        seen through this camera's pose (WP7.26b background features; the grey camera gets grey pixels, as a real IR camera does)."""
        if self.ROOM is not None:
            if self._room is None:
                self._room = room_frame(self.pose, self.ROOM, grey=self.cam.grey)
            return self._room
        g = np.linspace(0, 255, 64, dtype=np.uint8)
        f = np.zeros((48, 64, 3), np.uint8)
        f[..., 0], f[..., 1], f[:, :, 2] = g[None, :], g[: 48, None], 90 if self.cam.grey else 160
        return f

    def close(self):
        pass


# ---- the driver --------------------------------------------------------------------------------------------------------------------------

_KEY_UNICODE = {"return": "\r", "escape": "\x1b", "space": " ", "tab": "\t", "backspace": "\b"}


class UIDriver:
    def __init__(self, out_dir="data/ui-shots", max_frames=3000, synthetic: bool | None = None):
        self.out, self.max_frames = Path(out_dir), max_frames
        self.synthetic = (not real_cameras()) if synthetic is None else synthetic
        self.frame, self.wait, self.gen, self.events, self.stack, self.seen = 0, 0, None, [], [], {}
        self.shots, self.log, self._undo, self._closing = [], [], [], 0

    # -- what a scenario sees
    @property
    def screen(self) -> str:
        """The entry point currently running: start_menu, camera_select or app."""
        return self.stack[-1] if self.stack else ""

    def instance(self, name):
        return self.seen.get(name)

    menu = property(lambda self: self.seen.get("Menu"))
    select = property(lambda self: self.seen.get("CameraSelect"))
    inp = property(lambda self: self.seen.get("SwitchInput"))
    panel = property(lambda self: self.seen.get("ControlPanel"))
    canvas = property(lambda self: self.seen.get("CanvasMode"))
    telemetry = property(lambda self: self.seen.get("TelemetryServer"))

    @property
    def hud(self) -> str:
        """The app's camera/fusion HUD line (e.g. 'fusion: 3D (calibrated) · cams ...'); empty when there is none yet."""
        i = self.inp
        try:
            return getattr(i, "cams_text", "") if i is not None else ""
        except Exception:
            return ""

    def state(self) -> dict:
        """A JSON-able dump: the screen, the menu choices, the camera screen's cameras/verdicts, the HUD, frame count."""
        d = {"screen": self.screen, "frame": self.frame, "hud": self.hud}
        if self.screen == "app":
            d["app"] = {"msg": getattr(self.panel, "msg", ""), "mode": getattr(self.canvas, "rec", None) is not None and "recording" or "", "telemetry_port": getattr(self.telemetry, "port", None)}
        m = self.menu
        if m is not None and self.screen == "start_menu":
            d["menu"] = {"preset": m.choice, "mode": m.mode, "picked": list(m.picked), "tui": m.tui, "cameras": [c.label for c in m.cams], "calibration": m.calibration}
        s = self.select
        if s is not None and self.screen == "camera_select":
            st = s.cal.state() if hasattr(s.cal, "state") else {}
            d["camera_select"] = {"on": list(s.on), "message": s.message, "saved": [x["path"] for x in s.saved],
                                  "verdicts": {k: (v.get("verdict") if isinstance(v, dict) else getattr(v, "verdict", None)) for k, v in st.items()}}
        return d

    # -- what a scenario does
    def press(self, key: str, mod: int = 0) -> None:
        import pygame as pg

        k = pg.key.key_code(key)
        u = _KEY_UNICODE.get(key, key if len(key) == 1 else "")
        self.events.append(pg.event.Event(pg.KEYDOWN, key=k, unicode=u, mod=mod, scancode=0))
        self.events.append(pg.event.Event(pg.KEYUP, key=k, mod=mod, scancode=0))

    def char(self, ch: str) -> None:
        """A printable character as typed (the unicode the app's text entry reads), e.g. ':'."""
        import pygame as pg

        self.events.append(pg.event.Event(pg.KEYDOWN, key=ord(ch), unicode=ch, mod=0, scancode=0))
        self.events.append(pg.event.Event(pg.KEYUP, key=ord(ch), mod=0, scancode=0))

    def command(self, text: str) -> None:
        """Types a ':' command into the app's command line and presses Enter (the same path as the keyboard); the answer is appended to `ui.replies` as (command, reply)."""
        self.char(":")
        for ch in text:
            self.char(ch)
        self.press("return")

    def click(self, pos, button: int = 1) -> None:
        import pygame as pg

        self.events.append(pg.event.Event(pg.MOUSEBUTTONDOWN, pos=tuple(pos), button=button))
        self.events.append(pg.event.Event(pg.MOUSEBUTTONUP, pos=tuple(pos), button=button))

    def quit(self) -> None:
        import pygame as pg

        self.events.append(pg.event.Event(pg.QUIT))

    def until(self, pred, frames: int = 300, what: str = "condition"):
        """`yield from ui.until(pred, 200)`: lets frames pass until pred() holds, else fails with the state dump."""
        for _ in range(frames):
            if pred():
                return
            yield 1
        if not pred():
            raise AssertionError(f"timeout waiting for {what} after {frames} frames; state: {self.state()}")

    def shot(self, name: str) -> Path:
        """Saves the current window as PNG (a synthetic scene, landmarks and overlays only)."""
        import pygame as pg

        surf = pg.display.get_surface()
        self.out.mkdir(parents=True, exist_ok=True)
        path = self.out / f"{len(self.shots):02d}-{name}.png"
        if surf is not None:
            if not self.synthetic:  # real cameras: a screenshot never carries a camera frame, the feed rects are blanked first
                from .calibview import FEED_RECTS

                surf = surf.copy()
                for r in FEED_RECTS:
                    surf.fill((0, 0, 0), r)
            pg.image.save(surf, str(path))
        self.shots.append(path)
        return path

    # -- plumbing
    def _hook_events(self):
        import pygame as pg

        orig = pg.event.get
        self._undo.append(lambda: setattr(pg.event, "get", orig))

        def get(*a, **k):
            real = orig(*a, **k)
            self.frame += 1
            if self.frame > self.max_frames:
                raise DriverTimeout(f"{self.max_frames} frames without finishing; state: {self.state()}")
            self._advance()
            if self.gen is None and self._closing and (self.frame - self._closing) % 10 == 0:
                self.quit()
            ev, self.events = self.events, []
            return list(real) + ev

        pg.event.get = get

    def _advance(self):
        if self.gen is None:
            return
        if self.wait > 0:
            self.wait -= 1
            return
        try:
            self.wait = max(int(next(self.gen) or 1) - 1, 0)
        except StopIteration:
            self.gen = None
            self._closing = self.frame
        except BaseException:
            self.gen = None
            raise

    def _wrap_init(self, cls, name):
        orig = cls.__init__
        driver = self

        def init(self_, *a, **k):
            driver.seen[name] = self_
            orig(self_, *a, **k)

        cls.__init__ = init
        self._undo.append(lambda: setattr(cls, "__init__", orig))

    def _wrap_screen(self, mod, fn, name):
        orig = getattr(mod, fn)
        driver = self

        def wrapped(*a, **k):
            driver.stack.append(name)
            driver.log.append(("enter", name, driver.frame))
            try:
                return orig(*a, **k)
            finally:
                driver.stack.pop()
                driver.log.append(("leave", name, driver.frame))

        setattr(mod, fn, wrapped)
        self._undo.append(lambda: setattr(mod, fn, orig))

    def _install(self):
        import pygame as pg

        from . import app, calibview, cameras, canvasview, controls, launcher, sources, telemetry

        self._hook_events()
        self._wrap_init(launcher.Menu, "Menu")
        self._wrap_init(calibview.CameraSelect, "CameraSelect")
        self._wrap_init(sources.SwitchInput, "SwitchInput")
        self._wrap_init(controls.ControlPanel, "ControlPanel")
        self._wrap_init(canvasview.CanvasMode, "CanvasMode")
        self._wrap_init(telemetry.TelemetryServer, "TelemetryServer")
        self.spawned, self.replies = [], []
        orig_run = controls.ControlPanel.run  # the app clears panel.msg into a toast: keep what ':' commands answered

        def run(panel, text):
            out = orig_run(panel, text)
            self.replies.append((text, out))
            return out

        controls.ControlPanel.run = run
        self._undo.append(lambda: setattr(controls.ControlPanel, "run", orig_run))
        old_spawn = telemetry.spawn_panel  # --tui would open a terminal window: record the port instead
        telemetry.spawn_panel = lambda port: (self.spawned.append(port), f"panel spawn stubbed (port {port})")[1]
        self._undo.append(lambda: setattr(telemetry, "spawn_panel", old_spawn))
        self._wrap_screen(launcher, "start_menu", "start_menu")
        self._wrap_screen(calibview, "run_camera_select", "camera_select")
        self._wrap_screen(app, "run", "app")
        if not self.synthetic:
            return
        table = {f"/dev/video{i}": (name, fmts) for i, name, fmts in SYNTHETIC_DEVICES}
        GeoWorker.RANK = {i: r for r, i in enumerate(i for i, _, f in SYNTHETIC_DEVICES if "META" not in f)}
        for obj, attr, new in ((cameras, "glob", SimpleNamespace(glob=lambda pat: list(table))), (cameras, "fcntl", _FakeFcntl(table)),
                               (cameras, "open", _fake_open_factory(open, table)), (sources, "CameraWorker", GeoWorker)):
            had = attr in vars(obj)
            old = vars(obj).get(attr)
            setattr(obj, attr, new)
            self._undo.append((lambda o=obj, a=attr, h=had, v=old: setattr(o, a, v) if h else delattr(o, a)))
        defaults = cameras.Preview.__init__.__defaults__
        cameras.Preview.__init__.__defaults__ = (_FakeCap,)
        self._undo.append(lambda: setattr(cameras.Preview.__init__, "__defaults__", defaults))
        _ = pg  # imported so SDL is initialised through the dummy drivers named above

    def run(self, entry, scenario=None):
        """Runs `entry()` (e.g. `lambda: app.main([])`) while `scenario(ui)` (a generator) drives it; returns entry's result. When the scenario
        ends the window is asked to close (QUIT) every 10 frames; if the entry point never returns, a DriverTimeout is raised."""
        self._install()
        self.gen = scenario(self) if scenario else None
        try:
            return entry()
        finally:
            for undo in reversed(self._undo):
                undo()
            self._undo = []
