"""Transparent pose -> force baseline (WP7.3). Deliberately simple; no learning.

force_i = gain * sign(d_i) * clip((|d_i| - dead) / (full - dead), 0, 1), with d = wrist - neutral.
The neutral wrist position is calibrated from the first valid frames. Units: shoulder widths.
Missing pose: force decays to zero with the smoothing time constant (no extrapolation).
Axes follow the normalised pose: x right of the image, y up, z toward the camera;
`mirror` flips x so that moving your own right hand to your right moves the sphere right on a mirror-like view.
"""

import threading
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from .filters import OneEuro
from .pose import R_WRIST, PoseFrame, normalise


@dataclass
class PoseToForce:
    gain: float = 6.0
    dead: float = 0.25
    full: float = 1.0
    tau: float = 0.08  # smoothing time constant, s
    calib_frames: int = 20
    wrist: int = R_WRIST
    mirror: bool = False
    normalise_fn: Callable = normalise  # frame -> (N, 3) normalised pose or None; swap for hand input
    neutral: np.ndarray | None = None
    smoother: OneEuro | None = field(default_factory=OneEuro)  # on the wrist position, before the dead zone; None disables
    _buf: list = field(default_factory=list)
    _f: np.ndarray = field(default_factory=lambda: np.zeros(3))
    _t: float | None = None
    pose: np.ndarray | None = None  # last normalised pose (None = missing); for the dev panel
    wrist_xyz: np.ndarray | None = None  # last wrist position used (after mirror)
    n_seen: int = 0
    n_missing: int = 0

    def recalibrate(self):
        self.neutral, self._buf = None, []

    def reanchor(self):
        """Call when the normaliser's anchor changes (e.g. pose -> hand model)."""
        self.recalibrate()
        if self.smoother is not None:
            self.smoother.reset()

    @property
    def calib_progress(self) -> float:
        return 1.0 if self.neutral is not None else len(self._buf) / self.calib_frames

    @property
    def calibrating(self) -> bool:
        return self.neutral is None

    def update(self, frame: PoseFrame) -> np.ndarray:
        p = self.normalise_fn(frame)
        if p is not None and not np.isfinite(p[self.wrist]).all():
            p = None
        self.pose = p
        self.n_seen += 1
        self.n_missing += p is None
        dt = 0.0 if self._t is None else max(frame.t - self._t, 0.0)
        self._t = frame.t
        target = np.zeros(3)
        if p is None and self.smoother is not None:
            self.smoother.reset()
        if p is not None:
            w = p[self.wrist].copy()
            if self.mirror:
                w[0] = -w[0]
            if self.smoother is not None:
                w = self.smoother(w, frame.t)
            self.wrist_xyz = w
            if self.neutral is None:
                self._buf.append(w)
                if len(self._buf) >= self.calib_frames:
                    self.neutral = np.mean(self._buf, axis=0)
            else:
                d = w - self.neutral
                target = self.gain * np.sign(d) * np.clip((np.abs(d) - self.dead) / (self.full - self.dead), 0, 1)
        a = 1.0 - np.exp(-dt / self.tau) if dt > 0 else 1.0
        self._f = self._f + a * (target - self._f)
        return self._f.copy()


def pseudo_image(lm) -> np.ndarray:
    """Stand-in image coordinates for inputs without a camera (avatar, replay): metres in the estimator frame to [0, 1]."""
    lm = np.asarray(lm, float)
    return np.column_stack([0.5 + 0.75 * lm[:, 0], 0.8 + 0.8 * lm[:, 1]])


class ReplayPoseInput:
    """Kinetic input from a pose log, indexed by simulation time: deterministic and headless-safe."""

    def __init__(self, frames: list[PoseFrame], mapper: PoseToForce | None = None):
        self.frames, self.map, self._i = frames, mapper or PoseToForce(), 0
        self.f, self.graph = np.zeros(3), (None, None)  # graph: (image xy, vis) for the graph view

    def sample(self, sphere, trial, t):
        while self._i < len(self.frames) and self.frames[self._i].t <= t:
            fr = self.frames[self._i]
            self.f = self.map.update(fr)
            self.graph = (None, None) if fr.lm is None else (pseudo_image(fr.lm), fr.vis)
            self._i += 1
        return self.f

    def recalibrate(self):
        self.map.recalibrate()

    @property
    def status(self) -> str:
        return "calibrating: hold your hand still" if self.map.calibrating else "pose replay"


class LivePoseInput:
    """Kinetic input from the webcam: a thread keeps the newest frame; sampling never blocks the viewer."""

    def __init__(self, mapper: PoseToForce | None = None, camera: int = 0):
        from .capture import LiveCamera

        self.map, self.f, self.latency_ms, self._stop = mapper or PoseToForce(), np.zeros(3), 0.0, False
        self.frame, self.wrist_px, self.graph = None, None, (None, None)
        self._cam = LiveCamera(camera)
        self._lock = threading.Lock()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        while not self._stop:
            out = self._cam.read()
            if out is None:
                break
            f = self.map.update(out[1])
            with self._lock:
                self.f, self.latency_ms = f, out[1].latency_ms
                self.frame, self.wrist_px = out[0], (out[2][R_WRIST] if out[2] else None)
                self.graph = (np.array(out[2]), out[1].vis) if out[2] else (None, None)

    def sample(self, sphere, trial, t):
        with self._lock:
            return self.f.copy()

    @property
    def status(self) -> str:
        return "calibrating: hold your hand still" if self.map.calibrating else f"live pose, {self.latency_ms:.0f} ms"

    def recalibrate(self):
        self.map.recalibrate()

    def close(self):
        self._stop = True
        self._thread.join(timeout=2)
        self._cam.close()


ARM_NODES = np.arange(13, 23)  # elbows, wrists and the hand points of the pose33 layout
ARM_WEIGHT = np.array([0.5, 0.5] + [1.0] * 8)


class AvatarInput:
    """Virtual body for testing without a camera: keys move a virtual right wrist; the pose goes through the real mapper.

    Arrows = wrist right/up, Q/E = away from / toward the camera, X (held) = body lost from view. The deflection is a position (not a force),
    so the dead zone, calibration and smoothing are exercised exactly as with a real estimator.
    """

    LIFT_TIME = 1.0  # seconds for a full raise
    LIFT_HEIGHT = 1.2  # shoulder widths the hands rise at lift = 1; elbows rise half as far
    REACH = 0.6  # shoulder widths of wrist travel at full key deflection

    def __init__(self, pygame, mapper: PoseToForce | None = None, fps: float = 30.0, script=None):
        from .pose import synthetic_log

        self.pg, self.map, self.fps = pygame, mapper or PoseToForce(), fps
        self.base = synthetic_log(seconds=1, fps=fps, seed=0)[0].lm.copy()
        self.base[R_WRIST] = [-0.3, -0.45, -0.05]  # rest: hand at shoulder height
        if script is not None and hasattr(script, "analog"):
            self.base[R_WRIST, 0] = 0.0  # a synthetic user starts with the hand over the plane centre, so its deflection range covers the plane
        self.f, self._t, self._lt, self.offset = np.zeros(3), -1.0, None, np.zeros(3)
        self.lm = self.base.copy()  # last world landmarks (the multi-person demo reads them)
        self.graph = (None, None)
        self.lift = 0.0  # both hands raised, 0..1: W / S ramp it, so the whole arms move (WP7.13 flux demo)
        self.script, self.lost = script, False  # script: devpanel.Script driving the keys; X (held) hides the body

    def sample(self, sphere, trial, t):
        pg = self.pg
        if self.script is not None and hasattr(self.script, "analog"):  # a synthetic user (trials.ReachScript) gives the deflection directly
            h = set()
            d = self.script.analog(t)
            self.lost, ramp = False, 0.0
        elif self.script is not None:
            h = self.script.held(t)
            d = np.array([("right" in h) - ("left" in h), ("up" in h) - ("down" in h), ("toward" in h) - ("away" in h)], float)
            self.lost = "lost" in h
            ramp = ("lift" in h) - ("lower" in h)
        else:
            k = pg.key.get_pressed()
            d = np.array([k[pg.K_RIGHT] - k[pg.K_LEFT], k[pg.K_UP] - k[pg.K_DOWN], k[pg.K_e] - k[pg.K_q]], float)
            self.lost = bool(k[pg.K_x])
            ramp = k[pg.K_w] - k[pg.K_s]
        if self._lt is not None:
            self.lift = float(np.clip(self.lift + ramp * (t - self._lt) / self.LIFT_TIME, 0.0, 1.0))
        self._lt = t
        self.offset = self.REACH * d
        if t - self._t >= 1 / self.fps:
            self._t = t
            lm = self.base.copy()
            sx = -1.0 if self.map.mirror else 1.0  # mirrored mapper: arrow right = wrist to image left = sphere right
            lm[R_WRIST] += 0.4 * self.offset * np.array([sx, -1.0, -1.0])  # shoulder width 0.4 m, estimator axes
            lm[ARM_NODES, 1] -= 0.4 * self.LIFT_HEIGHT * self.lift * ARM_WEIGHT  # estimator y is down
            self.lm = lm
            vis = np.full(len(lm), 0.0 if self.lost else 0.95)
            self.f = self.map.update(PoseFrame(t, lm, vis, 0.0))
            self.graph = (pseudo_image(lm), vis)
        return self.f

    @property
    def status(self) -> str:
        return "avatar: calibrating, hold still" if self.map.calibrating else "avatar (virtual body)"

    def recalibrate(self):
        self.map.recalibrate()


def scripted_motion(fps: float = 30.0, rest: float = 1.5, move: float = 1.0) -> tuple[list[PoseFrame], list[tuple[str, float, float]]]:
    """A fixed sequence for verification: still, then hand up / right / toward camera, each held then returned.

    Returns frames (estimator frame: y down, z away from camera) and segments (name, t_start, t_end).
    Offsets are in metres at shoulder width 0.4 m, so 0.4 m = 1 shoulder width.
    """
    from .pose import synthetic_log

    base = synthetic_log(seconds=1, fps=fps, seed=0)[0]
    lm0 = base.lm.copy()
    moves = [("up", np.array([0, -0.5, 0.0])), ("right", np.array([0.5, 0, 0.0])), ("toward", np.array([0, 0, -0.5]))]
    # estimator frame: up is -y, toward the camera is -z, image-right is +x
    frames, segs, t = [], [], 0.0

    def hold(offset, dur):
        nonlocal t
        for _ in range(int(dur * fps)):
            lm = lm0.copy()
            lm[R_WRIST] = lm[R_WRIST] + offset
            frames.append(PoseFrame(t, lm, np.full(33, 0.95), 20.0))
            t += 1 / fps

    hold(np.zeros(3), rest)
    for name, off in moves:
        t0 = t
        hold(off, move)
        segs.append((name, t0, t))
        hold(np.zeros(3), rest)
    return frames, segs
