"""Transparent pose -> force baseline (WP7.3). Deliberately simple; no learning.

force_i = gain * sign(d_i) * clip((|d_i| - dead) / (full - dead), 0, 1), with d = wrist - neutral.
The neutral wrist position is calibrated from the first valid frames. Units: shoulder widths.
Missing pose: force decays to zero with the smoothing time constant (no extrapolation).
Axes follow the normalised pose: x right of the image, y up, z toward the camera;
`mirror` flips x so that moving your own right hand to your right moves the sphere right on a mirror-like view.
"""

import threading
from dataclasses import dataclass, field

import numpy as np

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
    neutral: np.ndarray | None = None
    _buf: list = field(default_factory=list)
    _f: np.ndarray = field(default_factory=lambda: np.zeros(3))
    _t: float | None = None

    @property
    def calibrating(self) -> bool:
        return self.neutral is None

    def update(self, frame: PoseFrame) -> np.ndarray:
        p = normalise(frame)
        dt = 0.0 if self._t is None else max(frame.t - self._t, 0.0)
        self._t = frame.t
        target = np.zeros(3)
        if p is not None:
            w = p[self.wrist].copy()
            if self.mirror:
                w[0] = -w[0]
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


class ReplayPoseInput:
    """Sandbox input from a pose log, indexed by simulation time: deterministic and headless-safe."""

    def __init__(self, frames: list[PoseFrame], mapper: PoseToForce | None = None):
        self.frames, self.map, self._i = frames, mapper or PoseToForce(), 0
        self.f = np.zeros(3)

    def sample(self, sphere, trial, t):
        while self._i < len(self.frames) and self.frames[self._i].t <= t:
            self.f = self.map.update(self.frames[self._i])
            self._i += 1
        return self.f

    @property
    def status(self) -> str:
        return "calibrating: hold your hand still" if self.map.calibrating else "pose replay"


class LivePoseInput:
    """Sandbox input from the webcam: a thread keeps the newest frame; sampling never blocks the viewer."""

    def __init__(self, mapper: PoseToForce | None = None, camera: int = 0):
        from .capture import LiveCamera

        self.map, self.f, self.latency_ms, self._stop = mapper or PoseToForce(), np.zeros(3), 0.0, False
        self.frame, self.wrist_px = None, None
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

    def sample(self, sphere, trial, t):
        with self._lock:
            return self.f.copy()

    @property
    def status(self) -> str:
        return "calibrating: hold your hand still" if self.map.calibrating else f"live pose, {self.latency_ms:.0f} ms"

    def close(self):
        self._stop = True
        self._thread.join(timeout=2)
        self._cam.close()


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
